"""The fine-tuning model: the encoder, an average over its patch outputs, and a
linear classification layer.

The layer is named decoder.linear_out so the inference loader finds it in exported
checkpoints. Multi-class uses softmax with cross-entropy and picks the best
checkpoint by accuracy; multi-label uses a sigmoid per class with binary
cross-entropy and picks by mean average precision (mAP).
"""

from __future__ import annotations

from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

from .beats_utils import force_gatherable
from .encoder import make_pad_mask
from .pretrain_model import MixupAugment

def label_to_onehot(label, label_lengths, n_classes, classification_type):
    """Turn padded label ids (padding is -1) into 0/1 target vectors of shape
    (batch, n_classes): one 1 per row for multi-class, any number for multi-label.
    """
    if classification_type == "multi-class":
        assert int(label_lengths.max()) == 1, "multi-class expects one label per sample"
        return F.one_hot(label.squeeze(-1), n_classes).float()
    # Send padding to an extra column that is then dropped, and add up each row's labels.
    safe = label.masked_fill(label < 0, n_classes)
    onehot = F.one_hot(safe.view(-1), n_classes + 1)[:, :n_classes]
    onehot = onehot.view(label.size(0), -1, n_classes).sum(1)
    return (onehot > 0).float()

def multiclass_accuracy(probs, onehot_targets) -> float:
    return float((probs.argmax(-1) == onehot_targets.argmax(-1)).float().mean())

def macro_mean_average_precision(probs, multihot_targets) -> float:
    """Average precision for each class, averaged over classes. Classes with no
    positive examples are skipped."""
    import numpy as np

    p = probs.detach().cpu().numpy()
    y = multihot_targets.detach().cpu().numpy()
    aps = [ap for c in range(p.shape[1])
           if (ap := _average_precision(y[:, c], p[:, c])) is not None]
    return float(np.mean(aps)) if aps else 0.0

def _average_precision(y_true, scores):
    import numpy as np

    n_pos = int(y_true.sum())
    if n_pos == 0:
        return None
    y = y_true[np.argsort(-scores)]
    precision = np.cumsum(y) / (np.arange(len(y)) + 1)
    return float((precision * y).sum() / n_pos)

class _PoolHead(nn.Module):
    """Average (or max) over the real, unpadded patches, then a linear layer."""

    def __init__(self, in_dim, n_classes, pooling="mean", dropout=0.0):
        super().__init__()
        assert pooling in ("mean", "max"), f"invalid pooling: {pooling}"
        self.pooling = pooling
        self.dropout = nn.Dropout(dropout) if dropout else None
        self.linear_out = nn.Linear(in_dim, n_classes)

    def forward(self, hs, hlens):
        mask = make_pad_mask(hlens, maxlen=hs.size(1)).to(hs.device)  # True where padded
        if self.pooling == "mean":
            keep = (~mask).unsqueeze(-1).to(hs.dtype)
            pooled = (hs * keep).sum(1) / keep.sum(1).clamp(min=1.0)
        else:
            pooled = hs.masked_fill(mask.unsqueeze(-1), float("-inf")).max(1).values
        if self.dropout is not None:
            pooled = self.dropout(pooled)
        return self.linear_out(pooled)

class BeatsClassificationModel(nn.Module):
    """The encoder plus the classification layer, for multi-class or multi-label tasks."""

    def __init__(
        self,
        encoder,
        n_classes: int,
        *,
        classification_type: str = "multi-class",
        pooling: str = "mean",
        head_dropout: float = 0.0,
        label_smoothing: float = 0.0,
        mixup_probability: float = 0.0,
        mixup_alpha: float = 0.8,
    ):
        super().__init__()
        assert classification_type in ("multi-class", "multi-label"), classification_type
        assert not getattr(encoder, "is_pretraining", False), \
            "encoder must be built with is_pretraining=False for classification"
        self.encoder = encoder
        self.decoder = _PoolHead(encoder.output_size(), n_classes, pooling, head_dropout)
        self.n_classes = n_classes
        self.classification_type = classification_type
        # The validation metric used to pick the best checkpoint.
        self.selection_metric = "acc" if classification_type == "multi-class" else "mAP"
        self.selection_mode = "max"
        if classification_type == "multi-class":
            self.activation = partial(torch.softmax, dim=-1)
            self.loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        else:
            self.activation = torch.sigmoid
            self.loss_fn = nn.BCEWithLogitsLoss()
        self.mixup = (
            MixupAugment(mixup_probability, mixup_alpha) if mixup_probability > 0 else None
        )
        self._eval_preds: list = []
        self._eval_targets: list = []

    def forward(self, speech, speech_lengths, label, label_lengths, **kwargs):
        batch_size = speech.shape[0]
        target = label_to_onehot(
            label, label_lengths, self.n_classes, self.classification_type
        )
        if self.training and self.mixup is not None:
            assert self.classification_type == "multi-label", "mixup is multi-label only"
            speech, target, speech_lengths = self.mixup(speech, target, speech_lengths)

        hs, hlens, _ = self.encoder(speech, speech_lengths, waveform_input=True)
        logits = self.decoder(hs, hlens)
        loss = self.loss_fn(logits, target)
        probs = self.activation(logits)

        stats = {"loss": loss.detach(), "acc": self._batch_acc(probs, label, target)}
        if not self.training:
            self._eval_preds.append(probs.detach())
            self._eval_targets.append(target.detach())

        loss, stats, weight = force_gatherable((loss, stats, batch_size), loss.device)
        return loss, stats, weight

    def _batch_acc(self, probs, label, target) -> torch.Tensor:
        if self.classification_type == "multi-class":
            return (probs.argmax(-1) == label.squeeze(-1)).float().mean().detach()
        return ((probs > 0.5).float() == target).float().mean().detach()

    def reset_epoch_metrics(self):
        self._eval_preds, self._eval_targets = [], []

    def pop_epoch_buffers(self):
        """Return the predictions and targets collected during validation, and clear them.
        Returns (None, None) if nothing was collected."""
        if not self._eval_preds:
            return None, None
        preds = torch.cat(self._eval_preds).cpu()
        targets = torch.cat(self._eval_targets).cpu()
        self.reset_epoch_metrics()
        return preds, targets

    def compute_epoch_metrics(self, preds, targets) -> dict:
        if preds is None:
            return {}
        if self.classification_type == "multi-class":
            return {"acc": multiclass_accuracy(preds, targets)}
        return {"mAP": macro_mean_average_precision(preds, targets)}
