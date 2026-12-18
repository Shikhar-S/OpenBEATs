"""Inference: load a checkpoint and compute embeddings for audio, plus class scores
when the checkpoint has a classifier."""

import logging

import numpy as np
import torch

from ..data.audio import TARGET_SR, fbank_stats, load_audio
from ..nets.encoder import BeatsEncoder
from ..utils.checkpoint import (
    build_classifier,
    encoder_state_dict,
    load_checkpoint,
)

logger = logging.getLogger("openbeats")

class OpenBeats:
    """A loaded OpenBEATs model, ready to embed or classify audio."""

    def __init__(self, encoder, classifier=None, labels=None, multi_label=False, device="cpu"):
        self.encoder = encoder.to(device).eval()
        self.classifier = None if classifier is None else classifier.to(device).eval()
        self.labels = labels
        self.multi_label = multi_label
        self.device = device

    @classmethod
    def from_pretrained(cls, checkpoint, device="cpu", max_layer=None, base=None):
        """Load from a Hugging Face repo id, a local folder or a checkpoint file.

        base: for an ESPnet fine-tune whose pretrained encoder can't be guessed from
        its name, the repo id of that encoder.
        """
        ckpt = load_checkpoint(checkpoint, base)
        encoder = BeatsEncoder(input_size=0, beats_config=ckpt.cfg, is_pretraining=False,
                               max_layer=max_layer, **fbank_stats(ckpt.cfg))
        info = encoder.load_state_dict(encoder_state_dict(ckpt.weights), strict=False)
        missing = [k for k in info.missing_keys if "_pad" not in k]
        if missing:
            logger.warning("Missing encoder weights (first 10): %s", missing[:10])

        classifier = build_classifier(ckpt.weights, encoder.output_size())
        return cls(encoder, classifier, ckpt.labels, ckpt.multi_label, device)

    @torch.no_grad()
    def encode(self, waveform, sample_rate=TARGET_SR, chunk_seconds=None) -> dict:
        """Embed a mono 16 kHz waveform.

        Returns patch_embeddings with shape (num_patches, D). If the model has a
        classifier, also returns logits, probs and top_label.

        chunk_seconds: split long audio into pieces of this many seconds (e.g. 10),
        embed each piece and join the results, so memory use stays bounded. None
        embeds the whole clip at once.
        """
        if sample_rate != TARGET_SR:
            raise ValueError(f"Expected {TARGET_SR} Hz; use utils.load_audio() to resample.")
        wav = torch.as_tensor(np.asarray(waveform), dtype=torch.float32)
        if wav.dim() != 1:
            raise ValueError(f"Expected a 1-D waveform, got {tuple(wav.shape)}")
        wav = wav.to(self.device)

        step = int(chunk_seconds * TARGET_SR) if chunk_seconds else wav.shape[0]
        patches = torch.cat([self._patches(wav[i:i + step])
                             for i in range(0, wav.shape[0], max(step, 1))])
        out = {"patch_embeddings": patches.cpu().numpy()}

        if self.classifier is not None:
            out.update(self.head(patches.mean(0)))
        return out

    def head(self, pooled: "torch.Tensor") -> dict:
        """Class scores (logits, probs and top_label) for averaged embeddings of
        shape (D,) or (B, D)."""
        logits = self.classifier(pooled)
        probs = torch.sigmoid(logits) if self.multi_label else torch.softmax(logits, -1)
        out = {"logits": logits.cpu().numpy(), "probs": probs.cpu().numpy()}
        if self.labels and len(self.labels) >= probs.shape[-1]:
            top = probs.argmax(-1).cpu().numpy()
            out["top_label"] = (self.labels[int(top)] if top.ndim == 0
                                else [self.labels[i] for i in top])
        return out

    def _patches(self, wav: "torch.Tensor") -> "torch.Tensor":
        """Patch embeddings (num_patches, D) for one piece of mono audio."""
        ilens = torch.tensor([wav.shape[0]], device=self.device)
        rep, olens, _ = self.encoder(wav.unsqueeze(0), ilens, waveform_input=True)
        return rep[0, : int(olens[0])]

    def encode_file(self, path: str, chunk_seconds=None) -> dict:
        return self.encode(*load_audio(path), chunk_seconds=chunk_seconds)
