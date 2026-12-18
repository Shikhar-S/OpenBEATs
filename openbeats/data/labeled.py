"""Datasets read from a manifest: with labels for fine-tuning, or without labels for
batch inference."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch.utils.data import Dataset

from .audio import load_audio, span_length
from .loader import make_loader

# The encoder needs about 3200 samples (0.2 s) to produce any output. Shorter clips
# are padded with silence up to this length, or their loss would be NaN.
MIN_SAMPLES = 4000

def read_label_list(path: str) -> list:
    with open(path) as f:
        return [line.rstrip("\n") for line in f if line.strip()]

class LabeledAudioDataset(Dataset):
    """The audio clips listed in a manifest, with their labels if label_list is given.

    Each manifest line has one class name (multi-class) or a list of class names
    (multi-label). Names are turned into their position in label_list.
    """

    def __init__(self, manifest: str, label_list=None, *, multi_label: bool = False):
        from .manifest import read_manifest

        self.items = list(read_manifest(manifest))
        self.labels = None
        if label_list is not None:
            to_id = {name: i for i, name in enumerate(label_list)}
            self.labels = [self._encode(it, to_id, multi_label) for it in self.items]
        with ThreadPoolExecutor(16) as ex:
            n = ex.map(lambda it: span_length(it["audio"], it.get("start"), it.get("end")),
                       self.items)
            self.n_samples = np.fromiter(n, dtype=np.int64, count=len(self.items))

    @staticmethod
    def _encode(it, to_id, multi_label) -> list:
        if "label" not in it:
            raise ValueError(f"manifest entry {it['id']!r} has no 'label'")
        names = [it["label"]] if isinstance(it["label"], str) else list(it["label"])
        try:
            ids = [to_id[n] for n in names]
        except KeyError as e:
            raise KeyError(f"label {e.args[0]!r} not in label_list") from None
        if not multi_label and len(ids) != 1:
            raise ValueError(f"multi-class entry {it['id']!r} must have exactly one label, got {ids}")
        return ids

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        it = self.items[i]
        wav, _ = load_audio(it["audio"], start=it.get("start"), end=it.get("end"))
        if wav.shape[0] < MIN_SAMPLES:
            wav = np.pad(wav, (0, MIN_SAMPLES - wav.shape[0]))
        out = {"id": it["id"], "speech": torch.from_numpy(wav), "speech_lengths": int(wav.shape[0])}
        if self.labels is not None:
            out["label"] = torch.tensor(self.labels[i], dtype=torch.long)
            out["label_lengths"] = len(self.labels[i])
        return out

def build_labeled_dataloader(manifest: str, label_list, batch_bins: int, *,
                             multi_label: bool = False, num_workers: int = 4, **sampler_kw):
    """Return (dataset, loader, sampler) for a manifest. Pass label_list=None to read
    the audio without labels, for inference."""
    ds = LabeledAudioDataset(manifest, label_list, multi_label=multi_label)
    return make_loader(ds, ds.n_samples, batch_bins, num_workers=num_workers, **sampler_kw)
