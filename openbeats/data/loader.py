"""Batching for every training and inference loader: the token dataset, a sampler that
groups clips of similar length, and the function that pads a batch.

Tokens are stored as 1..K and padding is -1. The ESPnet model subtracts 1 from the
targets, which turns padding into -2, the value its loss ignores.
"""

from __future__ import annotations

import logging

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from . import dataset as schema
from .audio import load_audio

logger = logging.getLogger("openbeats.data")

PAD = -1

class TokenDataset(Dataset):
    """A token dataset, giving each clip's audio and its tokens.

    Clips too short to produce any tokens are skipped, since they would make the loss
    NaN. min_samples and max_samples drop clips outside a length range, like ESPnet's
    min/max_wav_duration.
    """

    def __init__(self, path: str, *, min_samples: int = 0, max_samples: int | None = None):
        import pyarrow.compute as pc

        self.meta = schema.load_meta(path)
        table = schema.read_table(path)
        n_samples = table["n_samples"].to_numpy()
        n_codes = table["n_codes"].to_numpy()
        keep = (n_codes > 0) & (n_samples >= int(min_samples))
        if max_samples:
            keep &= n_samples <= int(max_samples)
        if not keep.all():
            import pyarrow as pa

            logger.info("TokenDataset: kept %d/%d clips", keep.sum(), len(keep))
            table = table.filter(pa.array(keep))

        self.ids = table["id"].to_pylist()
        self.audios = table["audio"].to_pylist()
        self.starts = table["start"].to_pylist()
        self.ends = table["end"].to_pylist()
        self.n_samples = table["n_samples"].to_numpy()
        self.n_codes = table["n_codes"].to_numpy()
        # All tokens go in one flat array, with offsets marking where each clip starts.
        # This is much faster to build and to copy to worker processes than a list of lists.
        codes = table["codes"].combine_chunks()
        self._codes = codes.flatten().to_numpy()
        self._offsets = np.concatenate(
            [[0], np.cumsum(pc.list_value_length(codes).to_numpy())]
        )

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int) -> dict:
        wav, _ = load_audio(self.audios[i], start=self.starts[i], end=self.ends[i])
        codes = self._codes[self._offsets[i] : self._offsets[i + 1]].astype(np.int64)
        return {
            "id": self.ids[i],
            "speech": torch.from_numpy(wav),
            "speech_lengths": int(wav.shape[0]),
            "target": torch.from_numpy(codes),
            "target_lengths": int(codes.shape[0]),
        }

def collate(batch: list) -> dict:
    """Stack a list of items into one batch, padding to the longest item.

    Audio is padded with 0.0 and tokens or labels with -1. Every field X that comes
    with an X_lengths field is padded; ids are kept as a list.
    """
    out = {"id": [b["id"] for b in batch]}
    for key in batch[0]:
        if key + "_lengths" not in batch[0]:
            continue
        lens = torch.tensor([b[key + "_lengths"] for b in batch])
        x = torch.full((len(batch), int(lens.max())), 0.0 if key == "speech" else PAD,
                       dtype=batch[0][key].dtype)
        for j, b in enumerate(batch):
            x[j, : lens[j]] = b[key]
        out[key], out[key + "_lengths"] = x, lens
    return out

class LengthBucketBatchSampler(Sampler):
    """Groups clips of similar length into batches, to waste little on padding.

    A batch is filled until (longest clip x number of clips) would exceed batch_bins.
    Batches are built once; each epoch shuffles their order, and each GPU takes every
    world_size-th batch.
    """

    def __init__(
        self,
        lengths,
        batch_bins: int,
        *,
        max_batch_size: int | None = None,
        shuffle: bool = True,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ):
        self.shuffle = shuffle
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self._packed = self._pack(np.asarray(lengths, dtype=np.int64), int(batch_bins),
                                  max_batch_size)
        self.set_epoch(0)

    @staticmethod
    def _pack(lengths, batch_bins, max_batch_size) -> list:
        batches, cur, cur_max = [], [], 0
        for idx in np.argsort(lengths, kind="stable"):
            ln = int(lengths[idx])
            new_max = max(cur_max, ln)
            over_bins = cur and new_max * (len(cur) + 1) > batch_bins
            over_cap = max_batch_size and len(cur) >= max_batch_size
            if over_bins or over_cap:
                batches.append(cur)
                cur, new_max = [], ln
            cur.append(int(idx))
            cur_max = new_max
        if cur:
            batches.append(cur)
        return batches

    def set_epoch(self, epoch: int) -> None:
        batches = list(self._packed)
        if self.shuffle:
            np.random.default_rng(self.seed + epoch).shuffle(batches)
        # Every GPU must run the same number of steps, or the ones that finish early
        # leave the others waiting forever. So drop the batches that don't divide evenly.
        usable = len(batches) // self.world_size * self.world_size
        self._batches = batches[:usable][self.rank :: self.world_size]

    def __iter__(self):
        yield from self._batches

    def __len__(self) -> int:
        return len(self._batches)

def worker_kwargs(num_workers: int) -> dict:
    # Start workers fresh ("spawn") instead of copying this process ("fork"): a copy
    # made after CUDA has started can hang when workers use torch.
    return {"multiprocessing_context": "spawn", "persistent_workers": True} if num_workers else {}

def make_loader(dataset, lengths, batch_bins: int, *, num_workers: int = 4, **sampler_kw):
    """Return (dataset, DataLoader, sampler), batching clips of similar length together."""
    sampler = LengthBucketBatchSampler(lengths, batch_bins, **sampler_kw)
    loader = torch.utils.data.DataLoader(
        dataset, batch_sampler=sampler, collate_fn=collate, num_workers=num_workers,
        **worker_kwargs(num_workers),
    )
    return dataset, loader, sampler

def build_dataloader(path: str, batch_bins: int, *, num_workers: int = 4, min_samples: int = 0,
                     max_samples: int | None = None, **sampler_kw):
    """Return (dataset, loader, sampler) for a token dataset folder."""
    ds = TokenDataset(path, min_samples=min_samples, max_samples=max_samples)
    return make_loader(ds, ds.n_samples, batch_bins, num_workers=num_workers, **sampler_kw)
