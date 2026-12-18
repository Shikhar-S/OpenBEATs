"""Stage A (openbeats-tokenize): turn each clip in a manifest into a sequence of
tokens and save them as a token dataset (Parquet files).

Only the requested part of each audio file is read. The spectrogram normalization
stats used are saved with the dataset, so training can check it uses the same ones.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil

from ..data.audio import FBANK_MEAN, FBANK_STD, fbank_stats
from ..data.manifest import read_manifest

logger = logging.getLogger("openbeats.tokenize")

class _AudioItems:
    """Loads the audio for each manifest entry.

    This runs in DataLoader worker processes, so reading audio overlaps with the
    tokenizer running on the GPU. A file that can't be read comes back with wav=None
    and is skipped.
    """

    def __init__(self, items, target_sr=16000):
        self.items = items
        self.target_sr = target_sr

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        from ..data.audio import load_audio

        it = self.items[i]
        try:
            wav, _ = load_audio(
                it["audio"], target_sr=self.target_sr,
                start=it.get("start"), end=it.get("end"),
            )
        except Exception as e:  # noqa: BLE001 - skip the file, keep going
            return {"item": it, "wav": None, "err": str(e)}
        return {"item": it, "wav": wav, "err": None}

def _identity(batch):
    return batch

def dump(
    tokenizer_spec,
    manifest,
    out_dir,
    *,
    seed=45,
    device="cpu",
    batch_size=16,
    num_workers=0,
    num_shards=1,
    shard_id=0,
    fbank_mean=FBANK_MEAN,
    fbank_std=FBANK_STD,
    finalize=True,
):
    import numpy as np
    import torch

    from ..data.dataset import (
        CODES_OFFSET,
        TokenDatasetWriter,
        build_meta,
        write_dataset_json,
    )
    from ..data.loader import worker_kwargs
    from ..nets.tokenizer import _RANDOM_NAMES, build_tokenizer

    items = read_manifest(manifest)
    items = items[shard_id::num_shards]
    logger.info(
        "shard %d/%d: %d segments -> %s", shard_id, num_shards, len(items), out_dir
    )

    tok = build_tokenizer(
        tokenizer_spec,
        device=device,
        seed=seed,
        fbank_mean=fbank_mean,
        fbank_std=fbank_std,
    )
    is_random = tokenizer_spec in _RANDOM_NAMES
    codebook_size = int(tok.config.quant_n) if is_random else int(tok.quantize.num_tokens)

    meta = build_meta(
        codebook_size=codebook_size,
        tokenizer={
            "type": "beats_random" if is_random else "beats",
            "checkpoint": None if is_random else str(tokenizer_spec),
            "seed": seed,
        },
        codes_offset=CODES_OFFSET,
        fbank_mean=fbank_mean,
        fbank_std=fbank_std,
    )
    writer = TokenDatasetWriter(out_dir, meta, shard_id=shard_id)

    loader = torch.utils.data.DataLoader(
        _AudioItems(items),
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=_identity,
        **worker_kwargs(num_workers),
    )

    n_done = 0
    for batch in loader:
        wavs, ilens, keep = [], [], []
        for rec in batch:
            if rec["wav"] is None:
                logger.warning("skip %s (%s)", rec["item"]["audio"], rec["err"])
                continue
            wavs.append(torch.from_numpy(rec["wav"]))
            ilens.append(len(rec["wav"]))
            keep.append(rec["item"])
        if not wavs:
            continue

        tmax = max(ilens)
        xs = torch.zeros(len(wavs), tmax, dtype=torch.float32)
        for j, w in enumerate(wavs):
            xs[j, : w.numel()] = w
        xs = xs.to(device)
        lens = torch.tensor(ilens, dtype=torch.long, device=device)

        with torch.no_grad():
            out = tok.encode(xs, lens, waveform_input=True)
        codes = out["codes"].cpu().numpy()
        clens = out["code_lengths"].cpu().numpy()

        for j, it in enumerate(keep):
            seq = codes[j, : int(clens[j])].astype(np.int64) + CODES_OFFSET
            writer.add(it["id"], it["audio"], ilens[j], seq,
                       start=it.get("start"), end=it.get("end"))
        n_done += len(keep)
        logger.info("  %d/%d", n_done, len(items))

    path = writer.flush()
    logger.info("wrote %s (%d rows)", path, n_done)
    if finalize and shard_id == 0:
        write_dataset_json(out_dir, meta)
        shutil.copyfile(manifest, os.path.join(out_dir, "manifest.jsonl"))
    return path

def _resolve_fbank(config_path, cli_mean, cli_std):
    """Pick the spectrogram normalization stats (mean, std).

    A command-line flag wins, then the run config's encoder_conf, then the default.
    """
    enc = {}
    if config_path:
        import yaml

        with open(config_path) as f:
            enc = (yaml.safe_load(f) or {}).get("encoder_conf") or {}
    s = fbank_stats({"fbank_mean": cli_mean, "fbank_std": cli_std}, enc)
    return s["fbank_mean"], s["fbank_std"]

def tokenize_main(argv=None):
    p = argparse.ArgumentParser(
        prog="openbeats-tokenize",
        description="Tokenize an audio corpus into a Parquet code dataset (stage A).",
    )
    p.add_argument(
        "--tokenizer",
        default="random",
        help="'random' (BestRQ, no checkpoint) or a BeatsTokenizer "
        "checkpoint path / local dir / HF repo id.",
    )
    p.add_argument("--manifest", required=True,
                   help="jsonl {id,audio,start?,end?} or one path/line")
    p.add_argument("--out", required=True, help="output dataset directory")
    p.add_argument("--config", default=None,
                   help="run config YAML supplying encoder_conf.fbank_mean/std")
    p.add_argument("--fbank-mean", type=float, default=None, help="override fbank mean")
    p.add_argument("--fbank-std", type=float, default=None, help="override fbank std")
    p.add_argument("--seed", type=int, default=45, help="random tokenizer seed")
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=8,
                   help="audio-loading worker processes (0 = load in main process)")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument(
        "--no-finalize",
        action="store_true",
        help="do not write dataset.json/manifest.jsonl (each shard still self-describes)",
    )
    args = p.parse_args(argv)

    from ..utils.logs import setup_logging

    setup_logging()
    fbank_mean, fbank_std = _resolve_fbank(args.config, args.fbank_mean, args.fbank_std)
    logger.info("fbank stats: mean=%.5f std=%.5f", fbank_mean, fbank_std)
    dump(
        args.tokenizer,
        args.manifest,
        args.out,
        seed=args.seed,
        device=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        num_shards=args.num_shards,
        shard_id=args.shard_id,
        fbank_mean=fbank_mean,
        fbank_std=fbank_std,
        finalize=not args.no_finalize,
    )

if __name__ == "__main__":
    tokenize_main()
