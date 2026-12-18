"""openbeats-batch-infer: run a model over every clip in a manifest and save the results
to predictions.parquet, one row per clip.

Each row has the class scores if the model has a classifier, and the clip's average
embedding if --embeddings is given or the model has no classifier.
"""

import argparse
import json
import logging
import os

logger = logging.getLogger("openbeats")

def batch_infer(checkpoint, manifest, out, *, device="cpu", batch_bins=3_200_000,
                num_workers=4, max_batch_size=None, embeddings=False,
                base=None, max_layer=None) -> str:
    import torch

    from ..data.labeled import build_labeled_dataloader
    from .model import OpenBeats

    model = OpenBeats.from_pretrained(checkpoint, device=device,
                                      max_layer=max_layer, base=base)
    has_head = model.classifier is not None
    want_emb = embeddings or not has_head

    _, loader, _ = build_labeled_dataloader(manifest, None, batch_bins, shuffle=False,
                                            num_workers=num_workers,
                                            max_batch_size=max_batch_size)

    rows = []  # evaluation sets are small, so keep all rows in memory and write once
    with torch.no_grad():
        for batch in loader:
            speech = batch["speech"].to(device)
            ilens = batch["speech_lengths"].to(device)
            rep, olens, _ = model.encoder(speech, ilens, waveform_input=True)
            mask = torch.arange(rep.size(1), device=device)[None, :] < olens[:, None]
            pooled = (rep * mask.unsqueeze(-1)).sum(1) / olens.clamp(min=1).unsqueeze(-1)

            h = model.head(pooled) if has_head else None
            emb = pooled.cpu().numpy() if want_emb else None

            for k, rid in enumerate(batch["id"]):
                row = {"id": rid}
                if h is not None:
                    row["logits"] = h["logits"][k].tolist()
                    row["probs"] = h["probs"][k].tolist()
                    if "top_label" in h:
                        row["pred_label"] = h["top_label"][k]
                if emb is not None:
                    row["embedding"] = emb[k].tolist()
                rows.append(row)

    _write(out, rows, model, has_head, want_emb, checkpoint, manifest)
    logger.info("wrote %d predictions -> %s", len(rows), out)
    return out

def _write(out, rows, model, has_head, want_emb, checkpoint, manifest) -> None:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        raise SystemExit(
            "openbeats-batch-infer needs pyarrow: pip install 'openbeats[tokenize]'"
        )
    os.makedirs(out, exist_ok=True)
    meta = {
        "format": "openbeats-predictions/v1",
        "checkpoint": str(checkpoint),
        "manifest": os.path.abspath(manifest),
        "n_rows": len(rows),
        "has_head": has_head,
        "multi_label": bool(model.multi_label),
        "labels": model.labels,
        "embeddings": want_emb,
    }
    table = pa.Table.from_pylist(rows)
    table = table.replace_schema_metadata({b"openbeats_meta": json.dumps(meta).encode()})
    pq.write_table(table, os.path.join(out, "predictions.parquet"))
    with open(os.path.join(out, "predict.json"), "w") as f:
        json.dump(meta, f, indent=2)

def batch_infer_main(argv=None):
    ap = argparse.ArgumentParser(
        prog="openbeats-batch-infer",
        description="Batch OpenBEATs inference over a manifest -> predictions.parquet.")
    ap.add_argument("--checkpoint", required=True, help="HF repo id, local dir, or file.")
    ap.add_argument("--manifest", required=True,
                    help="JSONL of {id, audio, start?, end?} segments.")
    ap.add_argument("--out", required=True,
                    help="Output directory (predictions.parquet + predict.json).")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-bins", type=int, default=3_200_000,
                    help="Summed-sample budget per length-bucketed batch.")
    ap.add_argument("--max-batch-size", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--embeddings", action="store_true",
                    help="Also store the pooled encoder embedding per segment.")
    ap.add_argument("--max-layer", type=int, default=None)
    ap.add_argument("--base", default=None, help="Override base SSL repo for a fine-tune.")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    from ..utils.logs import setup_logging

    setup_logging(args.verbose)

    batch_infer(args.checkpoint, args.manifest, args.out, device=args.device,
                batch_bins=args.batch_bins, num_workers=args.num_workers,
                max_batch_size=args.max_batch_size, embeddings=args.embeddings,
                base=args.base, max_layer=args.max_layer)
