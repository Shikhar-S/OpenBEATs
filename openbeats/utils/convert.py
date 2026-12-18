"""Stage C: turn a training checkpoint into a small file for inference, holding the
weights ("model") and the settings ("cfg").

openbeats-convert keeps only the encoder (or, for a tokenizer run, the tokenizer).
The result loads with OpenBeats.from_pretrained or openbeats-tokenize --tokenizer.
openbeats-convert-cls also keeps the classification layer and saves the class names.
Given several checkpoints, their weights are averaged.
"""

from __future__ import annotations

import argparse
import logging
import os

logger = logging.getLogger("openbeats.convert")

MODEL_STATES = "mp_rank_00_model_states.pt"

def resolve_ckpt(path: str) -> str:
    """Find the weights file, given the file itself, a global_step folder, or a run
    folder (which uses its newest checkpoint)."""
    if os.path.isfile(path):
        return path
    if os.path.isdir(path):
        direct = os.path.join(path, MODEL_STATES)
        if os.path.isfile(direct):
            return direct
        latest = os.path.join(path, "latest")
        if os.path.isfile(latest):
            cand = os.path.join(path, open(latest).read().strip(), MODEL_STATES)
            if os.path.isfile(cand):
                return cand
    raise FileNotFoundError(f"No training checkpoint resolved from '{path}'.")

def extract_encoder_state_dict(obj: dict) -> dict:
    import torch

    return {k[len("encoder."):]: v.to(torch.float32)
            for k, v in obj.get("module", obj).items() if k.startswith("encoder.")}

def extract_cls_state_dict(obj: dict) -> dict:
    # Names keep their prefixes: the inference loader expects "encoder." for the
    # encoder and "decoder.linear_out" for the classification layer.
    import torch

    return {k: v.to(torch.float32)
            for k, v in obj.get("module", obj).items() if k.startswith(("encoder.", "decoder."))}

def average_state_dicts(paths: list, extract=extract_encoder_state_dict) -> dict:
    import torch

    avg = None
    for p in paths:
        sd = extract(torch.load(resolve_ckpt(p), map_location="cpu", weights_only=False))
        if avg is None:
            avg = {k: v.clone() for k, v in sd.items()}
        elif set(sd) != set(avg):
            raise ValueError(f"checkpoint {p} has mismatched keys")
        else:
            for k in avg:
                avg[k] += sd[k]
    return {k: v / len(paths) for k, v in avg.items()}

def _fbank(enc: dict) -> dict:
    return {k: enc[k] for k in ("fbank_mean", "fbank_std") if enc.get(k) is not None}

def convert(train_ckpts: list, config_path, out_path: str, *, classifier: bool = False) -> str:
    import torch
    import yaml

    if config_path is None:
        rundir = os.path.dirname(os.path.dirname(resolve_ckpt(train_ckpts[0])))
        config_path = os.path.join(rundir, "config.yaml")
    with open(config_path) as f:
        config = yaml.safe_load(f) or {}
    enc = config.get("encoder_conf") or {}

    if classifier:
        from ..data.labeled import read_label_list
        from ..finetuning.engine import init_beats_config

        label_list = (config.get("data_conf") or {}).get("label_list")
        if not label_list:
            raise ValueError(f"No data_conf.label_list in {config_path}.")
        out = {
            "model": average_state_dicts(train_ckpts, extract_cls_state_dict),
            "cfg": {**init_beats_config(config)[0], **_fbank(enc)},
            "token_list": read_label_list(label_list),
            "multi_label": (config.get("model_conf") or {}).get("classification_type")
            == "multi-label",
        }
    else:
        if not enc.get("beats_config"):
            raise ValueError(f"No encoder_conf.beats_config in {config_path}; pass the run config.")
        out = {"model": average_state_dicts(train_ckpts),
               "cfg": {**enc["beats_config"], **_fbank(enc)}}
    logger.info("%d keys -> %s", len(out["model"]), out_path)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.save(out, out_path)
    return out_path

def main(argv=None, classifier: bool = False):
    p = argparse.ArgumentParser(prog="openbeats-convert-cls" if classifier else "openbeats-convert")
    p.add_argument("--train_ckpt", nargs="+", required=True,
                   help="run dir / global_step dir / model-states file (several are averaged)")
    p.add_argument("--config", default=None, help="run config (default: <run dir>/config.yaml)")
    p.add_argument("--out", required=True, help="output checkpoint path")
    args = p.parse_args(argv)

    from .logs import setup_logging

    setup_logging()
    convert(args.train_ckpt, args.config, args.out, classifier=classifier)

def cls_main(argv=None):
    main(argv, classifier=True)

if __name__ == "__main__":
    main()
