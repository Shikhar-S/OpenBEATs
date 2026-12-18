"""Loads OpenBEATs checkpoints, which come in two formats, into one common form.

- Pretrained encoders (shikhar7ssu/OpenBEATs-*) are a single file holding both the
  settings ("cfg") and the weights ("model").
- ESPnet fine-tunes (espnet/OpenBEATS-*-<task>) are a weights file plus a
  config.yaml, but neither says how the encoder is built. Those settings are taken
  from the pretrained encoder the fine-tune started from.
"""

import logging
import os
import re
from dataclasses import dataclass
from typing import Optional

from .hub import download_checkpoint, find_artifacts

logger = logging.getLogger("openbeats")

_CLASSIFIER_KEYS = ("classifier.weight", "head.weight", "output_layer.weight",
                    "decoder.linear_out.weight")

@dataclass
class Checkpoint:
    cfg: dict                           # encoder settings (beats_config)
    weights: dict                       # all model weights
    labels: Optional[list] = None       # class names, if there is a classifier
    multi_label: bool = False           # True: sigmoid per class; False: softmax

def encoder_state_dict(weights: dict) -> dict:
    """Return just the encoder weights. ESPnet prefixes their names with "encoder.",
    which is removed."""
    if "patch_embedding.weight" in weights:
        return weights
    if "encoder.patch_embedding.weight" in weights:
        return {k[8:]: v for k, v in weights.items() if k.startswith("encoder.")}
    return weights

def build_classifier(weights: dict, in_features: int):
    """Build the classification layer from the weights, if there is one.

    A layer only counts if its input size matches the encoder output, so other
    layers (such as a pretraining predictor) aren't mistaken for a classifier.
    """
    import torch

    for key in _CLASSIFIER_KEYS:
        full = next((k for k in weights if k.endswith(key)), None)
        if full is None or weights[full].ndim != 2 or weights[full].shape[1] != in_features:
            continue
        w, bias_key = weights[full], full[:-6] + "bias"
        head = torch.nn.Linear(w.shape[1], w.shape[0], bias=bias_key in weights)
        head.load_state_dict({"weight": w, **({"bias": weights[bias_key]} if bias_key in weights else {})})
        logger.info("Classifier head '%s' -> %d classes.", full, w.shape[0])
        return head
    return None

def _derive_base_repo(name: str) -> Optional[str]:
    """Guess, from a fine-tune's name or path, which pretrained encoder repo it
    started from. Returns None if the name doesn't say."""
    m = re.search(r"openbeats?-(base|large)-i([123])", name, re.I)
    if m:
        return f"shikhar7ssu/OpenBEATs-{m.group(1).capitalize()}-i{m.group(2)}"
    m = re.search(r"ear_(base|large).*?beats_iter(\d+)", name, re.I)  # ESPnet exp folder name
    if m:
        return f"shikhar7ssu/OpenBEATs-{m.group(1).capitalize()}-i{int(m.group(2)) + 1}"
    return None

def _base_beats_config(base_repo: str) -> dict:
    """Download a pretrained encoder repo's settings. Only its small config.yaml is
    fetched when possible."""
    import yaml

    config, _ = find_artifacts(download_checkpoint(base_repo, patterns=["*config.yaml"]))
    if config:
        bc = (yaml.safe_load(open(config)).get("encoder_conf") or {}).get("beats_config")
        if bc:
            return bc
    import torch  # no config.yaml: read the settings from the (large) checkpoint itself

    _, ckpt = find_artifacts(download_checkpoint(base_repo))
    return torch.load(ckpt, map_location="cpu", weights_only=False)["cfg"]

def load_checkpoint(checkpoint: str, base: Optional[str] = None) -> Checkpoint:
    """Find and load any OpenBEATs checkpoint (HF repo id, folder or file) as a Checkpoint."""
    import torch

    config_path, ckpt_path = _resolve(checkpoint)
    if ckpt_path is None:
        raise FileNotFoundError(f"No checkpoint found from '{checkpoint}'.")
    obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    logger.info("Loaded %s", os.path.basename(ckpt_path))

    if isinstance(obj, dict) and "cfg" in obj:  # settings and weights in one file
        return Checkpoint(obj["cfg"], obj.get("model", obj), obj.get("token_list"),
                          obj.get("multi_label", False))

    # ESPnet fine-tune: encoder settings come from the pretrained encoder it started
    # from, and class names from its config.yaml.
    if not config_path:
        raise FileNotFoundError("Bare ESPnet checkpoint needs its config.yaml.")
    import yaml

    y = yaml.safe_load(open(config_path)) or {}
    base_repo = (base or _derive_base_repo(checkpoint)
                 or _derive_base_repo((y.get("encoder_conf") or {}).get("beats_ckpt_path") or ""))
    if not base_repo:
        raise ValueError("Pass base='shikhar7ssu/OpenBEATs-<Size>-i<N>'.")
    logger.info("Base architecture from %s", base_repo)
    multi_label = (y.get("model_conf") or {}).get("classification_type") == "multi-label"
    return Checkpoint(_base_beats_config(base_repo), obj, y.get("token_list"), multi_label)

def _resolve(checkpoint: str):
    """Return (config path, checkpoint path) for a file, a folder or a HF repo id,
    downloading the repo if needed."""
    if os.path.isfile(checkpoint):
        return None, checkpoint
    if os.path.isdir(checkpoint):
        return find_artifacts(checkpoint)
    logger.info("Resolving %s from Hugging Face ...", checkpoint)
    return find_artifacts(download_checkpoint(checkpoint))
