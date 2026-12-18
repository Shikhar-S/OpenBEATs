"""Fine-tuning: a pretrained encoder with a classification layer on top, trained on
manifests that carry a label for each clip."""

from __future__ import annotations

import logging

logger = logging.getLogger("openbeats.finetune")

def init_beats_config(config: dict):
    """Return the encoder settings and pretrained weights for a fine-tuning run.

    The settings come from the pretrained checkpoint (finetune_conf.init_ckpt), with
    any values in encoder_conf.beats_config (such as dropout) replacing them. The
    weights are None when no checkpoint is given.
    """
    from ..utils.checkpoint import encoder_state_dict, load_checkpoint

    finetune_conf = config.get("finetune_conf") or {}
    cfg, weights = {}, None
    if finetune_conf.get("init_ckpt"):
        ckpt = load_checkpoint(finetune_conf["init_ckpt"], finetune_conf.get("base"))
        cfg, weights = dict(ckpt.cfg), encoder_state_dict(ckpt.weights)
    cfg.update((config.get("encoder_conf") or {}).get("beats_config") or {})
    if not cfg:
        raise ValueError("No beats_config: set finetune_conf.init_ckpt or encoder_conf.beats_config.")
    return cfg, weights

def build_model(config: dict):
    from ..data.audio import fbank_stats
    from ..data.labeled import read_label_list
    from ..nets.classification_model import BeatsClassificationModel
    from ..nets.encoder import BeatsEncoder

    encoder_conf = config.get("encoder_conf", {})
    beats_config, weights = init_beats_config(config)
    encoder = BeatsEncoder(
        input_size=0,
        beats_config=beats_config,
        is_pretraining=False,
        **fbank_stats(encoder_conf, beats_config),
        specaug_config=encoder_conf.get("specaug_config"),
        roll_augment=encoder_conf.get("roll_augment", False),
        roll_interval=encoder_conf.get("roll_interval", 1600),
        use_weighted_representation=encoder_conf.get("use_weighted_representation", False),
    )
    if weights is not None:
        info = encoder.load_state_dict(weights, strict=False)
        missing = [k for k in info.missing_keys if "_pad" not in k]
        if missing:
            logger.warning("init_ckpt missing encoder keys (first 10): %s", missing[:10])

    n_classes = len(read_label_list(config["data_conf"]["label_list"]))
    model = BeatsClassificationModel(encoder, n_classes, **config.get("model_conf", {}))
    if (config.get("finetune_conf") or {}).get("freeze_encoder", False):
        model.encoder.requires_grad_(False)
    return model

def build_dataloaders(config: dict, rank: int, world_size: int):
    from ..data.labeled import build_labeled_dataloader, read_label_list

    data_conf = config["data_conf"]
    common = dict(
        label_list=read_label_list(data_conf["label_list"]),
        batch_bins=data_conf.get("batch_bins", 3_200_000),
        multi_label=config.get("model_conf", {}).get("classification_type") == "multi-label",
        num_workers=data_conf.get("num_workers", 4),
        max_batch_size=data_conf.get("max_batch_size"),
        rank=rank,
        world_size=world_size,
    )
    _, train_loader, train_sampler = build_labeled_dataloader(
        data_conf["train_data"], seed=data_conf.get("seed", 0), **common)
    valid_loader = None
    if data_conf.get("valid_data"):
        _, valid_loader, _ = build_labeled_dataloader(
            data_conf["valid_data"], shuffle=False, **common)
    return train_loader, train_sampler, valid_loader
