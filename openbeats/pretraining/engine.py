"""Encoder pretraining: mask parts of the audio and train the encoder to predict the
tokens stored in the token dataset for the masked patches."""

from __future__ import annotations

import logging

logger = logging.getLogger("openbeats.pretrain")

def build_model(config: dict):
    from ..data.audio import fbank_stats
    from ..nets.encoder import BeatsEncoder, BeatsPretrainingPredictor
    from ..nets.pretrain_model import BeatsPretrainModel

    encoder_conf = config["encoder_conf"]
    beats_config = encoder_conf["beats_config"]
    encoder = BeatsEncoder(input_size=0, beats_config=beats_config, is_pretraining=True,
                           **fbank_stats(encoder_conf))
    decoder = BeatsPretrainingPredictor(beats_config)
    return BeatsPretrainModel(encoder, decoder, **config.get("model_conf", {}))

def _check_dataset_compat(config: dict, meta: dict):
    """Stop early if the run config disagrees with the token dataset.

    The number of tokens and the spectrogram normalization stats must be the same as
    those used when the dataset was tokenized, or training silently learns garbage.
    """
    encoder_conf = config["encoder_conf"]
    K = encoder_conf["beats_config"].get("codebook_vocab_size", 1024)
    if int(K) != int(meta["codebook_size"]):
        raise ValueError(
            f"codebook mismatch: config codebook_vocab_size={K} but dataset "
            f"codebook_size={meta['codebook_size']}."
        )
    frontend = meta.get("frontend") or {}
    for key in ("fbank_mean", "fbank_std"):
        if key in frontend and encoder_conf.get(key) is not None:
            if abs(float(encoder_conf[key]) - float(frontend[key])) > 1e-5:
                raise ValueError(
                    f"{key} mismatch: config {encoder_conf[key]} but dataset "
                    f"{frontend[key]} (the tokenizer used the dataset's stats)."
                )
    if not config.get("model_conf", {}).get("waveform_input", False) and meta.get(
        "waveform_input", True
    ):
        logger.warning("dataset is waveform_input but model_conf.waveform_input is false.")

def build_dataloaders(config: dict, rank: int, world_size: int):
    from ..data import dataset as schema
    from ..data.loader import build_dataloader

    data_conf = config.get("data_conf", {})
    meta = schema.load_meta(data_conf["train_data"])
    _check_dataset_compat(config, meta)

    sr = (meta.get("frontend") or {}).get("sample_rate", 16000)
    min_dur, max_dur = data_conf.get("min_duration"), data_conf.get("max_duration")
    common = dict(
        batch_bins=data_conf.get("batch_bins", 3_200_000),
        num_workers=data_conf.get("num_workers", 4),
        rank=rank,
        world_size=world_size,
        min_samples=int(min_dur * sr) if min_dur else 0,
        max_samples=int(max_dur * sr) if max_dur else None,
    )
    _, train_loader, train_sampler = build_dataloader(
        data_conf["train_data"], seed=data_conf.get("seed", 0),
        max_batch_size=data_conf.get("max_batch_size"), **common)
    valid_loader = None
    if data_conf.get("valid_data"):
        _, valid_loader, _ = build_dataloader(data_conf["valid_data"], shuffle=False, **common)
    return train_loader, train_sampler, valid_loader
