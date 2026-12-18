"""Tokenizer training: a new tokenizer learns to imitate a trained encoder (the
"teacher", tokenizer_conf.teacher_ckpt), which itself is not updated.

The training audio comes from the corpus's token dataset; its old tokens are unused.
"""

from __future__ import annotations

from ..pretraining.engine import build_dataloaders  # noqa: F401

def build_model(config: dict):
    from ..data.audio import fbank_stats
    from ..inference.model import OpenBeats
    from ..nets.pretrain_model import BeatsTokenizerPretrainModel
    from ..nets.tokenizer import BeatsTokenizer, BeatsTokenizerPretrainingPredictor

    encoder_conf = config["encoder_conf"]
    beats_config = encoder_conf["beats_config"]
    teacher_ckpt = (config.get("tokenizer_conf") or {}).get("teacher_ckpt")
    if not teacher_ckpt:
        raise ValueError(
            "Set tokenizer_conf.teacher_ckpt (e.g. -O tokenizer_conf.teacher_ckpt=enc.pt)."
        )

    # Freeze the teacher. Otherwise its weights would be handed to the optimizer, and
    # weight decay would slowly change them.
    teacher = OpenBeats.from_pretrained(teacher_ckpt).encoder.requires_grad_(False)
    tokenizer = BeatsTokenizer(tokenizer_config=beats_config, **fbank_stats(encoder_conf))
    predictor = BeatsTokenizerPretrainingPredictor(beats_config)
    if predictor.decoder_norm.normalized_shape[0] != teacher.output_size():
        raise ValueError(
            f"beats_config.decoder_embed_dim={predictor.decoder_norm.normalized_shape[0]} "
            f"must equal the teacher's output dim {teacher.output_size()}."
        )
    return BeatsTokenizerPretrainModel(
        tokenizer, predictor, teacher, **config.get("model_conf", {})
    )
