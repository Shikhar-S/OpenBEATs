"""End-to-end gate (offline, CPU): random tokenizer + TINY encoder exercises every
stage -- dump -> pretrain (PlainEngine) -> convert -> infer -- with no downloads.
"""

import json

import numpy as np
import soundfile as sf
import yaml

from openbeats.nets.encoder import BeatsEncoder, BeatsPretrainingPredictor
from openbeats.utils.convert import convert
from openbeats.inference.model import OpenBeats
from openbeats import train as trainer
from openbeats.data.loader import build_dataloader
from openbeats.nets.pretrain_model import BeatsPretrainModel
from openbeats.train import PlainEngine
from openbeats.tokenization.dump import dump

SR = 16000
TINY = {
    "encoder_layers": 2,
    "encoder_embed_dim": 64,
    "encoder_ffn_embed_dim": 128,
    "encoder_attention_heads": 4,
    "decoder_embed_dim": 64,
    "decoder_layers": 2,
    "codebook_vocab_size": 1024,
}


def _write_corpus(tmp_path):
    manifest = tmp_path / "corpus.jsonl"
    with open(manifest, "w") as f:
        for i, (sec, freq) in enumerate([(0.6, 440), (0.8, 550), (0.7, 330), (0.5, 660)]):
            wav = tmp_path / f"clip{i}.wav"
            t = np.linspace(0, sec, int(sec * SR), endpoint=False)
            sf.write(str(wav), (0.1 * np.sin(2 * np.pi * freq * t)).astype(np.float32), SR)
            f.write(json.dumps({"id": f"clip{i}", "audio": str(wav)}) + "\n")
    return manifest


def test_dump_train_convert_infer(tmp_path):
    # ---- stage A: corpus -> codes ----
    manifest = _write_corpus(tmp_path)
    data = tmp_path / "tokens"
    dump("random", str(manifest), str(data), seed=45, batch_size=2)

    # ---- stage B: pretrain a few steps ----
    exp = tmp_path / "exp"
    _, loader, sampler = build_dataloader(
        str(data), batch_bins=SR * 2, num_workers=0, world_size=1, seed=0
    )
    enc = BeatsEncoder(input_size=0, beats_config=TINY, is_pretraining=True)
    dec = BeatsPretrainingPredictor(TINY)
    engine = PlainEngine(BeatsPretrainModel(enc, dec, waveform_input=True), lr=1e-3)
    trainer.run(
        engine, loader, sampler, max_steps=5, max_epochs=50, save_dir=str(exp),
        save_interval=5, valid_interval=0, log_interval=5, device="cpu", resume=False,
    )
    # train.py would write this; emulate it for the convert step
    with open(exp / "config.yaml", "w") as f:
        yaml.safe_dump({"encoder_conf": {"beats_config": TINY}}, f)

    # ---- stage C: export {model, cfg} ----
    out = tmp_path / "openbeats_pretrained.pt"
    convert([str(exp)], str(exp / "config.yaml"), str(out))
    assert out.is_file()

    # ---- use it via the inference path ----
    model = OpenBeats.from_pretrained(str(out))
    t = np.linspace(0, 2.0, 2 * SR, endpoint=False)
    tone = (0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    emb = model.encode(tone, SR)["patch_embeddings"]
    assert emb.ndim == 2 and emb.shape[1] == TINY["encoder_embed_dim"]
    assert emb.shape[0] > 0


def test_tokenizer_train_convert_dump(tmp_path):
    """Iteration step: frozen teacher -> train tokenizer -> export -> re-tokenize."""
    import torch

    from openbeats.data import dataset as schema
    from openbeats.tokenization import engine as tok_engine

    manifest = _write_corpus(tmp_path)
    data = tmp_path / "tokens"
    dump("random", str(manifest), str(data), seed=45, batch_size=2)

    teacher_ckpt = tmp_path / "teacher.pt"
    teacher = BeatsEncoder(input_size=0, beats_config=TINY)
    torch.save({"model": teacher.state_dict(), "cfg": TINY}, teacher_ckpt)

    config = {
        "tokenizer_conf": {"teacher_ckpt": str(teacher_ckpt)},
        "encoder_conf": {"beats_config": {**TINY, "quant_n": 16, "quant_dim": 16}},
        "model_conf": {"waveform_input": True},
        "data_conf": {"train_data": str(data), "batch_bins": SR * 2, "num_workers": 0},
    }
    model = tok_engine.build_model(config)
    teacher_before = {k: v.clone() for k, v in model.teacher.state_dict().items()}
    loader, sampler, _ = tok_engine.build_dataloaders(config, 0, 1)

    exp = tmp_path / "exp_tok"
    trainer.run(
        PlainEngine(model, lr=1e-3), loader, sampler, max_steps=3, max_epochs=50,
        save_dir=str(exp), save_interval=3, valid_interval=0, log_interval=1,
        device="cpu", resume=False,
    )
    assert bool(model.encoder.quantize.embedding.initted)
    for k, v in model.teacher.state_dict().items():
        assert torch.equal(v, teacher_before[k]), f"teacher changed: {k}"

    with open(exp / "config.yaml", "w") as f:
        yaml.safe_dump(config, f)
    tok = tmp_path / "tokenizer.pt"
    convert([str(exp)], None, str(tok))
    exported = torch.load(tok, weights_only=False)
    assert not any(k.startswith(("teacher.", "decoder.")) for k in exported["model"])
    assert exported["model"]["quantize.embedding.initted"].item() == 1.0

    data2 = tmp_path / "tokens_iter1"
    dump(str(tok), str(manifest), str(data2), batch_size=2)
    assert schema.load_meta(str(data2))["codebook_size"] == 16
    codes = [c for row in schema.read_table(str(data2))["codes"].to_pylist() for c in row]
    assert codes and min(codes) >= 1 and max(codes) <= 16
