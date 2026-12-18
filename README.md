# OpenBEATs

[OpenBEATs](https://arxiv.org/abs/2507.14129) is a general-purpose audio
encoder pre-trained on speech, music, environmental sound, and bioacoustics.
This package runs it on audio and
returns patch-level embeddings, plus class probabilities when a fine-tuned
checkpoint is used.

## Install

```bash
pip install openbeats
```

This adds two commands, `openbeats-infer` and `openbeats-download`. The
dependencies are kept light (torch, torchaudio, numpy, huggingface-hub, pyyaml,
soundfile), and torch is pinned loosely so an existing build is not replaced. To
avoid touching an existing environment, install it in its own with
[uv](https://docs.astral.sh/uv/) or pipx:

```bash
uv tool install openbeats     # or: pipx install openbeats
```

## Usage

### From the command line

```bash
openbeats-infer --checkpoint espnet/OpenBEATS-Large-i2-as20k \
    --audio audio.wav --out embeddings.npz
```

`--checkpoint` takes a Hugging Face repo id (downloaded automatically), a local
directory, or a checkpoint file. The `.npz` holds `patch_embeddings`
`(num_patches, 1024)`, plus `logits` and `probs` when the checkpoint has a
classifier. Other options: `--device cuda`, `--max-layer N`, and
`--chunk-seconds 10` for long recordings.

### From Python

```python
from openbeats.inference.model import OpenBeats
from openbeats.data.audio import load_audio

model = OpenBeats.from_pretrained("espnet/OpenBEATS-Large-i2-as20k", device="cuda")
out = model.encode_file("audio.wav")    # any sample rate; chunk_seconds=10 for long audio

wav, sr = load_audio("audio.wav")       # or a 16 kHz mono float array
out = model.encode(wav, sr)
print(out["patch_embeddings"].shape)    # (num_patches, 1024)
```

### Batch inference

Writes `predictions.parquet` under `--out` (needs the `tokenize` extra):

```bash
openbeats-batch-infer --checkpoint openbeats_cls.pt \
    --manifest clips.jsonl --out preds/     # jsonl: {"id","audio"[,"start","end"]}
```

Pass `--embeddings` to also store the mean-pooled embedding per clip.

## Checkpoints

The variants (Base and Large, plus AudioSet and bioacoustics fine-tunes) live in
the [espnet OpenBEATs collection](https://huggingface.co/collections/espnet/openbeats).

## Pretraining (optional)

Beyond inference, the package can tokenize a corpus and pretrain the encoder from
scratch — no ESPnet dependency. Install the extras you need:

```bash
pip install "openbeats[tokenize]"   # stage A only (pyarrow, einops)
pip install "openbeats[train]"      # stages A–C (adds deepspeed, wandb, …)
```

```bash
# A. tokenize a corpus -> a Parquet code dataset
#    (use a real BeatsTokenizer checkpoint, or the seed-deterministic random one)
openbeats-tokenize --tokenizer random --seed 45 \
    --manifest corpus.jsonl --out data/tokens_train     # jsonl: {"id","audio"} or a path/line
openbeats-tokens stats data/tokens_train                # inspect / validate

# B. pretrain the encoder (torchrun; single- or multi-node; auto-resumes)
torchrun --standalone --nproc_per_node=8 -m openbeats.train \
    --config conf/pretrain_large.yaml \
    --deepspeed_config conf/ds_openbeats_large.json \
    --train_data data/tokens_train --valid_data data/tokens_valid \
    --output_dir exp/openbeats_large

# C. export a lightweight inference checkpoint, then use it
openbeats-convert --train_ckpt exp/openbeats_large --out openbeats_large_pretrained.pt
openbeats-infer --checkpoint openbeats_large_pretrained.pt --audio audio.wav
```

### Tokenizer iterations

BEATs alternates between the encoder and the acoustic tokenizer. Iteration 0 uses the
random tokenizer above; each later iteration distills a tokenizer from the previous
encoder, re-tokenizes the corpus, and pretrains the next encoder on the new codes:

```bash
# train tokenizer k from a frozen encoder k-1 (codes in the token dataset are ignored)
torchrun --standalone --nproc_per_node=8 -m openbeats.tokenization \
    --config conf/tokenizer_large.yaml \
    --deepspeed_config conf/ds_openbeats_base.json \
    --train_data data/tokens_train --output_dir exp/tokenizer_iter1 \
    -O tokenizer_conf.teacher_ckpt=openbeats_large_pretrained.pt
openbeats-convert --train_ckpt exp/tokenizer_iter1 --out tokenizer_iter1.pt

# re-tokenize with it, then run stage B on data/tokens_iter1_train
openbeats-tokenize --tokenizer tokenizer_iter1.pt --config conf/tokenizer_large.yaml \
    --manifest corpus.jsonl --out data/tokens_iter1_train
```

## Fine-tuning (optional)

Multi-class or multi-label classification, full fine-tuning or a frozen-encoder
linear probe (`finetune_conf.freeze_encoder`). The run config sets
`finetune_conf.init_ckpt`, `data_conf.label_list` and `model_conf.classification_type`.

```bash
# A. fine-tune on a labeled manifest ({"id","audio","label"} + a labels.txt)
openbeats-finetune \
    --config finetune.yaml --deepspeed_config ds_finetune.json \
    --train_data train.jsonl --valid_data valid.jsonl \
    --output_dir exp/cls

# B. export the best-on-valid checkpoint, then run it like any other
openbeats-convert-cls --train_ckpt exp/cls/best --out openbeats_cls.pt
openbeats-infer --checkpoint openbeats_cls.pt --audio audio.wav   # -> logits/probs + labels
```

## Citation

If you use OpenBEATs, please cite:

```bibtex
@INPROCEEDINGS{11230965,
  author={Bharadwaj, Shikhar and Cornell, Samuele and Choi, Kwanghee and Fukayama, Satoru and Shim, Hye-Jin and Deshmukh, Soham and Watanabe, Shinji},
  booktitle={2025 IEEE Workshop on Applications of Signal Processing to Audio and Acoustics (WASPAA)},
  title={OpenBEATs: A Fully Open-Source General-Purpose Audio Encoder},
  year={2025},
  pages={1-5},
  doi={10.1109/WASPAA66052.2025.11230965}}
```

If you use the checkpoints trained for our ICME 2025 Audio Encoder Challenge submission, please also cite:

```bibtex
@article{bharadwaj2026cmu,
  title={The CMU-AIST submission for the ICME 2025 Audio Encoder Challenge},
  author={Bharadwaj, Shikhar and Cornell, Samuele and Choi, Kwanghee and Shim, Hye-jin and Deshmukh, Soham and Fukayama, Satoru and Watanabe, Shinji},
  journal={arXiv preprint arXiv:2601.16273},
  year={2026}
}
```
