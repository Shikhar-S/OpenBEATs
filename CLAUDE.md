# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`openbeats` is a package for the OpenBEATs audio encoder
(paper: https://arxiv.org/abs/2507.14129). Its core is **inference**: load a checkpoint
into a vendored ESPnet/Microsoft `BeatsEncoder` and return patch embeddings
`(num_patches, 1024)`, plus logits/probs when the checkpoint has a head. The default
install is minimal (torch with lower bounds only, so it won't clobber a CUDA-matched build).

Behind optional extras, with no ESPnet dependency, it also ships the training pipeline:
- **stage A:** tokenize a corpus;
- **stage B:** pretrain the encoder with a slim DeepSpeed loop;
- **stage C:** export a `{"model","cfg"}` checkpoint;
- **tokenizer training**, the BEATs iteration step;
- **classification fine-tuning**.

## Commands

```bash
uv sync                                  # dev install
uv run pytest                            # offline unit tests
uv run pytest tests/test_encoder.py::test_chunked_encoding
OPENBEATS_INTEGRATION=1 uv run pytest    # + HF end-to-end tests (~1.2 GB download)
uv build && uv publish
```

There is no linter. Entry points are listed in `pyproject.toml [project.scripts]`.

All training CLIs (`openbeats-train-encoder`, `-train-tokenizer`, `-finetune`) take
repeatable `-O key.path=value` overrides. Under torchrun they run as
`-m openbeats.train`, `-m openbeats.tokenization` and `-m openbeats.finetuning`.
`--no-deepspeed` uses the `PlainEngine` fallback (CPU smoke tests).

## Architecture

The layout is flat (`openbeats/` at the repo root):

| Path | Contents |
|---|---|
| `nets/` | All `nn.Module` code. Mostly vendored; `classification_model.py` and the glue at the bottom of `tokenizer.py` are not |
| `data/` | Manifest, audio span loading, Parquet token schema, the shared loader/sampler/collate, labeled datasets |
| `inference/` | `OpenBeats`, plus the infer and batch-infer CLIs |
| `utils/` | Checkpoint loading, HF download, convert (stage C), token inspection, logging |
| `train.py` | The objective-agnostic loop |
| `{pretraining,tokenization,finetuning}/engine.py` | Engines providing `build_model(config)` + `build_dataloaders(config, rank, world_size) -> (train, sampler, valid)`. The model's forward returns `(loss, stats, weight)` |

- **Checkpoint formats.** `utils/checkpoint.load_checkpoint` normalizes two formats into one `Checkpoint`:
  - a self-contained `{"cfg","model"}` file;
  - a bare ESPnet fine-tune (weights + `config.yaml`, no architecture). Here the architecture comes from the base SSL repo, found by `_derive_base_repo` or set with `--base`.
- **Classifier head.** `build_classifier` loads a linear head only if its input dim matches the encoder output.
- **Vendored modeling code is verbatim ESPnet** (fork branch `audioverse_copy`, commit `0c3c8ca`):
  - `nets/encoder.py`, `nets/beats_utils.py`, `nets/tokenizer.py` (above the glue marker) and `nets/pretrain_model.py`;
  - the only permitted changes are repointed imports and `nn.Module` base classes;
  - **keep their bodies in lockstep with upstream.**

## Gotchas

- **bf16 runs through DeepSpeed `torch_autocast`, not pure `"bf16"`.**
  - The fbank (`ta_kaldi`) must run in fp32.
  - Under pure bf16 the `patch_embedding` conv weights would be bf16 and crash on the fp32 fbank.
  - The DS configs also set `torch_adam: true`, which avoids the FusedAdam JIT.
- **Equal per-rank batch counts.** `LengthBucketBatchSampler` drops the remainder so every rank steps the same number of times. Without it, the DeepSpeed gradient all-reduce and the tokenizer codebook all-reduce deadlock.
- **Codes are stored as 1..K** (0 reserved), so the vendored `target-1` / `ignore_id=-2` works. Collate pads targets and labels with -1.
- **fbank stats come from the run config.**
  - `openbeats-tokenize --config` records them in the dataset metadata.
  - `pretraining/engine._check_dataset_compat` fails on a stats or codebook mismatch.
  - Defaults are in `data/audio.py`.
- **Fine-tuning:**
  - The head is named `decoder.linear_out` so the inference loader picks it up.
  - The architecture is the `init_ckpt` cfg under `encoder_conf.beats_config` overrides (`finetuning.engine.init_beats_config`, also used by `openbeats-convert-cls`).
  - Clips are padded to `MIN_SAMPLES`; shorter clips give zero patches and NaN.
  - `BestTracker` keeps `<run>/best`, the directory to export from.
- **Tokenizer training:**
  - The teacher (`tokenizer_conf.teacher_ckpt`) must stay `requires_grad_(False)`, or AdamW weight decay drifts it.
  - The EMA codebook is synced by `all_reduce` every forward and k-means initialized on rank 0's first batch.
  - Export one checkpoint; averaging de-normalizes the codebook.
  - ESPnet's tokenizer yamls nest fbank stats where nothing reads them, so it effectively used 15.41663/6.55582.
- **Tests stay offline.** They use the `TINY` 64-dim config and the seeded random tokenizer. `tests/test_e2e.py` runs dump → train → convert → infer, and tokenizer training, on synthetic clips.
- **Recipes** live in gitignored `recipes/<corpus>/` (`prepare_manifest.py` → configs → slurm). `recipes/watkins/` is the reference. The package ships only the generic `openbeats/conf/` configs.
