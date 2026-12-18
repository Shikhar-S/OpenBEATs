"""The training loop shared by encoder pretraining, tokenizer training and fine-tuning.

Each task lives in an engine module with two functions: build_model(config) returns
the model, and build_dataloaders(config, rank, world_size) returns the train loader,
its sampler and an optional valid loader. The model's forward returns
(loss, stats, weight).

DeepSpeed handles the optimizer, learning-rate schedule, mixed precision and
checkpoints. Without DeepSpeed, PlainEngine stands in for it on a single CPU or GPU
and writes checkpoints in the same layout. A run picks up from the latest
checkpoint in its output directory.
"""

from __future__ import annotations

import argparse
import json
import logging
import os

import torch
from torch.distributed import ReduceOp

logger = logging.getLogger("openbeats.train")

MODEL_STATES = "mp_rank_00_model_states.pt"

def to_device(batch: dict, device: str) -> dict:
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device, non_blocking=True) if torch.is_tensor(v) else v
    return out

def _scalarize(stats: dict) -> dict:
    """Keep only the single-number entries of a stats dict, as plain floats."""
    out = {}
    for k, v in stats.items():
        if torch.is_tensor(v):
            if v.numel() == 1:
                out[k] = float(v)
        elif isinstance(v, (int, float)):
            out[k] = float(v)
    return out

class _NoopMonitor:
    def write_events(self, events):
        pass

class PlainEngine:
    """A single-process replacement for the DeepSpeed engine, for machines without it.

    It offers the same methods the loop calls and saves checkpoints in the same
    folder layout, so convert and resume work the same way.
    """

    def __init__(self, model, lr=1e-4, weight_decay=0.01, grad_clip=1.0, device="cpu"):
        self.module = model.to(device)
        self.device = device
        self.optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr, weight_decay=weight_decay,
        )
        self.grad_clip = grad_clip
        self.global_steps = 0
        self.monitor = _NoopMonitor()

    def __call__(self, **batch):
        return self.module(**batch)

    def train(self):
        self.module.train()

    def eval(self):
        self.module.eval()

    def backward(self, loss):
        loss.backward()

    def step(self):
        if self.grad_clip:
            torch.nn.utils.clip_grad_norm_(self.module.parameters(), self.grad_clip)
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.global_steps += 1

    def get_lr(self):
        return [g["lr"] for g in self.optimizer.param_groups]

    def save_checkpoint(self, save_dir, tag=None, client_state=None, **kwargs):
        tag = tag or f"global_step{self.global_steps}"
        ckpt_dir = os.path.join(save_dir, tag)
        os.makedirs(ckpt_dir, exist_ok=True)
        torch.save(
            {
                "module": self.module.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "global_steps": self.global_steps,
                "client_state": client_state or {},
            },
            os.path.join(ckpt_dir, MODEL_STATES),
        )
        with open(os.path.join(save_dir, "latest"), "w") as f:
            f.write(tag)
        return ckpt_dir

    def load_checkpoint(self, load_dir, tag=None, **kwargs):
        latest = os.path.join(load_dir, "latest")
        if tag is None:
            if not os.path.isfile(latest):
                return None, None
            tag = open(latest).read().strip()
        path = os.path.join(load_dir, tag, MODEL_STATES)
        obj = torch.load(path, map_location=self.device, weights_only=False)
        self.module.load_state_dict(obj["module"])
        if "optimizer" in obj:
            self.optimizer.load_state_dict(obj["optimizer"])
        self.global_steps = obj.get("global_steps", 0)
        return path, obj.get("client_state", {})

class BestTracker:
    """Save the weights with the best validation score to <save_dir>/best.

    The score is also written to best.json, so a resumed run remembers it.
    """

    def __init__(self, save_dir, metric, mode="max"):
        self.save_dir = save_dir
        self.metric = metric
        self.mode = mode
        self.value = None
        self.step = None
        self._load()

    def _best_json(self):
        return os.path.join(self.save_dir, "best.json")

    def _load(self):
        path = self._best_json()
        if not os.path.isfile(path):
            return
        with open(path) as f:
            d = json.load(f)
        if d.get("metric") == self.metric and d.get("mode") == self.mode:
            self.value, self.step = d.get("value"), d.get("step")

    def is_better(self, v) -> bool:
        if v is None:
            return False
        if self.value is None:
            return True
        return v > self.value if self.mode == "max" else v < self.value

    def update(self, engine, metrics, step) -> bool:
        v = metrics.get(self.metric)
        if not self.is_better(v):
            return False
        self.value, self.step = v, step
        meta = {"metric": self.metric, "mode": self.mode, "value": v, "step": step}
        best_dir = os.path.join(self.save_dir, "best")
        os.makedirs(best_dir, exist_ok=True)
        torch.save(
            {"module": engine.module.state_dict(), "global_steps": step, "best": meta},
            os.path.join(best_dir, MODEL_STATES),
        )
        with open(self._best_json(), "w") as f:
            json.dump(meta, f, indent=2)
        logger.info("[best] %s=%.4f at step %d -> %s", self.metric, v, step, best_dir)
        return True

def _maybe_dist():
    """Return this process's rank, the number of processes, and the distributed
    module (None when running on a single process)."""
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size(), dist
    return 0, 1, None

def _step_loss(loss, weight, world_size):
    # Same as ESPnet: DeepSpeed averages gradients over GPUs, so multiply by the
    # number of GPUs to undo that, and divide by the batch weight.
    return (loss / weight * world_size).sum()

def _prune_checkpoints(save_dir, keep_last, keep_milestone_every=0):
    """Delete old checkpoint folders to save disk space.

    Kept: the newest checkpoint, the keep_last newest ones, and every checkpoint
    whose step is a multiple of keep_milestone_every. If both settings are 0,
    nothing is deleted.
    """
    keep_last = keep_last or 0
    keep_milestone_every = keep_milestone_every or 0
    if keep_last <= 0 and keep_milestone_every <= 0:
        return
    import re
    import shutil

    dirs = []
    for name in os.listdir(save_dir):
        m = re.fullmatch(r"global_step(\d+)", name)
        p = os.path.join(save_dir, name)
        if m and os.path.isdir(p):
            dirs.append((int(m.group(1)), p))
    if not dirs:
        return
    dirs.sort()
    keep = {dirs[-1][1]}
    if keep_last > 0:
        keep.update(p for _, p in dirs[-keep_last:])
    if keep_milestone_every > 0:
        keep.update(p for step, p in dirs if step % keep_milestone_every == 0)
    for _, p in dirs:
        if p not in keep:
            shutil.rmtree(p, ignore_errors=True)

def run(
    engine,
    train_loader,
    train_sampler,
    *,
    valid_loader=None,
    max_steps=100000,
    max_epochs=1000,
    save_dir="exp",
    save_interval=10000,
    valid_interval=10000,
    log_interval=50,
    keep_last_n=5,
    keep_milestone_every=0,
    device="cuda",
    resume=True,
):
    """Train until max_steps or max_epochs, validating and saving at fixed step intervals."""
    rank, world_size, dist = _maybe_dist()
    os.makedirs(save_dir, exist_ok=True)

    def save(epoch):
        engine.save_checkpoint(save_dir, client_state={"epoch": epoch})
        if rank == 0:
            _prune_checkpoints(save_dir, keep_last_n, keep_milestone_every)

    # Only models that name a selection_metric (the classifier does) keep a best checkpoint.
    best_tracker = None
    metric = getattr(engine.module, "selection_metric", None)
    if rank == 0 and metric and valid_loader is not None:
        best_tracker = BestTracker(save_dir, metric,
                                   getattr(engine.module, "selection_mode", "max"))

    start_epoch = 0
    if resume:
        _, client = engine.load_checkpoint(save_dir)
        if client:
            start_epoch = client.get("epoch", 0)
            logger.info("resumed at step %d, epoch %d", engine.global_steps, start_epoch)

    epoch = start_epoch
    for epoch in range(start_epoch, max_epochs):
        train_sampler.set_epoch(epoch)
        engine.train()
        # As in ESPnet, all GPUs stop the epoch together as soon as one of them runs out
        # of batches. Otherwise the others would wait forever for it to sync.
        iterator_stop = torch.zeros(1, device=device)
        it = iter(train_loader)
        while True:
            if dist is not None:
                dist.all_reduce(iterator_stop, ReduceOp.SUM)
                if iterator_stop.item() > 0:
                    break
            try:
                batch = next(it)
            except StopIteration:
                if dist is not None:
                    iterator_stop.fill_(1)
                    dist.all_reduce(iterator_stop, ReduceOp.SUM)
                break

            loss, stats, weight = engine(**to_device(batch, device))
            engine.backward(_step_loss(loss, weight, world_size))
            engine.step()

            step = engine.global_steps
            if step % log_interval == 0 and rank == 0:
                lr = engine.get_lr()[0]
                scalars = _scalarize(stats)
                extra = "".join(f" | {k} {v:.3f}" for k, v in scalars.items() if k != "loss")
                logger.info("epoch %d step %d | loss %.4f%s | lr %.2e",
                            epoch, step, scalars.get("loss", float("nan")), extra, lr)
                engine.monitor.write_events(
                    [(f"train/{k}", v, step) for k, v in scalars.items()]
                    + [("train/lr", lr, step)]
                )
            if valid_loader is not None and valid_interval and step % valid_interval == 0:
                metrics = validate(engine, valid_loader, world_size, dist, device, step, rank)
                if best_tracker is not None:
                    best_tracker.update(engine, metrics, step)
                engine.train()
            if save_interval and step % save_interval == 0:
                save(epoch)
            if step >= max_steps:
                break
        if engine.global_steps >= max_steps:
            logger.info("reached max_steps=%d; stopping.", max_steps)
            break

    save(epoch)

@torch.no_grad()
def validate(engine, loader, world_size, dist, device, step, rank):
    engine.eval()
    # The classifier collects its predictions during validation so that accuracy or
    # mAP can be computed over the whole validation set at the end.
    module = engine.module
    has_epoch = hasattr(module, "compute_epoch_metrics")
    if has_epoch:
        module.reset_epoch_metrics()

    total_loss = torch.zeros(1, device=device)
    n = 0
    for batch in loader:
        batch = to_device(batch, device)
        loss, stats, weight = engine(**batch)
        total_loss += stats["loss"].reshape(1).to(device)
        n += 1
    if dist is not None:
        cnt = torch.tensor([n], device=device, dtype=total_loss.dtype)
        dist.all_reduce(total_loss, ReduceOp.SUM)
        dist.all_reduce(cnt, ReduceOp.SUM)
        n = int(cnt.item())
    mean_loss = (total_loss / max(n, 1)).item()

    metrics = {}
    if has_epoch:
        preds, targets = module.pop_epoch_buffers()
        if dist is not None:
            preds, targets = _gather_epoch(preds, targets, dist)
        if rank == 0 and preds is not None:
            metrics = module.compute_epoch_metrics(preds, targets)

    if rank == 0:
        extra = "".join(f" | {k} {v:.4f}" for k, v in metrics.items())
        logger.info("[valid] step %d | loss %.4f%s", step, mean_loss, extra)
        engine.monitor.write_events(
            [("valid/loss", mean_loss, step)]
            + [(f"valid/{k}", v, step) for k, v in metrics.items()]
        )
    return {"loss": mean_loss, **metrics}

def _gather_epoch(preds, targets, dist):
    world = dist.get_world_size()
    gp, gt = [None] * world, [None] * world
    dist.all_gather_object(gp, preds)
    dist.all_gather_object(gt, targets)
    gp = [x for x in gp if x is not None]
    gt = [x for x in gt if x is not None]
    if not gp:
        return None, None
    return torch.cat(gp), torch.cat(gt)

def _env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default

def _train(engine_module, argv=None):
    p = argparse.ArgumentParser(prog="openbeats-train")
    p.add_argument("--config", required=True, help="run config YAML")
    p.add_argument("--deepspeed_config", default=None, help="DeepSpeed JSON config")
    p.add_argument("--train_data", required=True, help="train token dataset dir")
    p.add_argument("--valid_data", default=None, help="valid token dataset dir")
    p.add_argument("--output_dir", required=True)
    p.add_argument(
        "--no-deepspeed",
        action="store_true",
        help="use the plain torch fallback engine (CPU / no DeepSpeed)",
    )
    p.add_argument("--device", default=None, help="override device (default: auto)")
    p.add_argument("--override", "-O", action="append", default=[], metavar="KEY=VAL",
                   help="override a config field by dotted path, repeatable "
                        "(e.g. -O data_conf.batch_bins=24000000)")
    args = p.parse_args(argv)

    import yaml

    from .utils.logs import setup_logging

    setup_logging()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Apply -O overrides, e.g. -O data_conf.batch_bins=2000000. The value is parsed
    # as YAML, so numbers and booleans get the right type.
    for item in args.override:
        path, val = item.split("=", 1)
        keys = path.split(".")
        node = config
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        node[keys[-1]] = yaml.safe_load(val)

    local_rank = _env_int("LOCAL_RANK", 0)
    rank = _env_int("RANK", 0)
    world_size = _env_int("WORLD_SIZE", 1)

    deepspeed = None
    if not args.no_deepspeed:
        try:
            import deepspeed
        except ImportError:
            logger.warning("deepspeed not installed; falling back to plain engine.")
    device = args.device or (f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if deepspeed is not None and world_size > 1:
        deepspeed.init_distributed(dist_backend="nccl")

    if rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, "config.yaml"), "w") as f:
            yaml.safe_dump(config, f, sort_keys=False)

    data_conf = config.setdefault("data_conf", {})
    data_conf["train_data"] = args.train_data
    if args.valid_data:
        data_conf["valid_data"] = args.valid_data

    model = engine_module.build_model(config)
    train_loader, train_sampler, valid_loader = engine_module.build_dataloaders(
        config, rank, world_size
    )

    train_conf = config.get("train_conf", {})
    if deepspeed is not None:
        with open(args.deepspeed_config) as f:
            ds_config = json.load(f)
        run_name = os.path.basename(os.path.normpath(args.output_dir))
        tb = ds_config.setdefault("tensorboard", {})
        tb.setdefault("enabled", True)
        tb.setdefault("output_path", os.path.join(args.output_dir, "tb"))
        tb.setdefault("job_name", run_name)
        engine, _, _, _ = deepspeed.initialize(
            model=model,
            model_parameters=[p for p in model.parameters() if p.requires_grad],
            config=ds_config,
        )
    else:
        engine = PlainEngine(
            model,
            lr=train_conf.get("lr", 1e-4),
            weight_decay=train_conf.get("weight_decay", 0.01),
            grad_clip=train_conf.get("grad_clip", 1.0),
            device=device,
        )

    run(
        engine,
        train_loader,
        train_sampler,
        valid_loader=valid_loader,
        max_steps=train_conf.get("max_steps", 400_000),
        max_epochs=train_conf.get("max_epochs", 1000),
        save_dir=args.output_dir,
        save_interval=train_conf.get("save_interval", 10_000),
        valid_interval=train_conf.get("valid_interval", 10_000),
        log_interval=train_conf.get("log_interval", 50),
        keep_last_n=train_conf.get("keep_last_n", 5),
        keep_milestone_every=train_conf.get("keep_milestone_every", 0),
        device=device,
    )

    if rank == 0 and torch.cuda.is_available() and str(device).startswith("cuda"):
        logger.info(
            "peak CUDA memory: %.1f GB (batch_bins=%s)",
            torch.cuda.max_memory_allocated(device) / 1e9,
            config.get("data_conf", {}).get("batch_bins"),
        )

def train_encoder_main(argv=None):
    """openbeats-train-encoder: pretrain the encoder to predict the tokens of masked patches."""
    from .pretraining import engine

    _train(engine, argv)

def finetune_main(argv=None):
    """openbeats-finetune: fine-tune the encoder as a classifier.

    --train_data and --valid_data are manifests with a label on each line. The run
    config names the pretrained checkpoint (finetune_conf.init_ckpt) and the file
    listing the class names (data_conf.label_list).
    """
    from .finetuning import engine

    _train(engine, argv)

def train_tokenizer_main(argv=None):
    """openbeats-train-tokenizer: train a new tokenizer to imitate a trained encoder.

    --train_data and --valid_data are the corpus's token datasets; only their audio is
    used, not the old tokens. The run config names the encoder to imitate
    (tokenizer_conf.teacher_ckpt), normally the encoder from the previous iteration.
    """
    from .tokenization import engine

    _train(engine, argv)

if __name__ == "__main__":
    train_encoder_main()
