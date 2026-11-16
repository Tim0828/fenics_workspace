"""Train the U-Net surrogate (plan §5, M4: data loss only).

    python -m surrogate.train --config surrogate/configs/m4_baseline.yaml
    python -m surrogate.train --config ... --resume      # continue a run

A run directory holds ``config.yaml`` (the settings used), ``normalisation.json``
(target statistics of the train split), ``log.jsonl`` (one line per epoch),
``loss.png`` and ``checkpoints/{last,best}.pt``. ``best`` is chosen by the
validation loss. Mixed precision (fp16 autocast + gradient scaling) is used
on CUDA only.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import os
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Sampler


from surrogate.data import (Normalisation, ShardDataset, Weights,
                            compute_normalisation)
from surrogate.losses import data_loss
from surrogate.model import UNet, UNetConfig, parameter_count

# GradScaler skips the first optimizer step(s) while it calibrates its scale;
# the scheduler still steps, which PyTorch warns about. That shifts the
# schedule by a step or two and is harmless.
warnings.filterwarnings("ignore", message="Detected call of `lr_scheduler.step\\(\\)`")


@dataclass
class TrainConfig:
    data: str = "data/v1"
    run: str = "runs/m4_baseline_v2"
    train_split: str = "train"
    validation_split: str = "validation"
    epochs: int = 100
    batch_size: int = 4
    accumulation_steps: int = 1      # optimizer step every N batches
    learning_rate: float = 5e-4
    min_learning_rate: float = 1e-5
    weight_decay: float = 1e-4
    warmup_steps: int = 500
    gradient_clip: float = 1.0
    max_skipped_batches: int = 10    # consecutive non-finite batches tolerated
    amp: bool = True                 # only takes effect on CUDA
    num_workers: int = 4
    flip: bool = True
    loss_epsilon: float = 1e-3
    channel_weights: tuple[float, float, float] = (1.0, 1.0, 1.0)
    weights: Weights = field(default_factory=Weights)
    model: UNetConfig = field(default_factory=UNetConfig)
    seed: int = 0
    device: str = "auto"

    @classmethod
    def from_dict(cls, data: dict) -> "TrainConfig":
        data = dict(data)
        if "weights" in data:
            data["weights"] = Weights(**data["weights"])
        if "model" in data:
            model = dict(data["model"])
            # Configs saved before the transition norms existed describe the
            # architecture without them (every config saved since has the key).
            model.setdefault("normalise_transitions", False)
            if "channel_multipliers" in model:
                model["channel_multipliers"] = tuple(model["channel_multipliers"])
            data["model"] = UNetConfig(**model)
        if "channel_weights" in data:
            data["channel_weights"] = tuple(data["channel_weights"])
        return cls(**data)

    def as_dict(self) -> dict:
        data = dataclasses.asdict(self)
        data["model"] = self.model.as_dict()
        data["channel_weights"] = list(self.channel_weights)
        return data


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


class EpochSampler(Sampler):
    """Random order that depends only on ``seed`` and ``epoch``.

    The DataLoader's own generator also seeds its workers, and persistent
    workers change when that happens, so a resumed run would shuffle
    differently. Set ``epoch`` before each epoch.
    """

    def __init__(self, size: int, seed: int):
        self.size, self.seed, self.epoch = size, seed, 0

    def __len__(self) -> int:
        return self.size

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        return iter(torch.randperm(self.size, generator=generator).tolist())


def make_loader(dataset, config: TrainConfig, device: torch.device,
                shuffle: bool, seed: int) -> DataLoader:
    workers = config.num_workers
    return DataLoader(
        dataset, batch_size=config.batch_size, drop_last=shuffle,
        sampler=EpochSampler(len(dataset), seed) if shuffle else None,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
        # The parent is multi-threaded (PyTorch); fork could deadlock.
        multiprocessing_context="forkserver" if workers > 0 else None)


def make_scheduler(optimizer, config: TrainConfig, total_steps: int):
    """Linear warmup followed by cosine decay, stepped per batch."""
    warmup = max(1, min(config.warmup_steps, total_steps - 1))
    return torch.optim.lr_scheduler.SequentialLR(optimizer, [
        torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1e-2,
                                          total_iters=warmup),
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, total_steps - warmup),
            eta_min=config.min_learning_rate),
    ], milestones=[warmup])


def to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
            for k, v in batch.items()}


class StepTracer:
    """Records every optimizer step to ``trace.jsonl`` (``train --trace``).

    Per step (with accumulation: the last batch of the group): epoch, batch,
    samples, loss, learning rate, gradient norm before clipping (inf/NaN if
    the gradients overflowed), GradScaler scale before and after the update
    (a decrease means the step was skipped), the peak |activation| of the
    residual stream in the step's forward passes (fp16 overflows at 65504;
    needs ``attach``), and after the step the largest
    |weight|, the largest |change| of a weight, the largest Adam second
    moment, the number of non-finite weights and the first parameter that
    holds one.

    It keeps a GPU copy of model and optimizer from before the latest step.
    At the first non-finite loss of a run of them it saves the current
    state to ``checkpoints/nonfinite.pt`` and the state before the last
    step, i.e. before the step that broke the weights, to
    ``checkpoints/before_nonfinite.pt`` (both readable with
    ``diagnose_nonfinite --checkpoint ...``).
    """

    def __init__(self, run: Path):
        self.path = run / "trace.jsonl"
        self.directory = run / "checkpoints"
        self.epoch = 0
        self.previous = None  # state before the latest step
        self.last_row = None
        self.stream: list[torch.Tensor] = []  # peaks of the residual stream
        self.handles = []

    def attach(self, model):
        """Record the peak |output| of every residual block and sampling
        convolution (the residual stream) in training forwards; validation
        (eval mode) is ignored."""
        from surrogate.model import ResidualBlock

        def hook(module, inputs, output):
            if module.training:
                self.stream.append(output.detach().abs().amax().float())

        for name, module in model.named_modules():
            if isinstance(module, ResidualBlock) or name.startswith(("downsample.",
                                                                     "upsample.")):
                self.handles.append(module.register_forward_hook(hook))

    def detach(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def discard(self):
        """Forget the stream peaks of a skipped accumulation group."""
        self.stream.clear()

    @torch.no_grad()
    def before_step(self, model, optimizer):
        self.previous = {
            "model": {k: v.detach().clone() for k, v in model.state_dict().items()},
            "optimizer": copy.deepcopy(optimizer.state_dict()),
            "epoch": self.epoch}

    @torch.no_grad()
    def step(self, batch: int, samples, loss: float, grad_norm, scale_before: float,
             scale_after: float, model, optimizer, learning_rate: float):
        names, params = zip(*model.named_parameters())
        # Stacked reductions propagate NaN (Python's max would not) and need
        # one synchronisation instead of one per tensor.
        largest = torch.stack([p.abs().amax() for p in params]).amax()
        bad_per = torch.stack([(~torch.isfinite(p)).sum() for p in params])
        before = self.previous["model"] if self.previous else None
        change = (torch.stack([(p - before[n]).abs().amax()
                               for n, p in zip(names, params)]).amax()
                  if before else torch.tensor(0.0))
        moments = [s["exp_avg_sq"].amax() for s in optimizer.state.values()
                   if "exp_avg_sq" in s]
        moment = torch.stack(moments).amax() if moments else torch.tensor(0.0)
        stream = torch.stack(self.stream).amax() if self.stream else torch.tensor(0.0)
        self.stream.clear()
        bad_list = bad_per.tolist()
        first_bad = next((n for n, b in zip(names, bad_list) if b), None)
        row = {"epoch": self.epoch, "batch": batch, "samples": samples, "loss": loss,
               "learning_rate": learning_rate, "grad_norm": float(grad_norm),
               "scale_before": scale_before, "scale_after": scale_after,
               "max_abs_weight": largest.item(), "max_abs_change": change.item(),
               "max_exp_avg_sq": moment.item(), "max_stream": stream.item(),
               "nonfinite_weights": int(sum(bad_list)),
               "first_nonfinite_parameter": first_bad}
        self.last_row = row
        # NaN/Infinity are written as such (Python reads them back).
        with open(self.path, "a") as handle:
            handle.write(json.dumps(row) + "\n")

    def nonfinite(self, batch: int, samples, model, optimizer):
        """Save the state now and before the last step (called at the first
        non-finite loss of a run of them)."""
        save_atomic({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "epoch": self.epoch, "batch": batch, "samples": samples},
                    self.directory / "nonfinite.pt")
        if self.previous is not None:
            save_atomic({**self.previous, "last_step": self.last_row},
                        self.directory / "before_nonfinite.pt")


def run_epoch(model, loader, config: TrainConfig, device, optimizer=None,
              scheduler=None, scaler=None, log=print,
              tracer: StepTracer | None = None) -> dict:
    """One pass over ``loader``; trains if ``optimizer`` is given.

    A non-finite training loss skips its accumulation group (logged with the
    sample indices). The run still stops after more than
    ``max_skipped_batches`` non-finite batches in a row or more than 5 % of
    an epoch, and on any non-finite validation loss: validation compares
    epochs, so it must see every sample.
    """
    training = optimizer is not None
    model.train(training)
    use_amp = config.amp and device.type == "cuda"
    totals = {"loss": 0.0, "u": 0.0, "v": 0.0, "p": 0.0}
    batches = counted = skipped = consecutive = 0
    discard = False  # a batch of the current accumulation group was non-finite
    accumulate = config.accumulation_steps
    if training:
        optimizer.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(training):
        for batch in loader:
            batch = to_device(batch, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=use_amp):
                prediction = model(batch["inputs"], batch["reynolds"], batch["mask"])
            loss, parts = data_loss(prediction, batch["target"], batch["weight"],
                                    config.loss_epsilon, config.channel_weights)
            # A non-finite loss (e.g. an fp16 overflow in the forward pass,
            # which GradScaler does not cover) skips the batch's accumulation
            # group; a run that keeps producing them stops.
            finite = bool(torch.isfinite(loss))
            if finite and not discard:
                consecutive = 0
            def samples():
                return batch["index"].tolist() if "index" in batch else "?"
            if not finite:
                skipped += 1
                consecutive += 1
                if tracer is not None and training and consecutive == 1:
                    tracer.nonfinite(batches, samples(), model, optimizer)
                limit = max(config.max_skipped_batches, 0.05 * len(loader))
                if (not training or consecutive > config.max_skipped_batches
                        or skipped > limit):
                    raise FloatingPointError(
                        f"Non-finite loss {loss.item()} ({consecutive} in a row, "
                        f"{skipped} in this epoch, batch {batches}, samples {samples()})")
                log(f"non-finite loss in batch {batches} (samples {samples()}): "
                    "skipping its group")
                discard = True
            if training:
                # Average over the batches of the group; the last group of an
                # epoch may be smaller, and it still steps.
                group_start = batches - batches % accumulate
                group_size = min(accumulate, len(loader) - group_start)
                if finite and not discard:
                    scaler.scale(loss / group_size).backward()
                if batches + 1 == group_start + group_size:
                    if discard:
                        discard = False  # no update, but the schedule keeps count
                        if tracer is not None:
                            tracer.discard()
                    else:
                        scaler.unscale_(optimizer)
                        grad_norm = torch.nn.utils.clip_grad_norm_(
                            model.parameters(), config.gradient_clip)
                        scale_before = scaler.get_scale()
                        if tracer is not None:
                            tracer.before_step(model, optimizer)
                        scaler.step(optimizer)
                        scaler.update()
                        if tracer is not None:
                            tracer.step(batches, samples(), loss.item(), grad_norm,
                                        scale_before, scaler.get_scale(), model,
                                        optimizer, scheduler.get_last_lr()[0])
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
            if finite:
                totals["loss"] += loss.item()
                for name, value in parts.items():
                    totals[name] += value.item()
                counted += 1
            batches += 1
    return {**{k: (v / counted if counted else math.nan) for k, v in totals.items()},
            "skipped": skipped}


def save_atomic(data: dict, path: Path):
    """torch.save to a temporary file, then rename: never a truncated file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as handle:
        torch.save(data, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def plot_log(run: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    epochs = [r["epoch"] for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(epochs, [r["train"]["loss"] for r in rows], label="train")
    ax.semilogy(epochs, [r["validation"]["loss"] for r in rows], label="validation")
    ax.set_xlabel("epoch")
    ax.set_ylabel("data loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(run / "loss.png", dpi=100)
    plt.close(fig)


def train(config: TrainConfig, resume: bool = False, log=print,
          trace: bool = False) -> Path:
    run = Path(config.run)
    checkpoints = run / "checkpoints"
    if run.exists() and (checkpoints / "last.pt").exists() and not resume:
        raise FileExistsError(f"{run} has a checkpoint; use --resume or a new run")
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    device = resolve_device(config.device)

    if resume and not (checkpoints / "last.pt").exists():
        raise FileNotFoundError(f"Nothing to resume: {checkpoints / 'last.pt'} is missing")
    if resume and (run / "normalisation.json").exists():
        normalisation = Normalisation(**json.loads((run / "normalisation.json").read_text()))
    else:
        normalisation = compute_normalisation(Path(config.data), config.train_split)
        (run / "normalisation.json").write_text(json.dumps(normalisation.as_dict(), indent=2))
    (run / "config.yaml").write_text(yaml.safe_dump(config.as_dict(), sort_keys=False))

    train_set = ShardDataset(config.data, config.train_split, normalisation,
                             flip=config.flip, weights=config.weights)
    validation_set = ShardDataset(config.data, config.validation_split, normalisation,
                                  weights=config.weights)
    train_loader = make_loader(train_set, config, device, True, config.seed)
    validation_loader = make_loader(validation_set, config, device, False, config.seed)

    model = UNet(config.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay)
    steps_per_epoch = math.ceil(len(train_loader) / config.accumulation_steps)
    total_steps = config.epochs * steps_per_epoch
    scheduler = make_scheduler(optimizer, config, total_steps)
    scaler = torch.amp.GradScaler(device.type,
                                  enabled=config.amp and device.type == "cuda")
    start, best = 0, math.inf
    if resume:
        state = torch.load(checkpoints / "last.pt", map_location=device)
        if state.get("total_steps") != total_steps:
            raise ValueError(
                f"The checkpoint was made for {state['total_steps']} optimizer steps, "
                f"this config gives {total_steps}: the learning-rate schedule depends "
                "on epochs, batch size and accumulation, so resume with the same ones")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if state["scaler"]:  # empty for runs without gradient scaling (CPU)
            scaler.load_state_dict(state["scaler"])
        start, best = state["epoch"] + 1, state["best"]
        # Keep only log rows of finished epochs; skip a line cut off by a crash.
        log_path = run / "log.jsonl"
        if log_path.exists():
            rows = []
            for line in log_path.read_text().splitlines():
                try:
                    if json.loads(line)["epoch"] < start:
                        rows.append(line)
                except (json.JSONDecodeError, KeyError):
                    continue
            tmp = log_path.with_suffix(".tmp")
            tmp.write_text("".join(row + "\n" for row in rows))
            os.replace(tmp, log_path)
    log(f"{parameter_count(model):,} parameters on {device}; "
        f"{len(train_set)} training samples, epochs {start}..{config.epochs - 1}")

    tracer = StepTracer(run) if trace else None
    if tracer is not None:
        tracer.attach(model)
    for epoch in range(start, config.epochs):
        if tracer is not None:
            tracer.epoch = epoch
        # Shuffle order depends only on the epoch, so a resumed run matches an
        # uninterrupted one.
        train_loader.sampler.epoch = epoch
        started = time.perf_counter()
        train_stats = run_epoch(model, train_loader, config, device, optimizer,
                                scheduler, scaler, log=log, tracer=tracer)
        validation_stats = run_epoch(model, validation_loader, config, device)
        row = {"epoch": epoch, "train": train_stats, "validation": validation_stats,
               "learning_rate": scheduler.get_last_lr()[0],
               "seconds": time.perf_counter() - started}
        if device.type == "cuda":
            row["max_memory_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
        improved = validation_stats["loss"] < best
        if improved:
            best = validation_stats["loss"]
            # best before last: last.pt records `best` as already saved.
            save_atomic({"model": model.state_dict(), "epoch": epoch, "best": best},
                        checkpoints / "best.pt")
        save_atomic({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                     "epoch": epoch, "best": best, "total_steps": total_steps},
                    checkpoints / "last.pt")
        with open(run / "log.jsonl", "a") as handle:
            handle.write(json.dumps(row) + "\n")
        plot_log(run)
        skipped = (f", {train_stats['skipped']} non-finite batches skipped"
                   if train_stats["skipped"] else "")
        log(f"epoch {epoch}: train {train_stats['loss']:.4g}, "
            f"validation {validation_stats['loss']:.4g}"
            f"{' (best)' if improved else ''}, {row['seconds']:.0f} s{skipped}")
    if tracer is not None:
        tracer.detach()
    train_set.close()
    validation_set.close()
    return run


def load_config(path: Path, overrides: dict | None = None) -> TrainConfig:
    data = yaml.safe_load(Path(path).read_text()) or {}
    data.update(overrides or {})
    return TrainConfig.from_dict(data)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--trace", action="store_true",
                        help="record every optimizer step to trace.jsonl and save "
                             "checkpoints/nonfinite.pt at the first non-finite loss")
    parser.add_argument("--run", help="override the run directory")
    parser.add_argument("--epochs", type=int, help="override the number of epochs")
    args = parser.parse_args(argv)
    if args.resume and args.epochs:
        parser.error("--epochs cannot be changed when resuming (the schedule depends on it)")
    overrides = {k: v for k, v in (("run", args.run), ("epochs", args.epochs)) if v}
    train(load_config(args.config, overrides), resume=args.resume, trace=args.trace,
          log=lambda message: print(message, flush=True))


if __name__ == "__main__":
    main()
