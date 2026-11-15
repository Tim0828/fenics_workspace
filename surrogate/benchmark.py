"""Measure training-step time and peak GPU memory before a long run (plan §7).

    python -m surrogate.benchmark --batch-sizes 2 4 6 --checkpoint-levels 0 2

Runs a few forward/backward/optimizer steps on random inputs of the
production size (1024 x 192) with the model of a training config and prints
one line per (batch size, checkpoint levels): seconds per step, samples per
second and the peak allocated GPU memory. Out-of-memory configurations are
reported, not raised.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import time

import torch

from surrogate.losses import data_loss
from surrogate.model import UNet, UNetConfig
from surrogate.train import resolve_device


def benchmark(model_config: UNetConfig, batch_size: int, device: torch.device,
              shape=(192, 1024), steps: int = 5, amp: bool = True) -> dict:
    """Time ``steps`` training steps (after one warm-up step)."""
    use_amp = amp and device.type == "cuda"
    model = UNet(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    inputs = torch.randn(batch_size, model_config.in_channels, *shape, device=device)
    reynolds = torch.randn(batch_size, 1, device=device)
    mask = torch.ones(batch_size, *shape, device=device)
    target = torch.randn(batch_size, model_config.out_channels, *shape, device=device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    def step():
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            prediction = model(inputs, reynolds, mask)
        loss, _ = data_loss(prediction, target, mask)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    result = {"batch_size": batch_size,
              "checkpoint_levels": model_config.checkpoint_levels}
    try:
        step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        for _ in range(steps):
            step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds = (time.perf_counter() - started) / steps
        result.update(seconds_per_step=seconds, samples_per_second=batch_size / seconds)
        if device.type == "cuda":
            result["peak_memory_gb"] = torch.cuda.max_memory_allocated(device) / 2 ** 30
            # Reserved memory includes the allocator's cache and fragmentation:
            # this is what has to fit next to other GPU users.
            result["peak_reserved_gb"] = torch.cuda.max_memory_reserved(device) / 2 ** 30
    except torch.OutOfMemoryError:
        result["out_of_memory"] = True
    finally:
        del model, optimizer, inputs, target, reynolds, mask
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="training config whose model is used")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[2, 4, 6])
    parser.add_argument("--checkpoint-levels", type=int, nargs="+", default=[0, 2])
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--nx", type=int, default=1024)
    parser.add_argument("--ny", type=int, default=192)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    model_config = UNetConfig()
    if args.config:
        from surrogate.train import load_config
        model_config = load_config(args.config).model
    device = resolve_device(args.device)
    print(f"device {device}"
          + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""))
    for levels in args.checkpoint_levels:
        for batch_size in args.batch_sizes:
            config = dataclasses.replace(model_config, checkpoint_levels=levels)
            r = benchmark(config, batch_size, device, (args.ny, args.nx), args.steps)
            if r.get("out_of_memory"):
                print(f"batch {batch_size}, checkpoint levels {levels}: out of memory")
                continue
            memory = (f", peak {r['peak_memory_gb']:.2f} GB allocated / "
                      f"{r['peak_reserved_gb']:.2f} GB reserved"
                      if "peak_memory_gb" in r else "")
            print(f"batch {batch_size}, checkpoint levels {levels}: "
                  f"{r['seconds_per_step']:.3f} s/step, "
                  f"{r['samples_per_second']:.1f} samples/s{memory}", flush=True)


if __name__ == "__main__":
    main()
