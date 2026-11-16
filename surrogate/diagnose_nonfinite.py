"""Find where fp16 autocast overflows in the U-Net (diagnostic for a NaN loss).

    python -m surrogate.diagnose_nonfinite --run runs/m4_baseline --checkpoint last

Runs the model in eval mode, without gradients, over the training samples
(both flips) twice: under fp16 autocast (as in training) and in float32.
Reports (a) samples with a non-finite output or loss, (b) per module the
largest |output| and the first module that produced inf/NaN, (c) the same in
float32, (d) the largest |weight| per parameter tensor. Needs well under 5 GB
of GPU memory with the default batch size 1.

Reading the output: if the fp16 pass has non-finite samples and the float32
pass has none, the cause is an fp16 overflow at the reported first module.
If float32 is non-finite too, the cause is in the weights or the data. The
checkpoint precedes the epoch that failed, so a clean scan does not rule out
an overflow: the largest |output| per module against the fp16 limit (65504)
shows how close each layer is. A non-finite value is attributed to the
innermost module that returns it; plain operations such as ``x + skip`` are
not modules, so they show up as the enclosing block.

``--limit`` takes every k-th sample, so original and mirrored cases are both
scanned. Meant for the GPU: CPU fp16 autocast covers different operations.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from surrogate.data import ShardDataset
from surrogate.evaluate import load_run
from surrogate.losses import data_loss
from surrogate.train import resolve_device, to_device

FP16_MAX = 65504.0


def watch(model: torch.nn.Module):
    """Forward hooks on every module; returns ``(records, handles)``.

    ``records`` is filled in execution order with ``(name, dtype, max|output|)``
    during each forward; the maxima stay on the device until ``collect``.
    """
    records: list = []
    handles = []

    def make(name):
        def hook(module, inputs, output):
            if torch.is_tensor(output) and output.is_floating_point():
                records.append((name, output.dtype, output.detach().abs().amax()))
        return hook

    for name, module in model.named_modules():
        if name:
            handles.append(module.register_forward_hook(make(name)))
    return records, handles


def collect(records: list) -> list[tuple[str, torch.dtype, float]]:
    values = torch.stack([r[2].float() for r in records]).tolist() if records else []
    out = [(r[0], r[1], v) for r, v in zip(records, values)]
    records.clear()
    return out


@torch.no_grad()
def scan(model, dataset, device, amp: bool, batch_size: int, workers: int,
         limit: int | None, loss_epsilon: float = 1e-3,
         channel_weights=(1.0, 1.0, 1.0)):
    """Per-module maxima, bad samples and the first non-finite module.

    With ``limit``, every k-th sample is used, which covers both the original
    (first half) and the mirrored (second half) samples.
    """
    records, handles = watch(model)
    subset = dataset
    if limit and limit < len(dataset):
        stride = -(-len(dataset) // limit)
        subset = Subset(dataset, range(0, len(dataset), stride))
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False,
                        num_workers=workers)
    stats: dict[str, dict] = {}
    bad: list[dict] = []
    seen = 0
    try:
        for batch in loader:
            batch = to_device(batch, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=amp):
                prediction = model(batch["inputs"], batch["reynolds"], batch["mask"])
            loss, _ = data_loss(prediction, batch["target"], batch["weight"],
                                loss_epsilon, channel_weights)
            rows = collect(records)
            indices = batch["index"].tolist()
            first = next((r for r in rows if not math.isfinite(r[2])), None)
            for name, dtype, value in rows:
                entry = stats.setdefault(name, {"dtype": dtype, "max": 0.0, "index": None})
                # Keep the first non-finite sample once one has been seen.
                if math.isfinite(entry["max"]) and (not math.isfinite(value)
                                                    or value > entry["max"]):
                    entry.update(max=value, index=indices)
            if first is not None or not bool(torch.isfinite(loss)):
                cases = [dataset.case(i) for i in indices]
                bad.append({"indices": indices,
                            "ids": [(c["id"], flipped) for c, flipped in cases],
                            "loss": float(loss),
                            "first_module": first[0] if first else None})
            seen += len(indices)
    finally:
        for handle in handles:
            handle.remove()
    return stats, bad, seen


def report(title: str, stats: dict, bad: list, seen: int, top: int) -> dict:
    print(f"\n=== {title}: {seen} samples ===")
    print(f"non-finite batches: {len(bad)}")
    for item in bad[:20]:
        print(f"  indices {item['indices']} ids {item['ids']} loss {item['loss']} "
              f"first non-finite module: {item['first_module']}")
    ranked = sorted(stats.items(), reverse=True,
                    key=lambda kv: math.inf if math.isnan(kv[1]["max"]) else kv[1]["max"])
    print(f"largest |output| per module (top {top}; fp16 limit {FP16_MAX:.0f}):")
    for name, entry in ranked[:top]:
        print(f"  {entry['max']:12.4g}  {str(entry['dtype']).replace('torch.', ''):8s} "
              f"{name}  (sample {entry['index']})")
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", default="last",
                        choices=("best", "last", "nonfinite", "before_nonfinite"))
    parser.add_argument("--split", default="train")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--limit", type=int, help="stop after this many samples")
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    device = resolve_device(args.device)
    config, normalisation, model, epoch = load_run(args.run, device, args.checkpoint)
    print(f"{args.checkpoint}.pt of epoch {epoch} on {device}")
    if device.type != "cuda":
        print("note: CPU fp16 autocast differs from CUDA; run this on the GPU")
    dataset = ShardDataset(config.data, args.split, normalisation, flip=True,
                           weights=config.weights)

    print(f"\n=== largest |weight| per parameter tensor (top {args.top}) ===")
    weights = sorted(((p.detach().abs().max().item(), n)
                      for n, p in model.named_parameters()), reverse=True)
    for value, name in weights[:args.top]:
        print(f"  {value:12.4g}  {name}")
    print("non-finite parameters: "
          f"{[n for n, p in model.named_parameters() if not torch.isfinite(p).all()]}")

    results = {}
    for amp in (True, False):
        title = "fp16 autocast" if amp else "float32"
        stats, bad, seen = scan(model, dataset, device, amp, args.batch_size,
                                args.workers, args.limit, config.loss_epsilon,
                                config.channel_weights)
        results[amp] = report(title, stats, bad, seen, args.top)
    print("\n=== fp16 vs float32 maxima (modules above 1e3 in fp16) ===")
    for name, entry in results[True].items():
        if entry["max"] != entry["max"] or entry["max"] > 1e3:
            reference = results[False][name]["max"]
            print(f"  {name:28s} fp16 {entry['max']:12.4g}  float32 {reference:12.4g}")
    dataset.close()


if __name__ == "__main__":
    main()
