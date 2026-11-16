"""Evaluate a trained surrogate on the dataset splits (plan §8, M4 criteria).

    python -m surrogate.evaluate --run runs/m4_baseline

Writes ``evaluation.json`` (per-sample metrics) and ``EVALUATION.md`` (summary
per split and the M4 exit criteria on the test split) into the run directory.
Predictions are made in float32 without flipping.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from surrogate.data import Normalisation, ShardDataset
from surrogate.metrics import sample_metrics, summarise
from surrogate.model import UNet
from surrogate.train import TrainConfig, resolve_device, to_device

# M4 exit criteria (dev_plan.md), on the mean over the in-distribution test set.
CRITERIA = {"velocity_l2": 0.05, "pressure_l2": 0.10, "drag_error": 0.03}
SPLITS = ("test", "ood_family", "ood_reynolds")


def load_run(run: Path, device: torch.device, checkpoint: str = "best"):
    config = TrainConfig.from_dict(yaml.safe_load((run / "config.yaml").read_text()))
    normalisation = Normalisation(**json.loads((run / "normalisation.json").read_text()))
    model = UNet(config.model).to(device)
    # Load on the CPU: last.pt also holds the optimizer state, which would
    # otherwise occupy GPU memory for nothing.
    state = torch.load(run / "checkpoints" / f"{checkpoint}.pt", map_location="cpu")
    model.load_state_dict(state["model"])
    model.eval()
    return config, normalisation, model, state["epoch"]


@torch.no_grad()
def predict(model, dataset: ShardDataset, device, batch_size: int = 4):
    """Decoded predictions and targets (nondimensional), batch by batch."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    for batch in loader:
        batch = to_device(batch, device)
        output = model(batch["inputs"], batch["reynolds"], batch["mask"]).float()
        prediction = dataset.normalisation.decode(output).cpu().numpy()
        target = dataset.normalisation.decode(batch["target"]).cpu().numpy()
        for k, index in enumerate(batch["index"].tolist()):
            yield index, prediction[k], target[k]


def evaluate_split(model, config: TrainConfig, normalisation, split: str, device) -> list[dict]:
    from aerodynamics.grid import Grid

    dataset = ShardDataset(config.data, split, normalisation, weights=config.weights)
    grid = Grid(**{k: dataset.config["grid"][k] for k in ("nx", "ny", "length", "height")})
    sdf = np.load(dataset.directory / "sdf.npy", mmap_mode="r")
    rows = []
    for index, prediction, target in predict(model, dataset, device, config.batch_size):
        case, _ = dataset.case(index)
        metrics = sample_metrics(prediction, target, np.asarray(sdf[index], dtype=np.float64),
                                 case["reynolds"], grid)
        rows.append({"id": case["id"], "family": case.get("family"),
                     "reynolds": case["reynolds"], **metrics})
    del sdf
    dataset.close()
    return rows


def report(results: dict, epoch: int) -> str:
    lines = ["# Surrogate evaluation", "",
             f"Checkpoint of epoch {epoch}. Relative L2 errors of the velocity "
             "vector and the pressure over the fluid nodes (and within 0.05 m of "
             "the body); drag and lift errors relative to the FEM drag, both "
             "from the control-volume integral on the grid. Mean / median / "
             "95th percentile over the samples.", ""]
    for split, rows in results.items():
        summary = summarise(rows)
        lines += [f"## {split} ({len(rows)} cases)", "",
                  "| metric | mean | median | p95 |", "|---|---|---|---|"]
        for name, s in summary.items():
            lines.append(f"| {name} | {s['mean']:.2%} | {s['median']:.2%} | {s['p95']:.2%} |")
        lines.append("")
    if "test" in results:
        summary = summarise(results["test"])
        lines += ["## M4 exit criteria (test split, mean)", "",
                  "| metric | value | limit | pass |", "|---|---|---|---|"]
        for name, limit in CRITERIA.items():
            value = summary[name]["mean"]
            lines.append(f"| {name} | {value:.2%} | {limit:.0%} | "
                         f"{'yes' if value < limit else 'no'} |")
        lines.append("")
    return "\n".join(lines)


def evaluate(run: Path, splits=SPLITS, device: str = "auto",
             checkpoint: str = "best") -> dict:
    run = Path(run)
    device = resolve_device(device)
    config, normalisation, model, epoch = load_run(run, device, checkpoint)
    available = [s for s in splits
                 if (Path(config.data) / "shards" / s / "fields.npy").exists()]
    results = {s: evaluate_split(model, config, normalisation, s, device)
               for s in available}
    (run / "evaluation.json").write_text(json.dumps(
        {"epoch": epoch, "checkpoint": checkpoint, "results": results}))
    (run / "EVALUATION.md").write_text(report(results, epoch))
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=list(SPLITS))
    parser.add_argument("--checkpoint", default="best",
                        choices=("best", "last", "nonfinite", "before_nonfinite"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    evaluate(args.run, args.splits, args.device, args.checkpoint)
    print((args.run / "EVALUATION.md").read_text())


if __name__ == "__main__":
    main()
