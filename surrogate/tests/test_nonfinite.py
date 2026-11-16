"""A non-finite loss skips its batch (accumulation group) instead of ending
an unattended run, unless it keeps happening or occurs in validation."""

import math
from pathlib import Path

import pytest
import torch
from torch import nn

from surrogate.model import UNet, UNetConfig
from surrogate.train import TrainConfig, make_scheduler, run_epoch

MODEL = UNetConfig(base_channels=8, channel_multipliers=(1, 2), blocks_per_level=1,
                   condition_dim=8)


class Poison(nn.Module):
    """Wraps a model and returns NaN on the chosen forward calls."""

    def __init__(self, model, calls):
        super().__init__()
        self.model, self.calls, self.count = model, set(calls), 0

    def forward(self, *args):
        out = self.model(*args)
        poisoned = self.count in self.calls
        self.count += 1
        return out * float("nan") if poisoned else out


def batches(n, size=2):
    generator = torch.Generator().manual_seed(0)
    return [{"inputs": torch.randn(size, 4, 16, 16, generator=generator),
             "reynolds": torch.randn(size, 1, generator=generator),
             "mask": torch.ones(size, 16, 16),
             "weight": torch.ones(size, 16, 16),
             "target": torch.randn(size, 3, 16, 16, generator=generator)}
            for _ in range(n)]


def setup(calls, n=6, **overrides):
    config = TrainConfig(num_workers=0, amp=False, model=MODEL, warmup_steps=1,
                         **overrides)
    torch.manual_seed(0)
    model = Poison(UNet(MODEL), calls)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    steps = -(-n // config.accumulation_steps)
    scheduler = make_scheduler(optimizer, config, steps)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    return config, model, optimizer, scheduler, scaler


def test_one_bad_batch_is_skipped():
    config, model, optimizer, scheduler, scaler = setup(calls=[2])
    stats = run_epoch(model, batches(6), config, torch.device("cpu"), optimizer,
                      scheduler, scaler)
    assert stats["skipped"] == 1
    assert torch.isfinite(torch.tensor(stats["loss"]))
    assert scheduler.last_epoch == 6  # the schedule still counts the skipped step
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_persistent_non_finite_losses_stop_the_run():
    config, model, optimizer, scheduler, scaler = setup(calls=range(10),
                                                        max_skipped_batches=2)
    with pytest.raises(FloatingPointError):
        run_epoch(model, batches(6), config, torch.device("cpu"), optimizer,
                  scheduler, scaler)


def test_non_finite_validation_loss_raises():
    config, model, *_ = setup(calls=[1])
    with pytest.raises(FloatingPointError):
        run_epoch(model, batches(3), config, torch.device("cpu"))


def test_bad_batch_drops_its_accumulation_group():
    config, model, optimizer, scheduler, scaler = setup(calls=[1], n=2,
                                                        accumulation_steps=2)
    before = [p.detach().clone() for p in model.parameters()]
    stats = run_epoch(model, batches(2), config, torch.device("cpu"), optimizer,
                      scheduler, scaler)
    assert stats["skipped"] == 1
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))
    assert scheduler.last_epoch == 1


def test_intermittent_failures_are_capped_per_epoch():
    # Every second batch fails: never more than one in a row, but far more
    # than 5 % of the epoch, so the run stops.
    config, model, optimizer, scheduler, scaler = setup(calls=range(0, 40, 2), n=40,
                                                        max_skipped_batches=3)
    with pytest.raises(FloatingPointError):
        run_epoch(model, batches(40), config, torch.device("cpu"), optimizer,
                  scheduler, scaler, log=lambda m: None)


def test_diagnostic_finds_the_first_non_finite_module(shards):
    from torch.utils.data import Subset  # noqa: F401  (used by scan)
    from surrogate.data import ShardDataset, compute_normalisation
    from surrogate.diagnose_nonfinite import scan
    norm = compute_normalisation(shards)
    data = ShardDataset(shards, "train", norm, flip=True)
    torch.manual_seed(0)
    model = UNet(MODEL).eval()
    target = model.down[0][0].conv2
    calls = {"n": 0}

    def poison(module, inputs, output):
        calls["n"] += 1
        return output * float("inf") if calls["n"] == 3 else output

    target.register_forward_hook(poison)
    stats, bad, seen = scan(model, data, torch.device("cpu"), amp=False,
                            batch_size=1, workers=0, limit=4)
    assert seen == 4
    # Strided: originals (first half) and mirrored copies (second half).
    assert {i for item in bad for i in item["indices"]} <= set(range(len(data)))
    assert len(bad) == 1 and bad[0]["first_module"] == "down.0.0.conv2"
    assert not math.isfinite(stats["down.0.0.conv2"]["max"])


def test_tracer_records_steps_and_saves_the_first_non_finite_state(tmp_path):
    from surrogate.train import StepTracer
    (tmp_path / "checkpoints").mkdir()
    tracer = StepTracer(tmp_path)
    tracer.epoch = 12
    config, model, optimizer, scheduler, scaler = setup(calls=[3, 4])
    run_epoch(model, batches(6), config, torch.device("cpu"), optimizer, scheduler,
              scaler, log=lambda m: None, tracer=tracer)
    import json
    rows = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text().splitlines()]
    assert [r["batch"] for r in rows] == [0, 1, 2, 5]  # batches 3 and 4 skipped
    assert all(r["epoch"] == 12 and r["nonfinite_weights"] == 0 for r in rows)
    assert all(math.isfinite(r["grad_norm"]) and r["max_abs_weight"] > 0 for r in rows)
    assert all(r["max_abs_change"] > 0 and r["learning_rate"] > 0 for r in rows[1:])
    snapshot = torch.load(tmp_path / "checkpoints" / "nonfinite.pt")
    assert snapshot["batch"] == 3 and snapshot["epoch"] == 12  # first of the run
    before = torch.load(tmp_path / "checkpoints" / "before_nonfinite.pt")
    assert before["last_step"]["batch"] == 2  # state before the step of batch 2
    changed = [k for k in before["model"]
               if not torch.equal(before["model"][k], snapshot["model"][k])]
    assert changed  # that step changed the weights


def test_tracer_reports_non_finite_weights_wherever_they_are(tmp_path):
    from surrogate.train import StepTracer
    tracer = StepTracer(tmp_path)
    torch.manual_seed(0)
    model = UNet(MODEL)
    optimizer = torch.optim.AdamW(model.parameters())
    last = list(model.parameters())[-1]
    with torch.no_grad():
        last[0] = float("nan")  # in the last tensor: Python max would hide it
    tracer.step(0, [0], 1.0, torch.tensor(1.0), 1.0, 1.0, model, optimizer, 1e-3)
    row = tracer.last_row
    assert row["nonfinite_weights"] == 1 and math.isnan(row["max_abs_weight"])
    assert row["first_nonfinite_parameter"] == list(dict(model.named_parameters()))[-1]


def test_traced_training_run(shards, tmp_path):
    import json
    from surrogate.tests.test_train import tiny_config
    from surrogate.train import train
    run = train(tiny_config(shards, tmp_path / "run", epochs=2), log=lambda m: None,
                trace=True)
    rows = [json.loads(line) for line in (run / "trace.jsonl").read_text().splitlines()]
    assert len(rows) == 2 * 4  # 8 samples (with flips), batch 2, 2 epochs
    assert [r["epoch"] for r in rows] == [0] * 4 + [1] * 4
    assert not (run / "checkpoints" / "nonfinite.pt").exists()


def test_tracer_records_the_residual_stream_peak(shards, tmp_path):
    import json
    from surrogate.tests.test_train import tiny_config
    from surrogate.train import train
    run = train(tiny_config(shards, tmp_path / "run", epochs=1), log=lambda m: None,
                trace=True)
    rows = [json.loads(line) for line in (run / "trace.jsonl").read_text().splitlines()]
    assert all(0 < r["max_stream"] < 1e3 for r in rows)


def test_stream_peaks_ignore_validation_and_skipped_groups():
    from surrogate.train import StepTracer
    tracer = StepTracer(Path("unused"))
    torch.manual_seed(0)
    model = UNet(MODEL)
    tracer.attach(model)
    inputs, reynolds, mask = torch.randn(1, 4, 16, 16), torch.zeros(1, 1), torch.ones(1, 16, 16)
    model.eval()
    with torch.no_grad():
        model(inputs, reynolds, mask)
    assert tracer.stream == []  # validation forward not recorded
    model.train()
    model(inputs, reynolds, mask)
    assert tracer.stream
    tracer.discard()
    assert tracer.stream == []
    tracer.detach()
    model(inputs, reynolds, mask)
    assert tracer.stream == []  # hooks removed


def test_saved_configs_without_the_key_mean_the_old_architecture():
    from surrogate.train import TrainConfig
    old = TrainConfig.from_dict({"model": {"base_channels": 8}})
    new = TrainConfig.from_dict({"model": {"base_channels": 8,
                                           "normalise_transitions": True}})
    assert old.model.normalise_transitions is False
    assert new.model.normalise_transitions is True
    assert TrainConfig().model.normalise_transitions is True
