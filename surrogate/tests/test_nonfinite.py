"""A non-finite loss skips its batch (accumulation group) instead of ending
an unattended run, unless it keeps happening or occurs in validation."""

import math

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
