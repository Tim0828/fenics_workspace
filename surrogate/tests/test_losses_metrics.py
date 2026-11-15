import numpy as np
import pytest
import torch

from surrogate.losses import charbonnier, data_loss
from surrogate.metrics import relative_l2, sample_metrics, summarise

from .conftest import HEIGHT, LENGTH, NX, NY, synthetic_case


def test_charbonnier_limits():
    eps = 1e-3
    small, large = (torch.tensor(1e-6, dtype=torch.float64),
                    torch.tensor(10.0, dtype=torch.float64))
    assert charbonnier(small, eps).item() == pytest.approx(0.5 * 1e-12 / eps, rel=1e-3)
    assert charbonnier(large, eps).item() == pytest.approx(10.0 - eps, rel=1e-6)
    assert charbonnier(torch.tensor(0.0), eps).item() == 0.0


def test_data_loss_uses_weights_only():
    target = torch.zeros(2, 3, 4, 5)
    prediction = target.clone()
    weight = torch.ones(2, 4, 5)
    weight[:, 0, 0] = 0.0
    prediction[:, :, 0, 0] = 100.0  # error only where the weight is zero
    total, parts = data_loss(prediction, target, weight)
    assert total.item() == 0.0 and all(v.item() == 0.0 for v in parts.values())
    prediction[:, 2, 1, 1] = 1.0  # one pressure error at a weighted node
    total, parts = data_loss(prediction, target, weight)
    expected = charbonnier(torch.tensor(1.0), 1e-3).item() * 2 / weight.sum().item()
    assert parts["p"].item() == pytest.approx(expected)
    assert parts["u"].item() == 0.0
    total_w, _ = data_loss(prediction, target, weight, channel_weights=(1, 1, 3))
    assert total_w.item() == pytest.approx(3 * total.item())


def test_data_loss_is_float32_under_half_inputs():
    target = torch.zeros(1, 3, 4, 5, dtype=torch.float16)
    total, _ = data_loss(target + 1e-4, target, torch.ones(1, 4, 5, dtype=torch.float16))
    assert total.dtype == torch.float32


def test_relative_l2():
    target = np.ones((3, 2, 2))
    prediction = target.copy()
    prediction[2] *= 1.1
    region = np.ones((2, 2), dtype=bool)
    errors = relative_l2(prediction, target, region)
    assert errors["velocity"] == 0.0 and errors["pressure"] == pytest.approx(0.1)


def test_sample_metrics_and_summary():
    from aerodynamics.grid import Grid
    grid = Grid(nx=NX, ny=NY, length=LENGTH, height=HEIGHT)
    sdf, fields = synthetic_case(0.2, 10.0)
    exact = sample_metrics(fields, fields, sdf, 10.0, grid)
    assert exact["velocity_l2"] == 0.0 and exact["drag_error"] == 0.0
    perturbed = fields.copy()
    perturbed[2] *= 1.05
    rows = [exact, sample_metrics(perturbed, fields, sdf, 10.0, grid)]
    assert rows[1]["pressure_l2"] == pytest.approx(0.05, rel=1e-6)
    assert rows[1]["drag_error"] > 0
    summary = summarise(rows)
    assert summary["pressure_l2"]["mean"] == pytest.approx(0.025, rel=1e-6)
    assert set(summary) >= {"velocity_l2", "pressure_l2_near", "drag_error", "lift_error"}


def test_charbonnier_is_accurate_in_float32_for_small_residuals():
    residual = torch.tensor(1e-6, dtype=torch.float32)
    assert charbonnier(residual, 1e-3).item() == pytest.approx(5e-10, rel=1e-3)


def test_data_loss_weights_every_sample_equally():
    # Sample 0 has one weighted node with error 1, sample 1 has 100 exact
    # nodes: per-sample averaging gives each sample half of the loss.
    target = torch.zeros(2, 3, 10, 10)
    prediction = target.clone()
    weight = torch.zeros(2, 10, 10)
    weight[0, 0, 0] = 1.0
    weight[1] = 1.0
    prediction[0, 0, 0, 0] = 1.0
    _, parts = data_loss(prediction, target, weight)
    assert parts["u"].item() == pytest.approx(charbonnier(torch.tensor(1.0), 1e-3).item() / 2)


def test_centred_pressure_error_ignores_a_constant_offset():
    target = np.random.default_rng(0).normal(size=(3, 4, 4)) + 5.0
    prediction = target.copy()
    prediction[2] += 0.7  # pure gauge shift
    region = np.ones((4, 4), dtype=bool)
    errors = relative_l2(prediction, target, region)
    assert errors["pressure"] > 0.05 and errors["pressure_centred"] < 1e-12
