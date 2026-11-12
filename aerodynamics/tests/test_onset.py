import json

import numpy as np
import pytest

from aerodynamics import onset


def signal(sigma, frequency=0.27, amplitude=1e-4, t_end=150.0, dt=0.05):
    t = np.arange(dt, t_end, dt)
    return t, amplitude * np.exp(sigma * t) * np.sin(2 * np.pi * frequency * t + 0.3)


@pytest.mark.parametrize("sigma", [-0.08, 0.05])
def test_fit_growth_recovers_rate_and_frequency(sigma):
    t, s = signal(sigma)
    fit = onset.fit_growth(t, s, skip=5.0)
    assert fit["sigma"] == pytest.approx(sigma, abs=1e-3)
    assert fit["frequency"] == pytest.approx(0.27, abs=1e-3)


def test_fit_growth_ignores_saturated_peaks():
    t, s = signal(0.1)
    saturated = np.clip(s, -0.3, 0.3)  # nonlinear saturation above 0.3
    fit = onset.fit_growth(t, saturated, skip=5.0)
    assert fit["sigma"] == pytest.approx(0.1, abs=1e-3)
    assert fit["fit_window"][1] < t[np.argmax(np.abs(s) > onset.LINEAR_AMPLITUDE)] + 2


def test_fit_growth_needs_enough_peaks():
    t, s = signal(0.05, t_end=8.0)
    with pytest.raises(RuntimeError):
        onset.fit_growth(t, s, skip=5.0)


def records(re, sigma):
    return [{"reynolds": r, "sigma_hat": s} for r, s in zip(re, sigma)]


def test_critical_reynolds_linear():
    re = np.array([40.0, 45.0, 50.0, 55.0])
    result = onset.critical_reynolds(records(re, 0.01 * (re - 48.0)))
    assert result["critical_reynolds"] == pytest.approx(48.0)
    assert result["bracket"] == [45.0, 50.0]
    assert result["critical_reynolds_quadratic"] == pytest.approx(48.0)


def test_critical_reynolds_uses_the_bracket_not_the_closest_points():
    # Concave sigma(Re): a straight line through all points is biased, the
    # interpolation across the sign change is not.
    re = np.array([30.0, 40.0, 45.0, 50.0, 55.0, 70.0])
    sigma = 0.02 * (re - 48.0) - 4e-4 * (re - 48.0) ** 2
    result = onset.critical_reynolds(records(re[::-1], sigma[::-1]))  # unsorted
    assert result["bracket"] == [45.0, 50.0]
    slope, intercept = np.polyfit(re, sigma, 1)
    global_line = -intercept / slope
    error = abs(result["critical_reynolds"] - 48.0)
    assert error < abs(global_line - 48.0) and error < 0.15
    assert result["critical_reynolds_quadratic"] == pytest.approx(48.0, abs=1e-6)


def test_critical_reynolds_requires_a_sign_change():
    with pytest.raises(RuntimeError):
        onset.critical_reynolds(records([40.0, 45.0], [-0.1, -0.05]))


def test_report_groups_by_time_step_and_extrapolates(tmp_path):
    # Onset at 48 for dt = 0.05 and 48.75 for dt = 0.025: a second-order
    # error extrapolates to 49.
    for dt, root in ((0.05, 48.0), (0.025, 48.75)):
        for re in (45.0, 50.0):
            record = {"reynolds": re, "refinement": 1.0, "dt_hat": dt,
                      "sigma_hat": 0.01 * (re - root), "strouhal": 0.27,
                      "fit": {"peaks_used": 20, "fit_window": [6.0, 100.0]}}
            name = f"re{re:g}_ref1" + ("" if dt == 0.05 else f"_dt{dt:g}")
            (tmp_path / f"{name}.json").write_text(json.dumps(record))
    text = onset.report(tmp_path)
    assert "Re_c = 48.00" in text and "Re_c = 48.75" in text
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert set(summary) == {"refinement_1_dt_0.05", "refinement_1_dt_0.025",
                            "refinement_1_dt_0"}
    assert summary["refinement_1_dt_0"]["critical_reynolds"] == pytest.approx(49.0)
