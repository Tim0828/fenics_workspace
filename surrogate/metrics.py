"""Accuracy metrics of predicted fields (plan §8; M4 exit criteria).

All metrics use the decoded nondimensional fields (u/U, v/U, p/U^2) on the
fluid nodes (``sdf > 0``):

* relative L2 error of the velocity vector and of the pressure, over all
  fluid nodes and near the body (``sdf < near_distance``). The pressure
  error depends on the gauge (p ~ 0 at the outlet), so a gauge-free variant
  with the mean over the region removed from both fields is reported too
  (``pressure_l2_centred``);
* drag and lift from the control-volume integral of ``aerodynamics.qoi``,
  applied to the prediction and to the FEM fields on the same grid, so both
  carry the same discretisation error of the grid operator. Drag and lift
  errors are relative to the reference drag (lift can be close to zero).
"""

from __future__ import annotations

import numpy as np

TINY = 1e-30


def relative_l2(prediction: np.ndarray, target: np.ndarray, region: np.ndarray) -> dict:
    """Relative L2 errors of one sample (fields ``(3, ny, nx)``) in ``region``."""
    du = prediction[:2, region] - target[:2, region]
    p, q = prediction[2, region], target[2, region]
    centred = (p - p.mean()) - (q - q.mean())
    return {
        "velocity": float(np.linalg.norm(du) / max(np.linalg.norm(target[:2, region]), TINY)),
        "pressure": float(np.linalg.norm(p - q) / max(np.linalg.norm(q), TINY)),
        "pressure_centred": float(np.linalg.norm(centred)
                                  / max(np.linalg.norm(q - q.mean()), TINY)),
    }


def sample_metrics(prediction: np.ndarray, target: np.ndarray, sdf: np.ndarray,
                   reynolds: float, grid, near_distance: float = 0.05) -> dict:
    """All metrics of one sample; ``grid`` is an ``aerodynamics.grid.Grid``."""
    from aerodynamics.qoi import control_volume_forces

    fluid = sdf > 0
    near = fluid & (sdf < near_distance)
    errors = relative_l2(prediction, target, fluid)
    errors_near = relative_l2(prediction, target, near)
    forces = control_volume_forces(prediction, grid, reynolds, sdf=sdf)
    reference = control_volume_forces(target, grid, reynolds, sdf=sdf)
    drag = reference["drag"]
    return {
        "velocity_l2": errors["velocity"],
        "pressure_l2": errors["pressure"],
        "pressure_l2_centred": errors["pressure_centred"],
        "velocity_l2_near": errors_near["velocity"],
        "pressure_l2_near": errors_near["pressure"],
        "drag": forces["drag"], "drag_reference": drag,
        "drag_error": abs(forces["drag"] - drag) / max(abs(drag), TINY),
        "lift": forces["lift"], "lift_reference": reference["lift"],
        "lift_error": abs(forces["lift"] - reference["lift"]) / max(abs(drag), TINY),
    }


def summarise(rows: list[dict]) -> dict:
    """Mean, median and 95th percentile of every metric over samples."""
    keys = [k for k in rows[0] if k.endswith(("_l2", "_l2_near", "_l2_centred", "_error"))]
    return {k: {"mean": float(np.mean([r[k] for r in rows])),
                "median": float(np.median([r[k] for r in rows])),
                "p95": float(np.percentile([r[k] for r in rows], 95))}
            for k in keys}
