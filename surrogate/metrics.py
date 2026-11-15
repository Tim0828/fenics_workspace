"""Accuracy metrics of predicted fields (plan §8; M4 exit criteria).

All metrics use the decoded nondimensional fields (u/U, v/U, p/U^2) on the
fluid nodes (``sdf > 0``):

* relative L2 error of the velocity vector and of the pressure, over all
  fluid nodes and near the body (``sdf < near_distance``);
* drag and lift from the control-volume integral of ``aerodynamics.qoi``,
  applied to the prediction and to the FEM fields on the same grid, so both
  carry the same discretisation error of the grid operator.
"""

from __future__ import annotations

import numpy as np


def relative_l2(prediction: np.ndarray, target: np.ndarray, region: np.ndarray) -> dict:
    """Relative L2 errors of one sample (fields ``(3, ny, nx)``) in ``region``."""
    du = prediction[:2, region] - target[:2, region]
    dp = prediction[2, region] - target[2, region]
    return {
        "velocity": float(np.linalg.norm(du) / max(np.linalg.norm(target[:2, region]), 1e-30)),
        "pressure": float(np.linalg.norm(dp) / max(np.linalg.norm(target[2, region]), 1e-30)),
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
        "velocity_l2_near": errors_near["velocity"],
        "pressure_l2_near": errors_near["pressure"],
        "drag": forces["drag"], "drag_reference": drag,
        "drag_error": abs(forces["drag"] - drag) / abs(drag),
        "lift": forces["lift"], "lift_reference": reference["lift"],
        "lift_error": abs(forces["lift"] - reference["lift"]) / abs(drag),
    }


def summarise(rows: list[dict]) -> dict:
    """Mean, median and 95th percentile of every metric over samples."""
    keys = [k for k in rows[0] if k.endswith(("_l2", "_l2_near", "_error"))]
    return {k: {"mean": float(np.mean([r[k] for r in rows])),
                "median": float(np.median([r[k] for r in rows])),
                "p95": float(np.percentile([r[k] for r in rows], 95))}
            for k in keys}
