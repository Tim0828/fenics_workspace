import numpy as np
import pytest

from aerodynamics import qoi
from aerodynamics.grid import Grid, extract_fields, obstacle_distance
from aerodynamics.solver import ChannelFlow, PointEvaluator

GRID = Grid(nx=512, ny=96)


def test_control_volume_force_vanishes_for_poiseuille():
    # Without an obstacle the momentum balance over any box closes: the
    # pressure drop balances the wall shear exactly.
    grid, reynolds, h = Grid(nx=128, ny=32), 20.0, 0.41
    xx, yy = np.meshgrid(grid.x, grid.y)
    u = 6 * yy * (h - yy) / h ** 2
    p = 12 * (0.1 / reynolds) * (grid.length - xx) / h ** 2  # p / U^2
    fields = np.stack((u, np.zeros_like(u), p))
    forces = qoi.control_volume_forces(fields, grid, reynolds, box=(10, 60, 5, 20))
    assert abs(forces["drag"]) < 1e-10 and abs(forces["lift"]) < 1e-10


def test_control_volume_drag_matches_fem(dfg_mesh):
    geometry, mesh, _, facet_tags = dfg_mesh
    flow = ChannelFlow(mesh, facet_tags, geometry, 1e-3, 0.2)
    flow.solve_steady(0.2)
    sdf = obstacle_distance(geometry, GRID)
    extracted = extract_fields(flow, GRID, sdf)
    fields = np.concatenate((extracted["velocity"], extracted["pressure"][None]))
    forces = qoi.control_volume_forces(fields, GRID, 20.0, sdf=sdf)
    reference = flow.forces()
    assert forces["drag"] == pytest.approx(reference.drag_volume, rel=0.02)
    assert abs(forces["lift"] - reference.lift_volume) < 0.01 * reference.drag_volume


def test_surface_quantities_match_fem(dfg_mesh):
    geometry, mesh, _, facet_tags = dfg_mesh
    flow = ChannelFlow(mesh, facet_tags, geometry, 1e-3, 0.2)
    flow.solve_steady(0.2)
    sdf = obstacle_distance(geometry, GRID)
    extracted = extract_fields(flow, GRID, sdf)
    fields = np.concatenate((extracted["velocity"], extracted["pressure"][None]))
    theta = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    curve = np.column_stack((0.2 + 0.05 * np.cos(theta), 0.2 + 0.05 * np.sin(theta)))
    p_inf = PointEvaluator(mesh, [[0.0, 0.205]])(flow.pressure)[0, 0] / 0.2 ** 2
    surface = qoi.surface_quantities(fields, sdf, GRID, curve, 20.0, p_inf)
    exact = qoi._fem_surface(flow, curve, surface["tangent"], surface["normal"],
                             p_inf, 20.0)
    assert np.isfinite(surface["cp"]).all()
    assert np.allclose(surface["normal"], (curve - [0.2, 0.2]) / 0.05, atol=1e-3)
    for name in ("cp", "cf"):
        error = np.abs(surface[name] - exact[name]) / np.abs(exact[name]).max()
        assert np.sqrt(np.mean(error ** 2)) < 0.1, name


def test_obstacle_box_requires_an_obstacle():
    with pytest.raises(ValueError):
        qoi.obstacle_box(np.ones(GRID.shape), GRID)
