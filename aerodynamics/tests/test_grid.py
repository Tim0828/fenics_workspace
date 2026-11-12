import numpy as np
import pytest

from aerodynamics.geometry import ChannelGeometry
from aerodynamics.grid import Grid, extract_fields, obstacle_distance
from aerodynamics.shapes import signed_distance, superellipse
from aerodynamics.solver import ChannelFlow

SMALL = Grid(nx=128, ny=24)


def test_grid_layout():
    grid = SMALL
    points = grid.points()
    assert points.shape == (128 * 24, 2)
    assert np.allclose(points.reshape(24, 128, 2)[3, 7], [grid.x[7], grid.y[3]])
    assert grid.x[0] == 0.0 and grid.x[-1] == pytest.approx(2.2)
    assert grid.y[-1] == pytest.approx(0.41)
    dx, dy = grid.spacing
    assert dx == pytest.approx(2.2 / 127) and dy == pytest.approx(0.41 / 23)


def test_obstacle_distance_circle_and_shape():
    circle = ChannelGeometry()
    d = obstacle_distance(circle, SMALL)
    xx, yy = np.meshgrid(SMALL.x, SMALL.y)
    assert np.allclose(d, np.hypot(xx - 0.2, yy - 0.2) - 0.05)
    shape = superellipse((0.3, 0.2), 0.06, 0.04, 3.0)
    d = obstacle_distance(ChannelGeometry(shape=shape), SMALL)
    assert np.allclose(d.ravel(), signed_distance(shape, SMALL.points()))
    assert (d < 0).any()
    assert np.isinf(obstacle_distance(ChannelGeometry(obstacle_radius=0), SMALL)).all()


def test_extracted_poiseuille_is_exact(empty_channel):
    geometry, mesh, _, facet_tags = empty_channel
    nu, speed = 1e-3, 0.3
    flow = ChannelFlow(mesh, facet_tags, geometry, nu, speed)
    flow.solve_steady(speed)
    fields = extract_fields(flow, SMALL, obstacle_distance(geometry, SMALL))
    xx, yy = np.meshgrid(SMALL.x, SMALL.y)
    h = geometry.height
    assert np.allclose(fields["velocity"][0], 6 * yy * (h - yy) / h ** 2, atol=1e-9)
    assert np.allclose(fields["velocity"][1], 0.0, atol=1e-9)
    pressure = 12 * nu * (geometry.length - xx) / (speed * h ** 2)  # p / U^2
    assert np.allclose(fields["pressure"], pressure, atol=1e-9)


def test_extracted_dfg_fields(dfg_mesh):
    geometry, mesh, _, facet_tags = dfg_mesh
    flow = ChannelFlow(mesh, facet_tags, geometry, 1e-3, 0.2)
    flow.solve_steady(0.2)
    distance = obstacle_distance(geometry, SMALL)
    fields = extract_fields(flow, SMALL, distance)
    u, p = fields["velocity"], fields["pressure"]
    solid = distance < 0
    assert solid.any()
    assert np.all(u[:, solid] == 0) and np.all(p[solid] == 0)
    assert np.isfinite(u).all() and np.isfinite(p).all()
    # No slip on the walls, parabolic inflow with mean 1 (in units of U).
    assert np.abs(u[:, 0, :]).max() < 1e-12 and np.abs(u[:, -1, :]).max() < 1e-12
    h = geometry.height
    assert np.allclose(u[0, :, 0], 6 * SMALL.y * (h - SMALL.y) / h ** 2, atol=1e-6)
