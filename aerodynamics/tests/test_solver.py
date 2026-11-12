import numpy as np
import pytest

from aerodynamics.geometry import INLET, OBSTACLE, OUTLET, WALLS
from aerodynamics.solver import (ChannelFlow, PointEvaluator, SolverError,
                                 sine_ramp)


def poiseuille(geometry, speed, viscosity, x):
    """Exact solution for the do-nothing outlet (p = 0 at x = L)."""
    h = geometry.height
    u = 6 * speed * x[:, 1] * (h - x[:, 1]) / h ** 2
    p = 12 * viscosity * speed * (geometry.length - x[:, 0]) / h ** 2
    return u, p


def check_poiseuille(flow, geometry, speed, viscosity, tol):
    points = flow.V.tabulate_dof_coordinates()[:, :2]
    u_exact, p_exact = poiseuille(geometry, speed, viscosity, points)
    u = flow.velocity.x.array.reshape(-1, 2)
    assert np.abs(u[:, 0] - u_exact).max() < tol * speed
    assert np.abs(u[:, 1]).max() < tol * speed
    q_points = flow.Q.tabulate_dof_coordinates()[:, :2]
    _, p_exact = poiseuille(geometry, speed, viscosity, q_points)
    assert np.abs(flow.pressure.x.array - p_exact).max() < tol * p_exact.max()


def test_steady_poiseuille_is_exact(empty_channel):
    geometry, mesh, _, facet_tags = empty_channel
    nu, speed = 1e-3, 0.3
    flow = ChannelFlow(mesh, facet_tags, geometry, nu, speed)
    flow.solve_steady(speed)
    check_poiseuille(flow, geometry, speed, nu, tol=1e-9)
    # Analytic pressure drop over the channel.
    ends = PointEvaluator(mesh, [[0.0, 0.1], [geometry.length, 0.1]])
    p = ends(flow.pressure)[:, 0]
    assert p[0] - p[1] == pytest.approx(
        12 * nu * speed * geometry.length / geometry.height ** 2, rel=1e-9)


def test_transient_reaches_poiseuille(empty_channel):
    # Large viscosity: decay rate pi^2 nu / H^2 ~ 6/s, so t = 3 is converged.
    geometry, mesh, _, facet_tags = empty_channel
    nu, speed = 0.1, 0.3
    flow = ChannelFlow(mesh, facet_tags, geometry, nu, speed)
    flow.start_transient()
    for _ in range(60):
        flow.step(0.05, sine_ramp(0.2))
    check_poiseuille(flow, geometry, speed, nu, tol=1e-6)


def test_mass_conservation_and_inflow(dfg_mesh):
    geometry, mesh, _, facet_tags = dfg_mesh
    flow = ChannelFlow(mesh, facet_tags, geometry, 1e-3, 0.2)
    flow.solve_steady(0.2)
    inflow = flow.flux(INLET)
    assert -inflow == pytest.approx(0.2 * geometry.height, rel=1e-12)
    assert flow.flux(OUTLET) == pytest.approx(-inflow, rel=1e-10)
    assert abs(flow.flux(WALLS)) < 1e-14
    assert abs(flow.flux(OBSTACLE)) < 1e-14


def test_surface_and_volume_forces_agree(dfg_mesh):
    geometry, mesh, _, facet_tags = dfg_mesh
    flow = ChannelFlow(mesh, facet_tags, geometry, 1e-3, 0.2)
    flow.solve_steady(0.2)
    f = flow.forces()
    assert f.drag == pytest.approx(f.drag_volume, rel=5e-3)
    assert f.drag == pytest.approx(f.drag_pressure + f.drag_viscous)
    # DFG 2D-1, coarse mesh.
    assert f.drag_volume == pytest.approx(5.5795, rel=5e-3)


def test_transient_volume_force_uses_current_step(dfg_mesh):
    geometry, mesh, _, facet_tags = dfg_mesh
    flow = ChannelFlow(mesh, facet_tags, geometry, 1e-3, 1.0)
    flow.start_transient()
    for _ in range(20):
        flow.step(0.01, sine_ramp(1.0))
        f = flow.forces()
        assert f.drag_volume == pytest.approx(f.drag, rel=0.05, abs=0.02)


def test_steady_failure_raises(dfg_mesh):
    geometry, mesh, _, facet_tags = dfg_mesh
    flow = ChannelFlow(mesh, facet_tags, geometry, 1e-3, 0.2)
    flow._build_steady()
    flow._steady_problem.solver.setTolerances(max_it=1)
    with pytest.raises(SolverError):
        flow.solve_steady(0.2, max_attempts=1)


def test_point_evaluator(dfg_mesh):
    geometry, mesh, _, facet_tags = dfg_mesh
    flow = ChannelFlow(mesh, facet_tags, geometry, 1e-3, 0.2)
    # Linear functions lie in the (isoparametric) P2 space exactly, but not in
    # P1 on curved cells, so test with the velocity space.
    flow.velocity.interpolate(lambda x: np.vstack((2 * x[0] - x[1], x[1])))
    r = geometry.obstacle_radius
    theta = np.linspace(0, 2 * np.pi, 50)
    circle = np.column_stack((geometry.obstacle_x + r * np.cos(theta),
                              geometry.obstacle_y + r * np.sin(theta)))
    points = np.vstack((circle, [[1.0, 0.1], [0.0, 0.0], [5.0, 5.0]]))
    values = PointEvaluator(mesh, points)(flow.velocity)[:, 0]
    exact = 2 * points[:, 0] - points[:, 1]
    assert np.allclose(values[:-1], exact[:-1], atol=1e-12)
    assert np.isnan(values[-1])  # outside the domain


def test_force_coefficients_use_the_reference_length(dfg_mesh):
    import dataclasses
    geometry, mesh, _, facet_tags = dfg_mesh
    coefficients = []
    for length in (0.1, 0.2):
        g = dataclasses.replace(geometry, reference_length=length)
        flow = ChannelFlow(mesh, facet_tags, g, 1e-3, 0.2)
        flow.solve_steady(0.2)
        coefficients.append(flow.forces().drag_volume)
    assert coefficients[1] == pytest.approx(coefficients[0] / 2, rel=1e-10)


def test_shape_geometry_has_no_diameter():
    from aerodynamics.geometry import ChannelGeometry
    from aerodynamics.shapes import superellipse
    geometry = ChannelGeometry(shape=superellipse((0.3, 0.2), 0.05, 0.03))
    with pytest.raises(ValueError):
        geometry.diameter
    assert geometry.reference_length == 0.1
