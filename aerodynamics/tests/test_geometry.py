import numpy as np
import pytest
import ufl
from dolfinx import fem, mesh as dmesh

from aerodynamics.geometry import (FACET_TAG_NAMES, INLET, OBSTACLE, OUTLET,
                                   WALLS, ChannelGeometry, MeshSettings,
                                   build_mesh)


def tag_length(mesh, facet_tags, tag):
    ds = ufl.Measure("ds", domain=mesh, subdomain_data=facet_tags)
    return mesh.comm.allreduce(fem.assemble_scalar(fem.form(1.0 * ds(tag))))


def test_every_boundary_facet_has_exactly_one_tag(dfg_mesh):
    _, mesh, _, facet_tags = dfg_mesh
    mesh.topology.create_connectivity(1, 2)
    exterior = dmesh.exterior_facet_indices(mesh.topology)
    assert len(np.unique(facet_tags.indices)) == len(facet_tags.indices)
    assert np.array_equal(np.sort(facet_tags.indices), np.sort(exterior))
    for tag in FACET_TAG_NAMES:
        assert len(facet_tags.find(tag)) > 0


def test_tag_lengths(dfg_mesh):
    geometry, mesh, _, facet_tags = dfg_mesh
    expected = {INLET: geometry.height, OUTLET: geometry.height,
                WALLS: 2 * geometry.length,
                OBSTACLE: 2 * np.pi * geometry.obstacle_radius}
    for tag, length in expected.items():
        # Curved (P2) geometry: the circle perimeter error is O(h^4).
        assert tag_length(mesh, facet_tags, tag) == pytest.approx(length, rel=1e-5)


def test_obstacle_resolution():
    geometry = ChannelGeometry()
    _, _, facet_tags = build_mesh(geometry, MeshSettings(refinement=1.0))
    assert len(facet_tags.find(OBSTACLE)) >= 64


def test_empty_channel(empty_channel):
    _, _, _, facet_tags = empty_channel
    assert len(facet_tags.find(OBSTACLE)) == 0
    assert all(len(facet_tags.find(t)) > 0 for t in (INLET, OUTLET, WALLS))


def test_obstacle_outside_channel_is_rejected():
    with pytest.raises(ValueError):
        build_mesh(ChannelGeometry(obstacle_y=0.39), MeshSettings(refinement=0.5))


@pytest.fixture(scope="module", params=["superellipse", "fourier", "naca", "union"])
def shape_mesh(request):
    from aerodynamics.shapes import random_shape
    shape = random_shape(np.random.default_rng(11), family=request.param)
    geometry = ChannelGeometry(shape=shape)
    return (shape, geometry, *build_mesh(geometry, MeshSettings(refinement=0.5)))


def test_shape_boundary_is_fully_tagged(shape_mesh):
    _, _, mesh, _, facet_tags = shape_mesh
    mesh.topology.create_connectivity(1, 2)
    exterior = dmesh.exterior_facet_indices(mesh.topology)
    assert np.array_equal(np.sort(facet_tags.indices), np.sort(exterior))
    for tag in FACET_TAG_NAMES:
        assert len(facet_tags.find(tag)) > 0


def test_shape_mesh_follows_the_curves(shape_mesh):
    from aerodynamics.shapes import signed_distance
    shape, _, mesh, _, facet_tags = shape_mesh
    assert tag_length(mesh, facet_tags, OBSTACLE) == pytest.approx(
        shape.perimeter, rel=2e-3)
    nodes = np.unique(dmesh.entities_to_geometry(
        mesh, 1, facet_tags.find(OBSTACLE)).ravel())
    deviation = signed_distance(shape, mesh.geometry.x[nodes, :2])
    assert np.abs(deviation).max() < 5e-4


def test_circle_mesh_is_unchanged_by_shape_support():
    # The production DFG mesh must stay the verified one (3584 cells).
    from aerodynamics.geometry import PRODUCTION_MESH
    mesh, _, _ = build_mesh(ChannelGeometry(), PRODUCTION_MESH)
    assert mesh.topology.index_map(2).size_global == 3584


def regression_shape(name):
    """Shapes that once produced inverted cells, frozen as fixtures so the
    tests do not depend on random streams (tests/data/regression_shapes.json)."""
    import json
    from pathlib import Path
    from aerodynamics.shapes import Shape
    data = json.loads((Path(__file__).parent / "data" / "regression_shapes.json")
                      .read_text())
    return Shape.from_dict(data[name]["shape"])


def test_sharp_corner_gives_no_inverted_cells():
    # Regression: the spline overshot the NACA trailing edge and curvature
    # sizing produced a folded P2 cell there (min det J < 0), which broke the
    # discrete mass balance.
    from aerodynamics.geometry import (INLET, OUTLET, PRODUCTION_MESH,
                                       min_jacobian_determinant)
    from aerodynamics.solver import ChannelFlow
    shape = regression_shape("naca_sharp_trailing_edge")
    assert [len(c) for c in shape.corners] == [1]  # the trailing edge
    geometry = ChannelGeometry(shape=shape)
    mesh, _, facet_tags = build_mesh(geometry, PRODUCTION_MESH)
    assert min_jacobian_determinant(mesh) > 0
    flow = ChannelFlow(mesh, facet_tags, geometry, 1e-3, 0.39)
    flow.solve_steady(0.39)
    inflow = flow.flux(INLET)
    assert abs(inflow + flow.flux(OUTLET)) < 1e-10 * abs(inflow)


def test_rounded_union_junction_gives_no_inverted_cells():
    # Regression: at a contour-rounded union junction the minimum mesh size
    # (h / 10) kept the boundary edges too long for the bend and a curved
    # edge folded its cell.
    from aerodynamics.geometry import PRODUCTION_MESH, min_jacobian_determinant
    shape = regression_shape("union_rounded_junction")
    assert sum(len(c) for c in shape.corners) > 0  # has junction corners
    mesh, _, _ = build_mesh(ChannelGeometry(shape=shape), PRODUCTION_MESH)
    assert min_jacobian_determinant(mesh) > 0


def test_min_jacobian_determinant_detects_inverted_cells(dfg_mesh):
    from aerodynamics.geometry import min_jacobian_determinant
    _, mesh, _, _ = dfg_mesh
    assert min_jacobian_determinant(mesh) > 0
    x = mesh.geometry.x
    original = x.copy()
    x[:, 0] *= -1  # mirroring reverses every cell's orientation
    try:
        assert min_jacobian_determinant(mesh) < 0
    finally:
        x[:] = original
