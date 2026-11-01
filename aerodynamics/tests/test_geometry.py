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
