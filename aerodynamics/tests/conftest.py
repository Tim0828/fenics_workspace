import pytest

from aerodynamics.geometry import ChannelGeometry, MeshSettings, build_mesh

COARSE = MeshSettings(refinement=0.5)


@pytest.fixture(scope="session")
def dfg_mesh():
    geometry = ChannelGeometry()
    return (geometry, *build_mesh(geometry, COARSE))


@pytest.fixture(scope="session")
def empty_channel():
    geometry = ChannelGeometry(obstacle_radius=0.0)
    return (geometry, *build_mesh(geometry, COARSE))
