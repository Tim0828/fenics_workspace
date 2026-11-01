import json

import numpy as np
import pytest

from aerodynamics import generate_pinn_data as gen


def check_schema(archive, mode):
    expected = set(gen.SCHEMA) - (
        set() if mode == "transient" else set(gen.TRANSIENT_ONLY))
    assert set(archive.files) == expected
    sizes = {}
    for key, (shape, kind, _, _) in gen.SCHEMA.items():
        if key not in archive.files:
            continue
        array = archive[key]
        assert array.dtype.kind == kind, key
        assert array.ndim == len(shape), key
        for symbol, size in zip(shape, array.shape):
            if isinstance(symbol, int):
                assert size == symbol, key
            else:
                assert sizes.setdefault(symbol, size) == size, (key, symbol)
    return sizes


@pytest.mark.parametrize("mode", ["steady", "transient"])
def test_archive_schema(tmp_path, mode):
    speed = "0.2" if mode == "steady" else "1.0"
    gen.main(["--output", str(tmp_path), "--refinement", "0.5",
              "--inflow-speed", speed, "--final-time", "0.04", "--dt", "0.01",
              "--record-start", "0.02", "--save-every", "1",
              "--boundary-points", "16", "--collocation-points", "100"])
    archive = np.load(tmp_path / "case_0000.npz")
    sizes = check_schema(archive, mode)
    metadata = json.loads(str(archive["metadata"]))
    assert metadata["schema_version"] == gen.SCHEMA_VERSION
    assert metadata["parameters"]["mode"] == mode
    assert sizes["d"] == (2 if mode == "steady" else 3)

    times = archive["snapshot_times"]
    labels = archive["boundary_labels"]
    if mode == "transient":
        # t = 0 initial condition, then every step from record_start on.
        assert np.allclose(times, [0.0, 0.02, 0.03, 0.04])
        assert np.allclose(archive["force_time"], [0.01, 0.02, 0.03, 0.04])
        assert np.all(archive["initial_velocity"] == 0)
        assert archive["inflow_speed"][0] == 0
    # Boundary labels and targets (defects D1-D3).
    assert np.all(np.isnan(archive["boundary_velocity"][:, labels == 2]))
    assert not np.any(np.isnan(archive["boundary_velocity"][:, labels != 2]))
    assert np.abs(archive["boundary_pressure"][-1, labels == 1]).max() > 0
    centre = np.array([0.2, 0.2])
    radius = np.linalg.norm(archive["surface_coordinates"] - centre, axis=1)
    assert np.allclose(radius, 0.05)
    # FEM satisfies the Dirichlet targets (up to the discrete boundary).
    dirichlet = labels != 2
    assert np.allclose(archive["boundary_velocity_fem"][:, dirichlet],
                       archive["boundary_velocity"][:, dirichlet], atol=1e-4)
    for key in gen.SCHEMA:
        if key in archive.files and archive[key].dtype.kind == "f" \
                and key != "boundary_velocity":
            assert np.all(np.isfinite(archive[key])), key


def test_steady_mode_is_refused_above_critical_re():
    with pytest.raises(ValueError):
        gen.choose_mode("steady", reynolds=100, critical=45)
    assert gen.choose_mode("auto", reynolds=100, critical=45) == "transient"
    assert gen.choose_mode("auto", reynolds=20, critical=45) == "steady"
