import json

import numpy as np
import pytest

from aerodynamics import dataset
from aerodynamics.grid import Grid


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    output = tmp_path_factory.mktemp("dataset")
    config = dataset.default_config(
        labelled=4, unlabelled=2, ood_reynolds_cases=1, holdout_fraction=0.25,
        grid=Grid(nx=48, ny=12).as_dict(),
        mesh={**dataset.PRODUCTION_MESH.as_dict(), "refinement": 0.5},
        fractions={"train": 1.0, "validation": 0.0, "test": 0.0})
    dataset.init(output, config)
    dataset.generate(output, log=lambda message: None)
    return output, config


def test_manifest(tiny):
    output, config = tiny
    manifest = json.loads((output / "manifest.json").read_text())
    assert len(manifest) == 4 + 1 + 2
    assert [c["id"] for c in manifest] == [f"case_{k:06d}" for k in range(7)]
    held_out = [c for c in manifest if c["family"] == "naca" and c["labelled"]]
    assert held_out and all(c["split"] == "ood_family" for c in held_out)
    low, high = config["reynolds"]
    for case in manifest:
        if case["split"] == "ood_reynolds":
            assert config["ood_reynolds"][0] <= case["reynolds"] <= config["ood_reynolds"][1]
        else:
            assert low <= case["reynolds"] <= high
            assert case["family"] != "naca" or case["split"] == "ood_family"
    # The manifest is reproducible from the settings.
    assert dataset.make_manifest(config) == manifest


def test_generate_writes_records_and_restarts(tiny):
    output, _ = tiny
    records = [json.loads(p.read_text()) for p in sorted((output / "cases").glob("*.json"))]
    assert len(records) == 7
    assert all(r["status"] in ("ok", "rejected", "failed") for r in records)
    stamps = {p: p.stat().st_mtime_ns for p in (output / "cases").glob("*.json")}
    dataset.generate(output, log=lambda message: None)  # nothing left to do
    assert stamps == {p: p.stat().st_mtime_ns for p in (output / "cases").glob("*.json")}


def test_merge_and_open_split(tiny):
    output, config = tiny
    summary = dataset.merge(output)
    grid = Grid(**config["grid"])
    for split in ("train", "unlabelled"):
        data = dataset.open_split(output, split)
        n = summary[split]["ok"]
        assert n > 0 and data["sdf"].shape == (n, *grid.shape)
        assert len(data["cases"]) == n
        assert data["sdf"].dtype == np.float16
    train = dataset.open_split(output, "train")
    assert train["fields"].dtype == np.float32
    fields = np.asarray(train["fields"], dtype=float)
    assert fields.shape == (summary["train"]["ok"], 3, *grid.shape)
    solid = np.asarray(train["sdf"]) < 0
    assert np.all(fields[:, 0][solid] == 0)
    # Inflow: parabolic profile with mean 1 in units of U.
    y = grid.y
    profile = 6 * y * (grid.height - y) / grid.height ** 2
    assert np.allclose(fields[:, 0, :, 0], profile, atol=2e-3)  # float16
    assert "fields" not in dataset.open_split(output, "unlabelled")


def test_init_refuses_to_overwrite(tiny):
    output, config = tiny
    with pytest.raises(FileExistsError):
        dataset.init(output, config)


def test_merge_removes_stale_shards(tiny):
    output, _ = tiny
    stale = output / "shards" / "validation"
    stale.mkdir(parents=True, exist_ok=True)
    (stale / "sdf.npy").write_bytes(b"old")
    summary = dataset.merge(output)
    assert summary["validation"]["ok"] == 0 and not stale.exists()


def test_merge_releases_memory_maps_before_renaming(tiny, monkeypatch):
    # Regression: the last split's memmap was still open when shards.tmp was
    # renamed to shards. Linux allows that; a Windows-backed mount (Docker
    # Desktop bind mount) raises PermissionError. Spy on every memmap merge
    # opens and require that none is alive at a directory rename.
    import os
    import weakref

    output, _ = tiny
    maps = []
    open_memmap = np.lib.format.open_memmap

    def spy(*args, **kwargs):
        array = open_memmap(*args, **kwargs)
        maps.append(weakref.ref(array))
        return array

    replace = os.replace
    renamed = []

    def checked_replace(source, target):
        # Pure reference counting, like the real merge: no gc.collect().
        if os.path.isdir(source):
            assert all(ref() is None for ref in maps), "memmap open during rename"
            renamed.append(source)
        replace(source, target)

    monkeypatch.setattr(np.lib.format, "open_memmap", spy)
    monkeypatch.setattr(os, "replace", checked_replace)
    had_shards = (output / "shards").exists()
    dataset.merge(output)  # (shards -> shards.old,) shards.tmp -> shards
    dataset.merge(output)  # shards -> shards.old, shards.tmp -> shards
    assert maps and len(renamed) == (4 if had_shards else 3)
    assert (output / "shards").is_dir()
    assert not (output / "shards.tmp").exists() and not (output / "shards.old").exists()


def test_merge_releases_memory_maps_when_interrupted(tiny, monkeypatch):
    # An error while filling a split must not leave its memory maps alive
    # (in a notebook the traceback would keep shards.tmp mapped).
    import weakref

    output, _ = tiny
    maps = []
    open_memmap = np.lib.format.open_memmap

    def spy(*args, **kwargs):
        array = open_memmap(*args, **kwargs)
        maps.append(weakref.ref(array))
        return array

    def broken_load(*args, **kwargs):
        raise OSError("unreadable case file")

    dataset.merge(output)
    before = sorted(p.name for p in (output / "shards").rglob("*"))
    monkeypatch.setattr(np.lib.format, "open_memmap", spy)
    monkeypatch.setattr(np, "load", broken_load)
    with pytest.raises(OSError):
        dataset.merge(output)
    assert maps and all(ref() is None for ref in maps)
    # The failed merge left shards.tmp behind but the previous shards intact;
    # the next merge cleans up and succeeds.
    assert (output / "shards.tmp").exists()
    assert sorted(p.name for p in (output / "shards").rglob("*")) == before
    monkeypatch.undo()
    dataset.merge(output)
    assert (output / "shards").is_dir() and not (output / "shards.tmp").exists()
