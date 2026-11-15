import numpy as np
import pytest
import torch

from surrogate.data import (Normalisation, ShardDataset, Weights,
                            compute_normalisation, smooth_mask, weight_map)

from .conftest import HEIGHT, NX, NY, synthetic_case


@pytest.fixture(scope="module")
def norm(shards):
    return compute_normalisation(shards, "train")


def test_normalisation_statistics(shards, norm):
    fields = np.load(shards / "shards/train/fields.npy")
    sdf = np.load(shards / "shards/train/sdf.npy").astype(np.float32)
    fluid = sdf > 0
    u, v, p = fields[:, 0][fluid], fields[:, 1][fluid], fields[:, 2][fluid]
    assert norm.velocity_scale == pytest.approx(np.sqrt(np.mean(np.r_[u, v] ** 2)), rel=1e-6)
    assert norm.pressure_mean == pytest.approx(p.mean(), rel=1e-6)
    assert norm.pressure_scale == pytest.approx(p.std(), rel=1e-5)
    log_re = np.log([5.0, 20.0, 2.0, 35.0])
    assert norm.log_reynolds_mean == pytest.approx(log_re.mean())


def test_encode_decode_round_trip(norm):
    sdf, fields = synthetic_case(0.2, 10.0)
    encoded = norm.encode(fields)
    assert np.allclose(norm.decode(encoded), fields, atol=1e-5)
    assert np.allclose(norm.decode(torch.from_numpy(encoded)).numpy(), fields, atol=1e-5)
    # Velocity is only scaled, so zero stays zero (needed for hard no-slip).
    assert np.all(encoded[:2][:, sdf < 0] == 0)


def test_sample_layout(shards, norm):
    data = ShardDataset(shards, "train", norm)
    sample = data[1]
    assert sample["inputs"].shape == (4, NY, NX)
    assert sample["target"].shape == (3, NY, NX)
    assert sample["weight"].shape == sample["mask"].shape == (NY, NX)
    assert sample["reynolds"].shape == (1,)
    assert sample["reynolds"].item() == pytest.approx(norm.reynolds_feature(20.0))
    inputs = sample["inputs"].numpy()
    assert np.allclose(inputs[1], sample["mask"].numpy())
    assert inputs[2].min() == -1 and inputs[2].max() == 1  # x
    assert inputs[3].min() == -1 and inputs[3].max() == 1  # y
    solid = inputs[0] < 0
    assert solid.any() and np.all(sample["weight"].numpy()[solid] == 0)
    assert "target" not in ShardDataset(shards, "unlabelled", norm)[0]


def test_flip_mirrors_about_the_centreline(shards, norm):
    data = ShardDataset(shards, "train", norm, flip=True)
    assert len(data) == 8
    original, mirrored = data[2], data[2 + 4]
    assert data.case(6) == (data.cases[2], True)
    for key in ("mask", "weight"):
        assert torch.allclose(mirrored[key], original[key].flip(0))
    assert torch.allclose(mirrored["inputs"][:3], original["inputs"][:3].flip(1))
    assert torch.allclose(mirrored["inputs"][3], original["inputs"][3])  # y channel fixed
    t, m = original["target"], mirrored["target"]
    assert torch.allclose(m[0], t[0].flip(0)) and torch.allclose(m[2], t[2].flip(0))
    assert torch.allclose(m[1], -t[1].flip(0))


def test_weight_map():
    x = np.linspace(0, 2.2, NX)
    y = np.linspace(0, HEIGHT, NY)
    sdf, _ = synthetic_case(0.2, 10.0)
    weights = Weights(near_body=4.0, near_distance=0.05, wake=2.0, wake_length=0.5)
    w = weight_map(sdf, x, y, weights)
    fluid = sdf > 0
    assert np.all(w[~fluid] == 0) and np.all(w[fluid] >= 1)
    assert w[fluid & (sdf < 0.05)].min() >= 5.0
    far = fluid & (sdf > 0.05) & (x[None, :] > 1.5)
    assert np.all(w[far] == 1)
    # Near wake: 0.3 m behind the body, more than 0.05 m from it.
    j, i = np.argmin(np.abs(y - 0.2)), np.argmin(np.abs(x - 0.65))
    assert sdf[j, i] > 0.05 and w[j, i] == 1 + 2


def test_weight_map_gives_every_body_its_own_wake():
    x = np.linspace(0, 2.2, 221)
    y = np.linspace(0, HEIGHT, 42)
    xx, yy = np.meshgrid(x, y)
    upstream = np.hypot(xx - 0.3, yy - 0.12) - 0.04
    downstream = np.hypot(xx - 0.9, yy - 0.3) - 0.04
    sdf = np.minimum(upstream, downstream)
    weights = Weights(near_body=0.0, wake=2.0, wake_length=0.4, wake_margin=0.02)
    w = weight_map(sdf, x, y, weights)
    in_wake = lambda px, py: w[np.argmin(np.abs(y - py)), np.argmin(np.abs(x - px))] == 3
    assert in_wake(0.5, 0.12)      # behind the upstream body
    assert in_wake(1.1, 0.30)      # behind the downstream body
    assert not in_wake(1.1, 0.12)  # not widened to the other body's height


def test_smooth_mask():
    width = 0.01
    sdf = np.array([-1.0, 0.0, width, 1.0])
    mask = smooth_mask(sdf, width)
    assert mask[0] == 0.0 and mask[1] == 0.0  # exactly zero in the body and on the wall
    assert mask[2] == pytest.approx(np.tanh(1.0)) and mask[3] == pytest.approx(1.0)


def test_index_bounds(shards, norm):
    data = ShardDataset(shards, "train", norm)
    with pytest.raises(IndexError):
        data[len(data)]
    with pytest.raises(IndexError):
        data.case(-1)


def test_batched_encode_decode(norm):
    batch = np.stack([synthetic_case(0.2, 10.0)[1], synthetic_case(0.18, 5.0)[1]])
    encoded = norm.encode(batch)
    assert np.allclose(encoded[1], norm.encode(batch[1]))
    assert np.allclose(norm.decode(encoded), batch, atol=1e-5)
    assert np.allclose(norm.decode(torch.from_numpy(encoded)).numpy(), batch, atol=1e-5)


def test_pickling_drops_memory_maps_and_close_reopens(shards, norm):
    import pickle
    data = ShardDataset(shards, "train", norm)
    data[0]  # opens the memory maps in this process
    assert data._sdf is not None
    copy = pickle.loads(pickle.dumps(data))
    assert copy._sdf is None and copy._fields is None
    assert torch.equal(copy[0]["target"], data[0]["target"])
    data.close()
    assert data._sdf is None and data[0]["target"] is not None


def test_degenerate_statistics_raise(shards, tmp_path):
    import json
    import shutil
    root = tmp_path / "one"
    shutil.copytree(shards, root)
    cases = json.loads((root / "shards/train/cases.json").read_text())
    for case in cases:
        case["reynolds"] = 10.0
    (root / "shards/train/cases.json").write_text(json.dumps(cases))
    with pytest.raises(ValueError):
        compute_normalisation(root, "train")


def test_dataloader_with_workers(shards, norm):
    data = ShardDataset(shards, "train", norm, flip=True)
    data[0]  # memmaps open in the parent must not be shipped to the workers
    loader = torch.utils.data.DataLoader(data, batch_size=3, num_workers=2,
                                         shuffle=False,
                                         multiprocessing_context="forkserver")
    batches = list(loader)
    assert sum(len(b["index"]) for b in batches) == 8
    assert torch.allclose(batches[0]["target"][0], data[0]["target"])
