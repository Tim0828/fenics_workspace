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


def test_smooth_mask():
    sdf = np.array([-1.0, 0.0, 1.0])
    assert np.allclose(smooth_mask(sdf, 0.01), [0.0, 0.5, 1.0], atol=1e-6)


def test_dataloader_with_workers(shards, norm):
    data = ShardDataset(shards, "train", norm, flip=True)
    loader = torch.utils.data.DataLoader(data, batch_size=3, num_workers=2,
                                         shuffle=False)
    batches = list(loader)
    assert sum(len(b["index"]) for b in batches) == 8
    assert torch.allclose(batches[0]["target"][0], data[0]["target"])
