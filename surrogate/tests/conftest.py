import json

import numpy as np
import pytest

NX, NY, LENGTH, HEIGHT = 64, 16, 2.2, 0.41


def synthetic_case(center_y: float, reynolds: float):
    """A circle obstacle and smooth fields that vanish inside it."""
    x = np.linspace(0, LENGTH, NX)
    y = np.linspace(0, HEIGHT, NY)
    xx, yy = np.meshgrid(x, y)
    sdf = np.hypot(xx - 0.3, yy - center_y) - 0.05
    fluid = sdf > 0
    u = 6 * yy * (HEIGHT - yy) / HEIGHT ** 2 * fluid
    v = 0.1 * np.sin(np.pi * yy / HEIGHT) * np.exp(-((xx - 0.6) / 0.3) ** 2) * fluid
    p = (12 / reynolds) * (LENGTH - xx) * fluid
    return sdf, np.stack((u, v, p))


@pytest.fixture(scope="session")
def shards(tmp_path_factory):
    """A merged dataset with labelled train/test splits and an unlabelled one."""
    root = tmp_path_factory.mktemp("dataset")
    config = {"grid": {"nx": NX, "ny": NY, "length": LENGTH, "height": HEIGHT},
              "sdf_dtype": "float16", "field_dtype": "float32"}
    (root / "dataset.json").write_text(json.dumps(config))
    layout = {"train": [(0.18, 5.0), (0.22, 20.0), (0.2, 2.0), (0.19, 35.0)],
              "test": [(0.21, 10.0)], "unlabelled": [(0.2, 8.0)]}
    for split, specs in layout.items():
        directory = root / "shards" / split
        directory.mkdir(parents=True)
        cases = [synthetic_case(cy, re) for cy, re in specs]
        np.save(directory / "sdf.npy", np.stack([c[0] for c in cases]).astype(np.float16))
        if split != "unlabelled":
            np.save(directory / "fields.npy",
                    np.stack([c[1] for c in cases]).astype(np.float32))
        records = [{"id": f"{split}_{k}", "reynolds": re, "speed": re * 1e-2,
                    "family": "superellipse", "split": split}
                   for k, (_, re) in enumerate(specs)]
        (directory / "cases.json").write_text(json.dumps(records))
    return root
