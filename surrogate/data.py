"""Training data from the merged dataset shards (see aerodynamics/SCHEMA.md).

A sample is built from one case of a split:

* ``inputs`` ``(4, ny, nx)``: scaled signed distance, smooth fluid mask and
  the two coordinate channels (both in [-1, 1]);
* ``reynolds`` ``(1,)``: standardised log(Re), for FiLM conditioning;
* ``target`` ``(3, ny, nx)``: u/U, v/U, p/U^2, normalised with the training
  statistics (velocity scaled only, so zero stays zero; pressure
  standardised);
* ``weight`` ``(ny, nx)``: per-node weight of the data loss: zero in the
  obstacle, one in the fluid, larger near the body and in the near wake;
* ``mask`` ``(ny, nx)``: the smooth fluid mask (also in ``inputs``).

With ``flip=True`` the split is doubled by mirroring every case about the
channel centreline (y -> H - y, v -> -v). The inlet profile and the walls
are symmetric, so the mirrored field is again an exact solution. Indices
``>= n_cases`` are the mirrored copies, which keeps epochs reproducible.

This module does not import DOLFINx.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

REFERENCE_LENGTH = 0.1  # L_ref of the FEM data (aerodynamics.geometry)


@dataclass
class Normalisation:
    """Scales of the target channels and of the Reynolds-number feature."""

    velocity_scale: float
    pressure_mean: float
    pressure_scale: float
    log_reynolds_mean: float
    log_reynolds_scale: float

    def as_dict(self) -> dict:
        return asdict(self)

    def encode(self, fields: np.ndarray) -> np.ndarray:
        """Physical (nondimensional) fields -> network targets."""
        out = np.empty_like(fields, dtype=np.float32)
        out[:2] = fields[:2] / self.velocity_scale
        out[2] = (fields[2] - self.pressure_mean) / self.pressure_scale
        return out

    def decode(self, target):
        """Network outputs -> nondimensional fields (numpy or torch)."""
        velocity = target[..., :2, :, :] * self.velocity_scale
        pressure = target[..., 2:, :, :] * self.pressure_scale + self.pressure_mean
        if isinstance(target, torch.Tensor):
            return torch.cat((velocity, pressure), dim=-3)
        return np.concatenate((velocity, pressure), axis=-3)

    def reynolds_feature(self, reynolds: float) -> float:
        return (np.log(reynolds) - self.log_reynolds_mean) / self.log_reynolds_scale


@dataclass
class Weights:
    """Data-loss weights per node (plan §5)."""

    near_body: float = 4.0        # extra weight within near_distance of the body
    near_distance: float = 0.05   # m
    wake: float = 2.0             # extra weight in the near wake
    wake_length: float = 0.5      # m behind the body
    wake_margin: float = 0.05     # m above and below the body


def read_split(root: Path, split: str) -> tuple[dict, list[dict], Path]:
    """Dataset settings, case records and the shard directory of a split."""
    root = Path(root)
    config = json.loads((root / "dataset.json").read_text())
    directory = root / "shards" / split
    cases = json.loads((directory / "cases.json").read_text())
    return config, cases, directory


def smooth_mask(sdf: np.ndarray, width: float) -> np.ndarray:
    """0 inside the obstacle, 1 in the fluid, tanh transition over ``width``."""
    return (0.5 * (1.0 + np.tanh(sdf / width))).astype(np.float32)


def weight_map(sdf: np.ndarray, x: np.ndarray, y: np.ndarray,
               weights: Weights) -> np.ndarray:
    """Data-loss weight: 0 in the obstacle, >= 1 in the fluid."""
    fluid = sdf > 0
    weight = fluid.astype(np.float32)
    weight += weights.near_body * (fluid & (sdf < weights.near_distance))
    solid = ~fluid
    if solid.any():
        rows, cols = np.nonzero(solid)
        x0, x1 = x[cols].min(), x[cols].max()
        y0, y1 = y[rows].min(), y[rows].max()
        wake = ((x[None, :] > x1) & (x[None, :] < x1 + weights.wake_length)
                & (y[:, None] > y0 - weights.wake_margin)
                & (y[:, None] < y1 + weights.wake_margin))
        weight += weights.wake * (fluid & wake)
    return weight


def compute_normalisation(root: Path, split: str = "train") -> Normalisation:
    """Target and Re statistics over the fluid nodes of ``split``."""
    _, cases, directory = read_split(root, split)
    fields = np.load(directory / "fields.npy", mmap_mode="r")
    sdf = np.load(directory / "sdf.npy", mmap_mode="r")
    velocity_sq, pressure, pressure_sq, count = 0.0, 0.0, 0.0, 0
    for k in range(len(cases)):
        fluid = np.asarray(sdf[k], dtype=np.float32) > 0
        f = np.asarray(fields[k], dtype=np.float64)
        velocity_sq += float((f[0][fluid] ** 2 + f[1][fluid] ** 2).sum())
        pressure += float(f[2][fluid].sum())
        pressure_sq += float((f[2][fluid] ** 2).sum())
        count += int(fluid.sum())
    del fields, sdf
    p_mean = pressure / count
    log_re = np.log([c["reynolds"] for c in cases])
    return Normalisation(
        velocity_scale=float(np.sqrt(velocity_sq / (2 * count))),
        pressure_mean=float(p_mean),
        pressure_scale=float(np.sqrt(max(pressure_sq / count - p_mean ** 2, 1e-12))),
        log_reynolds_mean=float(log_re.mean()),
        log_reynolds_scale=float(max(log_re.std(), 1e-6)))


class ShardDataset(Dataset):
    """Samples of one split of a merged dataset (labelled or unlabelled)."""

    def __init__(self, root: Path, split: str, normalisation: Normalisation,
                 flip: bool = False, weights: Weights = Weights(),
                 reference_length: float = REFERENCE_LENGTH):
        self.config, self.cases, self.directory = read_split(root, split)
        self.normalisation = normalisation
        self.flip = flip
        self.weights = weights
        self.reference_length = reference_length
        grid = self.config["grid"]
        self.x = np.linspace(0.0, grid["length"], grid["nx"])
        self.y = np.linspace(0.0, grid["height"], grid["ny"])
        self.spacing = max(grid["length"] / (grid["nx"] - 1),
                           grid["height"] / (grid["ny"] - 1))
        xx, yy = np.meshgrid(2 * self.x / grid["length"] - 1,
                             2 * self.y / grid["height"] - 1)
        self.coordinates = np.stack((xx, yy)).astype(np.float32)
        self.labelled = (self.directory / "fields.npy").exists()
        self._sdf = self._fields = None  # opened lazily (per worker)

    def __len__(self) -> int:
        return len(self.cases) * (2 if self.flip else 1)

    def _arrays(self):
        if self._sdf is None:
            self._sdf = np.load(self.directory / "sdf.npy", mmap_mode="r")
            if self.labelled:
                self._fields = np.load(self.directory / "fields.npy", mmap_mode="r")
        return self._sdf, self._fields

    def close(self):
        """Release the memory maps (needed before re-merging on Windows mounts)."""
        self._sdf = self._fields = None

    def case(self, index: int) -> tuple[dict, bool]:
        n = len(self.cases)
        return self.cases[index % n], index >= n

    def __getitem__(self, index: int) -> dict:
        n = len(self.cases)
        flipped = index >= n
        k = index % n
        sdf_all, fields_all = self._arrays()
        sdf = np.asarray(sdf_all[k], dtype=np.float32)
        fields = (np.asarray(fields_all[k], dtype=np.float32)
                  if fields_all is not None else None)
        if flipped:
            sdf = sdf[::-1].copy()
            if fields is not None:
                fields = fields[:, ::-1].copy()
                fields[1] *= -1.0
        mask = smooth_mask(sdf, self.spacing)
        scaled = np.clip(sdf / self.reference_length, -1.0, 4.0) / 4.0
        inputs = np.concatenate((scaled[None], mask[None], self.coordinates))
        sample = {
            "inputs": torch.from_numpy(inputs.astype(np.float32)),
            "reynolds": torch.tensor(
                [self.normalisation.reynolds_feature(self.cases[k]["reynolds"])],
                dtype=torch.float32),
            "mask": torch.from_numpy(mask),
            "weight": torch.from_numpy(weight_map(sdf, self.x, self.y, self.weights)),
            "index": index,
        }
        if fields is not None:
            sample["target"] = torch.from_numpy(self.normalisation.encode(fields))
        return sample
