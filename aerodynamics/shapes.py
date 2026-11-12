"""Obstacle shapes inside the design box (plan §2).

A shape is one or more closed curves, stored as polylines (counter-clockwise,
first point not repeated) with the indices of their sharp corners. The
polylines are the geometric truth: the FEM mesh is built from them
(``geometry.build_mesh``) and the signed distance field (SDF) used by the
network is computed exactly from them (``signed_distance``).

Shape families (``FAMILIES``):

* ``superellipse``: |x/a|^n + |y/b|^n = 1, rotated (n = 2 is an ellipse).
* ``fourier``: star-shaped body, radius a truncated Fourier series in angle.
* ``naca``: NACA 4-digit airfoil with a closed trailing edge, at an angle of
  attack.
* ``union``: union of two or three of the above (several bodies or merged
  bodies, i.e. topology variation).

Every family takes a ``numpy.random.Generator`` (or explicit parameters) and
returns a ``Shape``. ``check_shape`` reports violations of the geometric
validity rules.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import contourpy
import numpy as np
from matplotlib.path import Path as MplPath
from scipy.spatial import cKDTree

# Polyline resolution used to describe shapes (points per curve, roughly).
CURVE_POINTS = 400
# Turning angle above which a polyline vertex is treated as a sharp corner.
CORNER_ANGLE = np.deg2rad(30.0)


@dataclass(frozen=True)
class DesignBox:
    """Region of the channel that obstacles must lie in."""

    x_min: float = 0.1
    x_max: float = 0.6
    y_min: float = 0.06
    y_max: float = 0.35

    @property
    def center(self) -> np.ndarray:
        return np.array([(self.x_min + self.x_max) / 2,
                         (self.y_min + self.y_max) / 2])

    @property
    def size(self) -> np.ndarray:
        return np.array([self.x_max - self.x_min, self.y_max - self.y_min])

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class ShapeRules:
    """Geometric validity rules (lengths in the channel units)."""

    min_feature: float = 0.01      # minimum local thickness
    min_gap: float = 0.02          # minimum gap between separate bodies
    min_area: float = 2e-3         # about 25 % of the DFG cylinder
    max_area: float = 2.5e-2
    min_radius: float = 2e-3       # minimum radius of convex curvature
    corner_exemption: float = 0.05  # thickness rule ignored this close to corners

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclass
class Shape:
    """Closed curves (counter-clockwise polylines) and their sharp corners."""

    curves: list[np.ndarray]
    family: str
    parameters: dict
    corners: list[np.ndarray] = field(default_factory=list)

    def __post_init__(self):
        curves, corners = [], []
        for i, curve in enumerate(self.curves):
            curve = np.asarray(curve, dtype=float)
            if np.allclose(curve[0], curve[-1]):
                curve = curve[:-1]
            given = (np.asarray(self.corners[i], dtype=int) if self.corners
                     else None)
            if polygon_area(curve) < 0:
                curve = curve[::-1].copy()
                if given is not None:
                    given = np.sort(len(curve) - 1 - given)
            curves.append(curve)
            corners.append(detect_corners(curve) if given is None else given)
        self.curves, self.corners = curves, corners

    @property
    def bounding_box(self) -> tuple[np.ndarray, np.ndarray]:
        points = np.vstack(self.curves)
        return points.min(axis=0), points.max(axis=0)

    @property
    def area(self) -> float:
        return float(sum(polygon_area(c) for c in self.curves))

    @property
    def perimeter(self) -> float:
        return float(sum(_segment_lengths(c).sum() for c in self.curves))

    def to_dict(self) -> dict:
        return {"family": self.family, "parameters": self.parameters,
                "curves": [c.tolist() for c in self.curves],
                "corners": [c.tolist() for c in self.corners]}

    @classmethod
    def from_dict(cls, data: dict) -> "Shape":
        return cls([np.asarray(c) for c in data["curves"]], data["family"],
                   data["parameters"],
                   [np.asarray(c, dtype=int) for c in data["corners"]])


# --------------------------------------------------------------- polylines
def _segment_lengths(curve: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.roll(curve, -1, axis=0) - curve, axis=1)


def polygon_area(curve: np.ndarray) -> float:
    """Signed area (positive for counter-clockwise curves)."""
    x, y = curve[:, 0], curve[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def _counter_clockwise(curve: np.ndarray) -> np.ndarray:
    if np.allclose(curve[0], curve[-1]):
        curve = curve[:-1]
    return curve if polygon_area(curve) > 0 else curve[::-1].copy()


def turning_angles(curve: np.ndarray) -> np.ndarray:
    """Absolute turning angle at every vertex of a closed polyline."""
    incoming = curve - np.roll(curve, 1, axis=0)
    outgoing = np.roll(curve, -1, axis=0) - curve
    cross = incoming[:, 0] * outgoing[:, 1] - incoming[:, 1] * outgoing[:, 0]
    dot = np.sum(incoming * outgoing, axis=1)
    return np.abs(np.arctan2(cross, dot))


def detect_corners(curve: np.ndarray, angle: float = CORNER_ANGLE) -> np.ndarray:
    return np.flatnonzero(turning_angles(curve) > angle)


def resample(curve: np.ndarray, spacing: float,
             corners: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Resample a closed polyline to roughly uniform ``spacing``.

    Corners are kept as vertices. Returns the new polyline and the indices of
    the corners in it.
    """
    corners = np.asarray([] if corners is None else corners, dtype=int)
    n = len(curve)
    # Split the closed curve into pieces between corners (or one closed piece).
    breaks = np.sort(corners) if len(corners) else np.array([0])
    points, new_corners = [], []
    for k, start in enumerate(breaks):
        end = breaks[(k + 1) % len(breaks)]
        stop = end if end > start else end + n
        piece = curve[np.arange(start, stop + 1) % n]
        s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(piece, axis=0),
                                                            axis=1))))
        count = max(int(np.ceil(s[-1] / spacing)), 2 if len(corners) else 8)
        targets = np.linspace(0.0, s[-1], count + 1)[:-1]
        if len(corners):
            new_corners.append(sum(len(p) for p in points))
        points.append(np.column_stack([np.interp(targets, s, piece[:, i])
                                       for i in range(2)]))
    return np.vstack(points), np.asarray(new_corners, dtype=int)


def radius_of_curvature(curve: np.ndarray) -> np.ndarray:
    """Circumradius of every vertex and its two neighbours (closed curve)."""
    a, b, c = np.roll(curve, 1, axis=0), curve, np.roll(curve, -1, axis=0)
    ab, bc, ca = (np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1),
                  np.linalg.norm(a - c, axis=1))
    cross = ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
             - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    return ab * bc * ca / np.maximum(2 * np.abs(cross), 1e-300)


def resample_adaptive(curve: np.ndarray, spacing: float, corners=None,
                      points_per_turn: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Resample with spacing ``min(spacing, 2 pi R / points_per_turn)``.

    ``R`` is the local radius of curvature, so tight bends such as leading
    edges get proportionally more points. Corners are kept as vertices.
    """
    target = np.clip(2 * np.pi * radius_of_curvature(curve) / points_per_turn,
                     spacing / 20, spacing)
    # Spread the local spacing over neighbouring vertices to avoid jumps.
    target = np.minimum.reduce([np.roll(target, k) for k in range(-3, 4)])
    corners = np.asarray([] if corners is None else corners, dtype=int)
    if len(corners):
        # Grade towards corners, where splines tend to overshoot.
        to_corner = np.min(np.linalg.norm(
            curve[:, None, :] - curve[corners][None, :, :], axis=2), axis=1)
        target = np.minimum(target, spacing / 4 + 0.5 * to_corner)
    # Place points uniformly in the coordinate n(s) = int ds / h(s), which
    # counts the points needed up to arclength s.
    density = _segment_lengths(curve) / (0.5 * (target + np.roll(target, -1)))
    n = np.concatenate(([0.0], np.cumsum(density)))
    breaks = np.sort(corners) if len(corners) else np.array([0])
    points, new_corners = [], []
    for k, start in enumerate(breaks):
        end = breaks[(k + 1) % len(breaks)]
        stop = end if end > start else end + len(curve)
        index = np.arange(start, stop + 1)
        piece = curve[index % len(curve)]
        n_piece = n[start:stop + 1] if stop < len(n) else np.concatenate(
            (n[start:], n[-1] + n[1:stop - len(curve) + 1]))
        n_piece = n_piece - n_piece[0]
        count = max(int(np.ceil(n_piece[-1])), 2 if len(corners) else 8)
        targets = np.linspace(0.0, n_piece[-1], count + 1)[:-1]
        if len(corners):
            new_corners.append(sum(len(p) for p in points))
        points.append(np.column_stack([np.interp(targets, n_piece, piece[:, i])
                                       for i in range(2)]))
    return np.vstack(points), np.asarray(new_corners, dtype=int)


# --------------------------------------------------------- signed distance
def _segment_distance(points: np.ndarray, a: np.ndarray, b: np.ndarray):
    """Distance from each point to the nearest of the segments a[i]-b[i]."""
    ab = b - a
    length2 = np.maximum(np.sum(ab * ab, axis=1), 1e-300)
    best = np.full(len(points), np.inf)
    for start in range(0, len(a), 256):
        sl = slice(start, start + 256)
        ap = points[:, None, :] - a[None, sl, :]
        t = np.clip(np.sum(ap * ab[None, sl, :], axis=2) / length2[None, sl], 0, 1)
        d = ap - t[..., None] * ab[None, sl, :]
        best = np.minimum(best, np.sqrt(np.min(np.sum(d * d, axis=2), axis=1)))
    return best


def inside(shape: Shape, points: np.ndarray) -> np.ndarray:
    """True for points inside the obstacle (even-odd rule over all curves)."""
    result = np.zeros(len(points), dtype=bool)
    for curve in shape.curves:
        result ^= MplPath(curve).contains_points(points)
    return result


def signed_distance(shape: Shape, points: np.ndarray, sample: float = 2e-4,
                    candidates: int = 16, chunk: int = 65536) -> np.ndarray:
    """Signed distance to the shape boundary: positive in the fluid.

    The boundary segments are sampled every ``sample`` (with their segment
    index); a KD-tree gives the ``candidates`` nearest samples of each point,
    and the distance is computed exactly to their segments. This is exact
    unless all candidates miss the nearest segment, in which case the error
    is at most ``sample / 2``.
    """
    points = np.asarray(points, dtype=float)
    a = np.vstack(shape.curves)
    b = np.vstack([np.roll(c, -1, axis=0) for c in shape.curves])
    counts = np.maximum(np.ceil(np.linalg.norm(b - a, axis=1) / sample), 1).astype(int)
    segment = np.repeat(np.arange(len(a)), counts)
    t = (np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
         + 0.5) / np.repeat(counts, counts)
    samples = a[segment] + t[:, None] * (b - a)[segment]
    tree = cKDTree(samples)
    k = min(candidates, len(samples))
    distance = np.empty(len(points))
    for start in range(0, len(points), chunk):
        p = points[start:start + chunk]
        _, nearest = tree.query(p, k=k)
        seg = segment[nearest.reshape(len(p), k)]
        pa = p[:, None, :] - a[seg]
        ab = (b - a)[seg]
        along = np.clip(np.sum(pa * ab, axis=2)
                        / np.maximum(np.sum(ab * ab, axis=2), 1e-300), 0.0, 1.0)
        offset = pa - along[..., None] * ab
        distance[start:start + chunk] = np.sqrt(np.min(np.sum(offset ** 2, axis=2),
                                                       axis=1))
    return np.where(inside(shape, points), -distance, distance)


# -------------------------------------------------------------- families
def _transform(local: np.ndarray, center, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return local @ np.array([[c, s], [-s, c]]) + np.asarray(center)


def superellipse(center, a: float, b: float, exponent: float = 2.0,
                 angle: float = 0.0) -> Shape:
    t = np.linspace(0, 2 * np.pi, CURVE_POINTS, endpoint=False)
    e = 2.0 / exponent
    local = np.column_stack((a * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** e,
                             b * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** e))
    return Shape([_transform(local, center, angle)], "superellipse",
                 {"center": list(map(float, center)), "a": a, "b": b,
                  "exponent": exponent, "angle": angle})


def fourier(center, radius: float, cosines, sines, angle: float = 0.0) -> Shape:
    """r(t) = radius * (1 + sum_k c_k cos(k t) + s_k sin(k t)), k = 2, 3, ..."""
    t = np.linspace(0, 2 * np.pi, CURVE_POINTS, endpoint=False)
    k = np.arange(2, 2 + len(cosines))
    r = radius * (1 + np.cos(np.outer(t, k)) @ np.asarray(cosines)
                  + np.sin(np.outer(t, k)) @ np.asarray(sines))
    if r.min() <= 0:
        raise ValueError("Fourier radius must stay positive")
    local = np.column_stack((r * np.cos(t), r * np.sin(t)))
    return Shape([_transform(local, center, angle)], "fourier",
                 {"center": list(map(float, center)), "radius": radius,
                  "cosines": list(map(float, cosines)),
                  "sines": list(map(float, sines)), "angle": angle})


def naca(center, chord: float, camber: float, camber_position: float,
         thickness: float, angle_of_attack: float) -> Shape:
    """NACA 4-digit airfoil (closed trailing edge), rotated about ``center``.

    ``center`` is the mid-chord point; a positive angle of attack pitches the
    nose up (the airfoil is rotated clockwise).
    """
    beta = np.linspace(0, np.pi, CURVE_POINTS // 2)
    x = 0.5 * (1 - np.cos(beta))  # cosine spacing, refined at both ends
    yt = 5 * thickness * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2
                          + 0.2843 * x ** 3 - 0.1036 * x ** 4)
    m, p = camber, camber_position
    if m > 0:
        front = x < p
        yc = np.where(front, m / p ** 2 * (2 * p * x - x ** 2),
                      m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x ** 2))
        dyc = np.where(front, 2 * m / p ** 2 * (p - x),
                       2 * m / (1 - p) ** 2 * (p - x))
    else:
        yc, dyc = np.zeros_like(x), np.zeros_like(x)
    theta = np.arctan(dyc)
    upper = np.column_stack((x - yt * np.sin(theta), yc + yt * np.cos(theta)))
    lower = np.column_stack((x + yt * np.sin(theta), yc - yt * np.cos(theta)))
    # Trailing edge -> upper surface -> leading edge -> lower surface.
    local = np.vstack((upper[::-1], lower[1:-1]))
    local = (local - [0.5, 0.0]) * chord
    shape = Shape([_transform(local, center, -angle_of_attack)], "naca",
                  {"center": list(map(float, center)), "chord": chord,
                   "camber": camber, "camber_position": camber_position,
                   "thickness": thickness, "angle_of_attack": angle_of_attack},
                  corners=[np.array([0])])
    return shape


def union(shapes: list[Shape], resolution: float = 1e-3) -> Shape:
    """Union of shapes: contour of the minimum SDF on a fine grid.

    Corners of the parts and the new corners where boundaries intersect are
    detected from the turning angle of the resulting polylines.
    """
    lower = np.min([s.bounding_box[0] for s in shapes], axis=0) - 4 * resolution
    upper = np.max([s.bounding_box[1] for s in shapes], axis=0) + 4 * resolution
    nx, ny = np.ceil((upper - lower) / resolution).astype(int) + 1
    x, y = np.linspace(lower[0], upper[0], nx), np.linspace(lower[1], upper[1], ny)
    grid = np.column_stack([g.ravel() for g in np.meshgrid(x, y)])
    # The SDF only needs to resolve the grid spacing: coarsen the parts first.
    coarse = []
    for s in shapes:
        pieces = [resample(c, resolution, k) for c, k in zip(s.curves, s.corners)]
        coarse.append(Shape([p for p, _ in pieces], s.family, s.parameters,
                            [k for _, k in pieces]))
    sdf = np.min([signed_distance(s, grid) for s in coarse], axis=0).reshape(ny, nx)
    lines = contourpy.contour_generator(x, y, sdf).lines(0.0)
    curves = []
    for line in lines:
        curve = _counter_clockwise(line)
        # Contour vertices are irregular; resample before corner detection.
        curve, _ = resample(curve, resolution)
        if abs(polygon_area(curve)) > 10 * resolution ** 2:
            curves.append(curve)
    # Corners of the parts survive as vertices; mark vertices that are close
    # to a part corner, and intersections that turn sharply.
    corners = []
    # Part corners that stay exposed, i.e. do not lie inside another part.
    # The contour cuts sharp tips back by a few resolutions, so membership
    # is decided by the parts, not by the distance to the contour.
    exposed = []
    for k, part in enumerate(shapes):
        for i, c in enumerate(part.corners):
            for p in part.curves[i][c]:
                if all(signed_distance(other, p[None])[0] > -resolution
                       for j, other in enumerate(shapes) if j != k):
                    exposed.append(p)
    sharp = [set(_rounded_corners(curve).tolist()) for curve in curves]
    for p in exposed:
        # Each exposed corner belongs to the nearest curve; snap it to that
        # curve's nearest vertex (the cut-back tip; thin tips can be 2 cm off).
        distance = [np.linalg.norm(curve - p, axis=1) for curve in curves]
        k = int(np.argmin([d.min() for d in distance]))
        sharp[k].add(int(np.argmin(distance[k])))
    for curve, candidates in zip(curves, sharp):
        corners.append(_thin_corners(curve, np.array(sorted(candidates), dtype=int),
                                     4 * resolution))
    return Shape(curves, "union",
                 {"parts": [{"family": s.family, "parameters": s.parameters}
                            for s in shapes]},
                 corners=corners)


def _rounded_corners(curve: np.ndarray, angle: float = CORNER_ANGLE) -> np.ndarray:
    """Union junctions that the contouring has rounded over a few vertices.

    Local maxima of the concave (clockwise, for a counter-clockwise curve)
    turning angle summed over three consecutive vertices. A union only
    creates concave corners; convex turns this sharp on a 1 mm contour are
    tight smooth bends such as leading edges, and the parts' own convex
    corners are added separately.
    """
    incoming = curve - np.roll(curve, 1, axis=0)
    outgoing = np.roll(curve, -1, axis=0) - curve
    cross = incoming[:, 0] * outgoing[:, 1] - incoming[:, 1] * outgoing[:, 0]
    turn = np.maximum(-np.arctan2(cross, np.sum(incoming * outgoing, axis=1)), 0.0)
    window = np.roll(turn, 1) + turn + np.roll(turn, -1)
    peak = (window >= np.roll(window, 1)) & (window > np.roll(window, -1))
    return np.flatnonzero(peak & (window > angle))


def _smooth(curve: np.ndarray, width: int) -> np.ndarray:
    """Moving average over 2 * width + 1 vertices (closed curve)."""
    kernel = np.ones(2 * width + 1) / (2 * width + 1)
    padded = np.vstack((curve[-width:], curve, curve[:width]))
    return np.column_stack([np.convolve(padded[:, i], kernel, mode="valid")
                            for i in range(2)])


def _thin_corners(curve, corners, distance):
    """Merge corner candidates closer than ``distance`` (keep the sharpest)."""
    if len(corners) < 2:
        return corners
    angles = turning_angles(_smooth(curve, 3))
    kept = []
    for c in corners[np.argsort(-angles[corners])]:
        if all(np.linalg.norm(curve[c] - curve[k]) > distance for k in kept):
            kept.append(c)
    return np.array(sorted(kept), dtype=int)


# ------------------------------------------------------- random sampling
def random_superellipse(rng, box: DesignBox, center=None) -> Shape:
    size = rng.uniform(0.025, 0.08)
    aspect = rng.uniform(0.3, 1.0)
    return superellipse(_center(rng, box) if center is None else center,
                        size, size * aspect, rng.uniform(2.0, 5.0),
                        rng.uniform(0, np.pi))


def random_fourier(rng, box: DesignBox, center=None, modes: int = 5) -> Shape:
    k = np.arange(2, 2 + modes)
    scale = 0.25 / k ** 1.5
    while True:
        c, s = rng.normal(0, scale), rng.normal(0, scale)
        try:
            return fourier(_center(rng, box) if center is None else center,
                           rng.uniform(0.03, 0.07), c, s, rng.uniform(0, 2 * np.pi))
        except ValueError:
            continue


def random_naca(rng, box: DesignBox, center=None,
                rules: ShapeRules = ShapeRules()) -> Shape:
    camber = rng.choice([0.0, rng.uniform(0.01, 0.06)])
    chord = rng.uniform(0.12, 0.3)
    # Thickness ratio such that the maximum thickness and the leading-edge
    # radius (1.1019 t^2 c) satisfy the rules.
    t_min = max(0.08, 1.5 * rules.min_feature / chord,
                np.sqrt(1.5 * rules.min_radius / (1.1019 * chord)))
    return naca(_center(rng, box) if center is None else center,
                chord, camber, rng.uniform(0.3, 0.6),
                rng.uniform(t_min, max(t_min, 0.24)),
                np.deg2rad(rng.uniform(-15, 15)))


def random_union(rng, box: DesignBox) -> Shape:
    parts = int(rng.integers(2, 4))
    first = _center(rng, box)
    shapes = []
    for _ in range(parts):
        offset = rng.normal(0, [0.05, 0.035])
        family = rng.choice(["superellipse", "fourier", "naca"], p=[0.4, 0.4, 0.2])
        shapes.append(PRIMITIVES[family](rng, box, center=first + offset))
    return union(shapes)


def _center(rng, box: DesignBox) -> np.ndarray:
    margin = 0.25 * box.size
    return rng.uniform([box.x_min, box.y_min] + margin,
                       [box.x_max, box.y_max] - margin)


PRIMITIVES = {"superellipse": random_superellipse, "fourier": random_fourier,
              "naca": random_naca}
FAMILIES = {**PRIMITIVES, "union": random_union}


def random_shape(rng, box: DesignBox = DesignBox(),
                 rules: ShapeRules = ShapeRules(), family: str | None = None,
                 max_tries: int = 100) -> Shape:
    """Draw shapes from ``family`` (or a random family) until one is valid."""
    for _ in range(max_tries):
        name = family or str(rng.choice(list(FAMILIES)))
        shape = FAMILIES[name](rng, box)
        if not check_shape(shape, box, rules):
            return shape
    raise RuntimeError(f"No valid {family or 'random'} shape in {max_tries} tries")


# ------------------------------------------------------------ validation
def _segments_intersect(curve: np.ndarray) -> bool:
    """True if any two non-adjacent segments of a closed polyline intersect."""
    a, b = curve, np.roll(curve, -1, axis=0)
    n = len(a)

    def orient(p, q, r):
        return np.sign((q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1])
                       - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0]))
    i, j = np.triu_indices(n, k=2)
    keep = ~((i == 0) & (j == n - 1))
    i, j = i[keep], j[keep]
    d1, d2 = orient(a[i], b[i], a[j]), orient(a[i], b[i], b[j])
    d3, d4 = orient(a[j], b[j], a[i]), orient(a[j], b[j], b[i])
    return bool(np.any((d1 * d2 < 0) & (d3 * d4 < 0)))


def _local_thickness(curve: np.ndarray, corners: np.ndarray,
                     min_feature: float, exemption: float) -> float:
    """Smallest distance between boundary points that are far apart along
    the curve.

    Pairs on the two arms of the same sharp corner (both within
    ``exemption`` of it along the curve) are ignored: a trailing-edge wedge
    is thin by design. Pairs belonging to different corners, such as the two
    sides of a neck between union junctions, are still checked.
    """
    s = np.concatenate(([0.0], np.cumsum(_segment_lengths(curve))[:-1]))
    total = _segment_lengths(curve).sum()

    def periodic(d):
        d = np.abs(d)
        return np.minimum(d, total - d)

    far = periodic(s[:, None] - s[None, :]) > 2 * min_feature
    if len(corners):
        arm = periodic(s[:, None] - s[corners][None, :]) < exemption  # (n, corners)
        far &= ~(arm[:, None, :] & arm[None, :, :]).any(axis=2)
    if not far.any():
        return np.inf
    distance = np.linalg.norm(curve[:, None, :] - curve[None, :, :], axis=2)
    return float(distance[far].min())


def _curvature_radius(curve: np.ndarray, corners: np.ndarray) -> float:
    """Smallest radius of convex curvature away from corners (circumradius of
    three consecutive vertices). Concave regions, such as the junctions of a
    union, are not limited."""
    a, b, c = np.roll(curve, 1, axis=0), curve, np.roll(curve, -1, axis=0)
    signed = ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
              - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    radius = radius_of_curvature(curve)
    mask = signed > 0  # convex vertices of a counter-clockwise curve
    for k in corners:
        mask[(np.arange(-2, 3) + k) % len(curve)] = False
    return float(radius[mask].min()) if mask.any() else np.inf


def check_shape(shape: Shape, box: DesignBox = DesignBox(),
                rules: ShapeRules = ShapeRules()) -> list[str]:
    """Validity violations of ``shape`` (empty list: the shape is valid)."""
    issues = []
    lower, upper = shape.bounding_box
    if (lower < [box.x_min, box.y_min]).any() or (upper > [box.x_max, box.y_max]).any():
        issues.append("outside the design box")
    if not rules.min_area <= shape.area <= rules.max_area:
        issues.append(f"area {shape.area:.2e} outside "
                      f"[{rules.min_area:g}, {rules.max_area:g}]")
    for curve, corners in zip(shape.curves, shape.corners):
        coarse, coarse_corners = resample(curve, rules.min_feature / 4, corners)
        if _segments_intersect(coarse):
            issues.append("self-intersecting curve")
        if _local_thickness(coarse, coarse_corners, rules.min_feature,
                            rules.corner_exemption) < rules.min_feature:
            issues.append("feature thinner than min_feature")
        if _curvature_radius(curve, corners) < rules.min_radius:
            issues.append("radius of curvature below min_radius")
    for i in range(len(shape.curves)):
        for j in range(i + 1, len(shape.curves)):
            gap = _segment_distance(shape.curves[i], shape.curves[j],
                                    np.roll(shape.curves[j], -1, axis=0)).min()
            if gap < rules.min_gap:
                issues.append(f"gap {gap:.3g} between bodies below min_gap")
    # Holes (curves inside other curves) are not meaningful obstacles.
    for i, curve in enumerate(shape.curves):
        others = [c for j, c in enumerate(shape.curves) if j != i]
        if any(MplPath(o).contains_point(curve[0]) for o in others):
            issues.append("curve inside another curve (hole)")
            break
    return issues
