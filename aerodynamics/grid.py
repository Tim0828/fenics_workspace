"""Regular grid representation of a case for the network (plan §3).

The network works on a node-centred Cartesian grid covering the whole
channel; the first and last rows and columns lie on the walls, the inlet and
the outlet. Per case the grid carries

* the signed distance to the obstacle (positive in the fluid), computed
  exactly from the shape's polylines (or analytically for the DFG circle);
* the FEM velocity and pressure, nondimensionalised with the mean inflow
  speed (u / U, p / U^2) and evaluated exactly at the grid nodes. Nodes inside
  the obstacle get 0.

The fluid mask, the coordinate channels and the Reynolds-number channel are
cheap to derive and are built by the data loader, not stored.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from aerodynamics.geometry import ChannelGeometry
from aerodynamics.shapes import signed_distance
from aerodynamics.solver import ChannelFlow, PointEvaluator


@dataclass(frozen=True)
class Grid:
    """Node-centred grid of ``nx`` x ``ny`` nodes on [0, length] x [0, height].

    Arrays on the grid have shape ``(ny, nx)``: row ``j`` is ``y_j``, column
    ``i`` is ``x_i``.
    """

    nx: int = 1024
    ny: int = 192
    length: float = 2.2
    height: float = 0.41

    @classmethod
    def for_geometry(cls, geometry: ChannelGeometry, nx: int = 1024,
                     ny: int = 192) -> "Grid":
        return cls(nx, ny, geometry.length, geometry.height)

    @property
    def x(self) -> np.ndarray:
        return np.linspace(0.0, self.length, self.nx)

    @property
    def y(self) -> np.ndarray:
        return np.linspace(0.0, self.height, self.ny)

    @property
    def spacing(self) -> tuple[float, float]:
        return self.length / (self.nx - 1), self.height / (self.ny - 1)

    @property
    def shape(self) -> tuple[int, int]:
        return self.ny, self.nx

    def points(self) -> np.ndarray:
        """All nodes, ``(ny * nx, 2)``, in row-major order of ``(ny, nx)``."""
        xx, yy = np.meshgrid(self.x, self.y)
        return np.column_stack((xx.ravel(), yy.ravel()))

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


def obstacle_distance(geometry: ChannelGeometry, grid: Grid) -> np.ndarray:
    """Signed distance to the obstacle at the grid nodes, ``(ny, nx)``.

    Positive in the fluid, negative inside the obstacle. Without an obstacle
    the distance is +inf.
    """
    points = grid.points()
    if geometry.shape is not None:
        distance = signed_distance(geometry.shape, points)
    elif geometry.has_obstacle:
        distance = (np.hypot(points[:, 0] - geometry.obstacle_x,
                             points[:, 1] - geometry.obstacle_y)
                    - geometry.obstacle_radius)
    else:
        distance = np.full(len(points), np.inf)
    return distance.reshape(grid.shape)


def extract_fields(flow: ChannelFlow, grid: Grid,
                   distance: np.ndarray) -> dict[str, np.ndarray]:
    """Nondimensional FEM fields at the grid nodes.

    Returns ``velocity`` ``(2, ny, nx)`` scaled by the mean inflow speed and
    ``pressure`` ``(ny, nx)`` scaled by its square. Nodes with
    ``distance < 0`` (inside the obstacle) are set to 0. Fluid nodes that lie
    marginally outside the discrete domain (the mesh only approximates curved
    boundaries) are evaluated in the closest cell; a fluid node that cannot be
    evaluated at all is an error.
    """
    fluid = (distance >= 0).ravel()
    points = grid.points()[fluid]
    evaluate = PointEvaluator(flow.mesh, points)
    if not evaluate.found.all():
        missing = points[~evaluate.found]
        raise RuntimeError(f"{len(missing)} fluid grid nodes outside the mesh, "
                           f"e.g. {missing[0]}")
    speed = flow.reference_speed
    velocity = np.zeros((2, grid.ny * grid.nx))
    pressure = np.zeros(grid.ny * grid.nx)
    velocity[:, fluid] = evaluate(flow.velocity).T / speed
    pressure[fluid] = evaluate(flow.pressure)[:, 0] / speed ** 2
    return {"velocity": velocity.reshape(2, *grid.shape),
            "pressure": pressure.reshape(grid.shape)}
