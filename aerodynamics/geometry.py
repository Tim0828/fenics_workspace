"""Channel-with-obstacle geometry and Gmsh meshing.

Boundary markers come from Gmsh physical groups that are created together with
the geometry, so they are always consistent with the mesh (no coordinate
tolerance checks on facets).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass

import gmsh
import numpy as np
from dolfinx import io
from mpi4py import MPI

# Facet tags. Shared by the solver, the samplers and the tests.
INLET, OUTLET, WALLS, OBSTACLE = 1, 2, 3, 4
FACET_TAG_NAMES = {INLET: "inlet", OUTLET: "outlet", WALLS: "walls",
                   OBSTACLE: "obstacle"}
FLUID = 1


@dataclass(frozen=True)
class ChannelGeometry:
    """Rectangular channel [0, length] x [0, height] with a circular obstacle.

    ``obstacle_radius = 0`` gives an empty channel (used for Poiseuille tests).
    The defaults are the DFG / Schaefer-Turek (1996) benchmark geometry.
    """

    length: float = 2.2
    height: float = 0.41
    obstacle_x: float = 0.2
    obstacle_y: float = 0.2
    obstacle_radius: float = 0.05

    @property
    def diameter(self) -> float:
        return 2.0 * self.obstacle_radius

    @property
    def has_obstacle(self) -> bool:
        return self.obstacle_radius > 0

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class MeshSettings:
    """Mesh resolution. ``refinement`` scales every size by ``1/refinement``.

    At ``refinement=1`` the obstacle carries ``obstacle_facets`` facets. Sizes
    grow from the obstacle size to ``wake_size`` over ``transition_distance``
    and are held at ``wake_size`` in a box of length ``wake_length`` behind the
    obstacle. Elsewhere the size is ``far_size``.
    """

    refinement: float = 1.0
    obstacle_facets: int = 64
    wake_size: float = 0.02
    wake_length: float = 1.0
    transition_distance: float = 0.1
    far_size: float = 0.04
    geometry_order: int = 2

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


# Production setting (plan §1.1). At refinement 1 the DFG 2D-1 drag, lift and
# pressure difference are within 0.4 % of the reference values; see
# verification/CONVERGENCE.md.
PRODUCTION_MESH = MeshSettings(refinement=1.0)


def mesh_hash(geometry: ChannelGeometry, settings: MeshSettings) -> str:
    """Short hash identifying the mesh inputs (Gmsh is deterministic)."""
    payload = json.dumps(
        {"geometry": geometry.as_dict(), "mesh": settings.as_dict(),
         "gmsh": gmsh.__version__},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _classify_curves(geometry: ChannelGeometry) -> dict[int, list[int]]:
    """Assign every boundary curve of the CAD model to one facet tag."""
    curves = {tag: [] for tag in FACET_TAG_NAMES}
    tol = 1e-6 * max(geometry.length, geometry.height)
    for _, curve in gmsh.model.getEntities(1):
        x, y, _ = gmsh.model.occ.getCenterOfMass(1, curve)
        if np.isclose(x, 0.0, atol=tol):
            curves[INLET].append(curve)
        elif np.isclose(x, geometry.length, atol=tol):
            curves[OUTLET].append(curve)
        elif (np.isclose(y, 0.0, atol=tol)
              or np.isclose(y, geometry.height, atol=tol)):
            curves[WALLS].append(curve)
        else:
            curves[OBSTACLE].append(curve)
    expected = set(FACET_TAG_NAMES) - (
        set() if geometry.has_obstacle else {OBSTACLE}
    )
    missing = [FACET_TAG_NAMES[t] for t in expected if not curves[t]]
    if missing:
        raise RuntimeError(f"No boundary curves found for {missing}")
    if not geometry.has_obstacle and curves[OBSTACLE]:
        raise RuntimeError("Unexpected interior curves in an empty channel")
    return curves


def _add_size_fields(geometry: ChannelGeometry, settings: MeshSettings,
                     obstacle_curves: list[int]):
    scale = 1.0 / settings.refinement
    far = settings.far_size * scale
    wake = settings.wake_size * scale
    fields = []
    if geometry.has_obstacle:
        h_obstacle = (2 * np.pi * geometry.obstacle_radius
                      / settings.obstacle_facets) * scale
        distance = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(distance, "CurvesList",
                                         obstacle_curves)
        gmsh.model.mesh.field.setNumber(distance, "Sampling", 400)
        near = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(near, "InField", distance)
        gmsh.model.mesh.field.setNumber(near, "SizeMin", h_obstacle)
        gmsh.model.mesh.field.setNumber(near, "SizeMax", far)
        gmsh.model.mesh.field.setNumber(near, "DistMin", 0.0)
        gmsh.model.mesh.field.setNumber(near, "DistMax",
                                        settings.transition_distance)
        fields.append(near)

        r = geometry.obstacle_radius
        box = gmsh.model.mesh.field.add("Box")
        gmsh.model.mesh.field.setNumber(box, "VIn", wake)
        gmsh.model.mesh.field.setNumber(box, "VOut", far)
        gmsh.model.mesh.field.setNumber(box, "XMin", geometry.obstacle_x - 2 * r)
        gmsh.model.mesh.field.setNumber(
            box, "XMax",
            min(geometry.obstacle_x + settings.wake_length, geometry.length),
        )
        gmsh.model.mesh.field.setNumber(box, "YMin", geometry.obstacle_y - 3 * r)
        gmsh.model.mesh.field.setNumber(box, "YMax", geometry.obstacle_y + 3 * r)
        gmsh.model.mesh.field.setNumber(box, "Thickness",
                                        settings.transition_distance)
        fields.append(box)
    else:
        constant = gmsh.model.mesh.field.add("MathEval")
        gmsh.model.mesh.field.setString(constant, "F", str(far))
        fields.append(constant)

    minimum = gmsh.model.mesh.field.add("Min")
    gmsh.model.mesh.field.setNumbers(minimum, "FieldsList", fields)
    gmsh.model.mesh.field.setAsBackgroundMesh(minimum)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)


def build_mesh(geometry: ChannelGeometry = ChannelGeometry(),
               settings: MeshSettings = MeshSettings(),
               comm: MPI.Comm = MPI.COMM_WORLD, verbose: bool = False):
    """Mesh the channel and return ``(mesh, cell_tags, facet_tags)``.

    With ``geometry_order=2`` the obstacle is represented by curved (quadratic)
    facets whose midside nodes lie on the exact circle.
    """
    model_rank = 0
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", int(verbose))
    try:
        if comm.rank == model_rank:
            gmsh.model.add("channel")
            channel = gmsh.model.occ.addRectangle(0, 0, 0, geometry.length,
                                                  geometry.height)
            if geometry.has_obstacle:
                r = geometry.obstacle_radius
                if not (r < geometry.obstacle_x < geometry.length - r
                        and r < geometry.obstacle_y < geometry.height - r):
                    raise ValueError("The obstacle must lie inside the channel")
                obstacle = gmsh.model.occ.addDisk(
                    geometry.obstacle_x, geometry.obstacle_y, 0, r, r)
                gmsh.model.occ.cut([(2, channel)], [(2, obstacle)])
            gmsh.model.occ.synchronize()

            curves = _classify_curves(geometry)
            surfaces = [tag for _, tag in gmsh.model.getEntities(2)]
            gmsh.model.addPhysicalGroup(2, surfaces, FLUID, name="fluid")
            for tag, name in FACET_TAG_NAMES.items():
                if curves[tag]:
                    gmsh.model.addPhysicalGroup(1, curves[tag], tag, name=name)

            _add_size_fields(geometry, settings, curves[OBSTACLE])
            gmsh.model.mesh.generate(2)
            gmsh.model.mesh.setOrder(settings.geometry_order)
        mesh_data = io.gmsh.model_to_mesh(gmsh.model, comm, model_rank, gdim=2)
    finally:
        gmsh.finalize()
    return mesh_data.mesh, mesh_data.cell_tags, mesh_data.facet_tags
