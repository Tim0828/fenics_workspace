"""Channel-with-obstacle geometry and Gmsh meshing.

The obstacle is either the DFG circle (built as an exact OCC disk) or an
arbitrary ``shapes.Shape``: one or more closed curves, each meshed as
interpolating splines that are split at the shape's sharp corners.

Boundary markers come from Gmsh physical groups that are created together with
the geometry, so they are always consistent with the mesh (no coordinate
tolerance checks on facets).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field

import gmsh
import numpy as np
import ufl
from dolfinx import fem, io
from mpi4py import MPI

from aerodynamics.shapes import Shape, resample_adaptive

# Facet tags. Shared by the solver, the samplers and the tests.
INLET, OUTLET, WALLS, OBSTACLE = 1, 2, 3, 4
FACET_TAG_NAMES = {INLET: "inlet", OUTLET: "outlet", WALLS: "walls",
                   OBSTACLE: "obstacle"}
FLUID = 1


@dataclass(frozen=True)
class ChannelGeometry:
    """Rectangular channel [0, length] x [0, height] with an obstacle.

    The obstacle is ``shape`` if given, otherwise the circle
    ``(obstacle_x, obstacle_y, obstacle_radius)``. ``obstacle_radius = 0`` and
    no shape gives an empty channel (used for Poiseuille tests). The defaults
    are the DFG / Schaefer-Turek (1996) benchmark geometry.
    """

    length: float = 2.2
    height: float = 0.41
    obstacle_x: float = 0.2
    obstacle_y: float = 0.2
    obstacle_radius: float = 0.05
    # Fixed length for Re and the force coefficients, independent of the
    # obstacle so that they stay comparable while the shape changes. It equals
    # the DFG cylinder diameter.
    reference_length: float = 0.1
    shape: Shape | None = field(default=None, compare=False)

    @property
    def diameter(self) -> float:
        """Diameter of the circular obstacle (not defined for a shape)."""
        if self.shape is not None:
            raise ValueError("A shape has no diameter; use reference_length")
        return 2.0 * self.obstacle_radius

    @property
    def has_obstacle(self) -> bool:
        return self.shape is not None or self.obstacle_radius > 0

    @property
    def obstacle_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Lower-left and upper-right corner of the obstacle bounding box."""
        if self.shape is not None:
            return self.shape.bounding_box
        center = np.array([self.obstacle_x, self.obstacle_y])
        return center - self.obstacle_radius, center + self.obstacle_radius

    def as_dict(self) -> dict:
        data = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)
                if f.name != "shape"}
        if self.shape is not None:
            data["shape"] = self.shape.to_dict()
        return data


@dataclass(frozen=True)
class MeshSettings:
    """Mesh resolution. ``refinement`` scales every size by ``1/refinement``.

    At ``refinement=1`` the DFG circle carries ``obstacle_facets`` facets; a
    general shape gets the same facet size, ``pi * 0.1 / obstacle_facets``,
    refined further where its radius of curvature is small. Sizes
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


# Shapes are meshed with the obstacle facet size of the DFG circle (r = 0.05).
SHAPE_SIZE_RADIUS = 0.05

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
        elif ((np.isclose(y, 0.0, atol=tol)
               or np.isclose(y, geometry.height, atol=tol))
              and gmsh.model.occ.getMass(1, curve) > 0.5 * geometry.length):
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
        # The circle keeps its original definition so that the verified DFG
        # meshes do not change; shapes use the facet size of the DFG circle.
        radius = (geometry.obstacle_radius if geometry.shape is None
                  else SHAPE_SIZE_RADIUS)
        h_obstacle = (2 * np.pi * radius / settings.obstacle_facets) * scale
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

        # Wake box: x in [x_c - 2r, x_c + wake_length], |y - y_c| <= 3r for the
        # circle (kept literally, so the verified meshes stay identical), and
        # the same margins around the bounding box of a shape.
        if geometry.shape is None:
            r, x_c, y_c = (geometry.obstacle_radius, geometry.obstacle_x,
                           geometry.obstacle_y)
            bounds = (x_c - 2 * r, x_c + settings.wake_length,
                      y_c - 3 * r, y_c + 3 * r)
        else:
            lower, upper = geometry.obstacle_bounds
            r = SHAPE_SIZE_RADIUS
            bounds = (lower[0] - r, 0.5 * (lower[0] + upper[0]) + settings.wake_length,
                      lower[1] - 2 * r, upper[1] + 2 * r)
        box = gmsh.model.mesh.field.add("Box")
        gmsh.model.mesh.field.setNumber(box, "VIn", wake)
        gmsh.model.mesh.field.setNumber(box, "VOut", far)
        gmsh.model.mesh.field.setNumber(box, "XMin", bounds[0])
        gmsh.model.mesh.field.setNumber(box, "XMax", min(bounds[1], geometry.length))
        gmsh.model.mesh.field.setNumber(box, "YMin", bounds[2])
        gmsh.model.mesh.field.setNumber(box, "YMax", bounds[3])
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
    if geometry.shape is None:
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    else:
        # Resolve small radii of curvature (leading edges) with the same
        # number of facets per full turn as the DFG circle.
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature",
                              settings.obstacle_facets)
        # Union junctions are contour-rounded over ~1 mm; the floor must let
        # curvature sizing resolve that bend, or the curved boundary edge
        # folds its cell (h / 10 did for 1 of 60 random unions).
        gmsh.option.setNumber("Mesh.MeshSizeMin", h_obstacle / 20)


def _add_shape(shape: Shape, spacing: float) -> list[tuple[int, int]]:
    """Add the shape's curves to the OCC model; return their surfaces.

    Each closed curve becomes interpolating splines through points about
    ``spacing`` apart (one periodic spline if there are no sharp corners).
    At a corner the spline would overshoot the tip, and curvature-based
    sizing would then create a folded sliver cell; so the first and last
    segment of every piece between corners is a straight line.
    """
    surfaces = []
    for curve, corners in zip(shape.curves, shape.corners):
        points, corners = resample_adaptive(curve, spacing, corners)
        tags = [gmsh.model.occ.addPoint(x, y, 0.0) for x, y in points]
        if len(corners) == 0:
            splines = [gmsh.model.occ.addSpline(tags + [tags[0]])]
        else:
            splines = []
            for k, start in enumerate(corners):
                end = corners[(k + 1) % len(corners)]
                stop = end if end > start else end + len(tags)
                piece = [tags[i % len(tags)] for i in range(start, stop + 1)]
                if len(piece) < 5:
                    splines += [gmsh.model.occ.addLine(a, b)
                                for a, b in zip(piece[:-1], piece[1:])]
                    continue
                splines.append(gmsh.model.occ.addLine(piece[0], piece[1]))
                splines.append(gmsh.model.occ.addSpline(piece[1:-1]))
                splines.append(gmsh.model.occ.addLine(piece[-2], piece[-1]))
        loop = gmsh.model.occ.addCurveLoop(splines)
        surfaces.append((2, gmsh.model.occ.addPlaneSurface([loop])))
    return surfaces


def min_jacobian_determinant(mesh, order: int = 6) -> float:
    """Smallest sampled Jacobian determinant of the cell maps (all ranks).

    For P2 cells the determinant is a quadratic polynomial whose minimum can
    lie between nodes, so it is sampled on a lattice of ``order + 1`` points
    per edge (28 points for ``order = 6``). This is a guard, not a proof: a
    value <= 0 means an inverted cell.
    """
    reference = np.array([[i / order, j / order] for j in range(order + 1)
                          for i in range(order + 1 - j)])
    expression = fem.Expression(ufl.JacobianDeterminant(mesh), reference)
    cells = np.arange(mesh.topology.index_map(2).size_local, dtype=np.int32)
    local = expression.eval(mesh, cells).min() if len(cells) else np.inf
    return mesh.comm.allreduce(float(local), op=MPI.MIN)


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
                lower, upper = geometry.obstacle_bounds
                if (lower <= 0).any() or (upper >= [geometry.length,
                                                   geometry.height]).any():
                    raise ValueError("The obstacle must lie inside the channel")
                if geometry.shape is None:
                    r = geometry.obstacle_radius
                    obstacles = [(2, gmsh.model.occ.addDisk(
                        geometry.obstacle_x, geometry.obstacle_y, 0, r, r))]
                else:
                    spacing = (2 * np.pi * SHAPE_SIZE_RADIUS
                               / settings.obstacle_facets / settings.refinement)
                    obstacles = _add_shape(geometry.shape, 2 * spacing)
                gmsh.model.occ.cut([(2, channel)], obstacles)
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
    # An inverted (folded) curved cell breaks the discrete mass balance.
    if (det := min_jacobian_determinant(mesh_data.mesh)) <= 0:
        raise RuntimeError(f"Mesh has inverted cells (min det J = {det:.2e})")
    return mesh_data.mesh, mesh_data.cell_tags, mesh_data.facet_tags
