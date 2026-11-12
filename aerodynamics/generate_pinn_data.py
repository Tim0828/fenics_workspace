"""Generate FEM reference data for aerodynamic PINNs.

One compressed ``.npz`` archive is written per (obstacle radius, inflow speed)
case. The flow regime follows from the Reynolds number: steady below
``--critical-re``, transient (smoothly ramped inflow) otherwise. All arrays
are in the dimensional units of the DFG benchmark; the nondimensional scales
are stored in the metadata. See README.md for the archive contents.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import subprocess
from pathlib import Path

import numpy as np
import ufl
from basix.ufl import element
from dolfinx import fem
from mpi4py import MPI

from aerodynamics.geometry import (FACET_TAG_NAMES, INLET, OBSTACLE, OUTLET,
                                   WALLS, PRODUCTION_MESH, ChannelGeometry,
                                   MeshSettings, build_mesh, mesh_hash)
from aerodynamics.solver import (MUMPS, ChannelFlow, PointEvaluator,
                                 parabolic_profile, sine_ramp)

SCHEMA_VERSION = 2
# Archive contents: key -> (shape, dtype kind, units, description). Shape
# symbols: T snapshots, N field points, B boundary samples, S obstacle
# samples, F force samples, C collocation points. Keys marked transient-only
# are absent for steady cases. Steady cases have T = F = 1 and time 0.
SCHEMA = {
    "coordinates": (("N", 2), "f", "length", "field points (velocity nodes)"),
    "snapshot_times": (("T",), "f", "time", "times of all snapshot arrays"),
    "inflow_speed": (("T",), "f", "velocity", "mean inflow speed at snapshot"),
    "velocity": (("T", "N", 2), "f", "velocity", ""),
    "pressure": (("T", "N"), "f", "pressure", "kinematic, outlet gauge"),
    "velocity_gradient": (("T", "N", 2, 2), "f", "1/time",
                          "[..., i, j] = du_i/dx_j, continuous L2 projection"),
    "vorticity": (("T", "N"), "f", "1/time", "du_y/dx - du_x/dy"),
    "boundary_coordinates": (("B", 2), "f", "length", "on the exact geometry"),
    "boundary_normals": (("B", 2), "f", "-", "outward from the fluid"),
    "boundary_labels": (("B",), "i", "-", "1 inlet, 2 outlet, 3 walls, 4 obstacle"),
    "boundary_velocity": (("T", "B", 2), "f", "velocity",
                          "Dirichlet target; NaN on the outlet"),
    "boundary_traction": (("B", 2), "f", "pressure",
                          "outlet target (-p I + nu grad u) n = 0"),
    "boundary_velocity_fem": (("T", "B", 2), "f", "velocity", "FEM value"),
    "boundary_pressure": (("T", "B"), "f", "pressure", "FEM value"),
    "surface_angles": (("S",), "f", "rad", "0 at the front stagnation point"),
    "surface_coordinates": (("S", 2), "f", "length", "exact circle"),
    "surface_pressure": (("T", "S"), "f", "pressure", "FEM value"),
    "reference_pressure": (("T",), "f", "pressure", "p_inf for C_p"),
    "surface_pressure_coefficient": (("T", "S"), "f", "-",
                                     "(p - p_inf) / (U^2 / 2)"),
    "force_time": (("F",), "f", "time", "times of the force history"),
    **{name: (("F",), "f", "-", "force coefficient") for name in (
        "drag", "lift", "drag_pressure", "drag_viscous", "lift_pressure",
        "lift_viscous", "drag_surface", "lift_surface")},
    "collocation_points": (("C", "d"), "f", "length, time",
                           "uniform in the fluid; d = 2 (steady) or 3 (x, y, t)"),
    "initial_velocity": (("N", 2), "f", "velocity", "transient only, t = 0"),
    "initial_pressure": (("N",), "f", "pressure", "transient only, t = 0"),
    "metadata": ((), "U", "-", "JSON: parameters, scales, mesh, provenance"),
}
TRANSIENT_ONLY = ("initial_velocity", "initial_pressure")
# Shedding onset of the DFG cylinder in this channel (plan §1.2), extrapolated
# to dt -> 0: 49.0 for a second-order time error, 49.3 for first order; the
# mesh changes it by < 0.1. See verification/onset/ONSET.md.
CRITICAL_RE = 49.0
PRESSURE_REFERENCE = "pressure at the inlet centreline (0, H/2), same time"


def reynolds_number(geometry: ChannelGeometry, speed: float, viscosity: float):
    return speed * geometry.reference_length / viscosity


def field_points(flow: ChannelFlow) -> np.ndarray:
    """Coordinates of all velocity nodes (vertices and edge midpoints)."""
    V = flow.V
    local = V.tabulate_dof_coordinates()[:V.dofmap.index_map.size_local, :2]
    return np.concatenate(flow.mesh.comm.allgather(local))


def boundary_samples(geometry: ChannelGeometry, count: int):
    """Points on the exact boundary, with outward normals and type labels.

    ``count`` points per boundary type; walls are split evenly between the
    bottom and top wall. Endpoints (corners) are excluded.
    """
    L, H = geometry.length, geometry.height
    s = (np.arange(count) + 0.5) / count
    half = (np.arange(count // 2) + 0.5) / (count // 2)
    parts = [
        (INLET, np.column_stack((np.zeros(count), H * s)), (-1.0, 0.0)),
        (OUTLET, np.column_stack((np.full(count, L), H * s)), (1.0, 0.0)),
        (WALLS, np.column_stack((L * half, np.zeros_like(half))), (0.0, -1.0)),
        (WALLS, np.column_stack((L * half, np.full_like(half, H))), (0.0, 1.0)),
    ]
    points = [p for _, p, _ in parts]
    normals = [np.tile(n, (len(p), 1)) for _, p, n in parts]
    labels = [np.full(len(p), tag, dtype=np.int32) for tag, p, _ in parts]
    if geometry.has_obstacle:
        theta = obstacle_angles(count)
        direction = np.column_stack((np.cos(theta), np.sin(theta)))
        points.append(np.array([geometry.obstacle_x, geometry.obstacle_y])
                      + geometry.obstacle_radius * direction)
        normals.append(-direction)  # outward from the fluid, into the obstacle
        labels.append(np.full(count, OBSTACLE, dtype=np.int32))
    return np.concatenate(points), np.concatenate(normals), np.concatenate(labels)


def obstacle_angles(count: int) -> np.ndarray:
    """Angles measured from the front stagnation point (theta = 0 at x - r)."""
    return np.pi + 2 * np.pi * np.arange(count) / count


def collocation_points(geometry: ChannelGeometry, count: int, seed: int,
                       final_time: float | None):
    """Uniform points in the exact fluid domain, with a time column if
    ``final_time`` is given."""
    rng = np.random.default_rng(seed)
    accepted = np.empty((0, 2))
    while len(accepted) < count:
        candidates = rng.uniform((0.0, 0.0), (geometry.length, geometry.height),
                                 size=(2 * count, 2))
        distance = np.hypot(candidates[:, 0] - geometry.obstacle_x,
                            candidates[:, 1] - geometry.obstacle_y)
        accepted = np.vstack((accepted,
                              candidates[distance > geometry.obstacle_radius]))
    accepted = accepted[:count]
    if final_time is None:
        return accepted
    return np.column_stack((accepted, rng.uniform(0.0, final_time, count)))


def _provenance() -> dict:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            cwd=Path(__file__).parent, check=True).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True,
            cwd=Path(__file__).parent, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    versions = {}
    for package in ("fenics-dolfinx", "fenics-basix", "fenics-ufl", "numpy",
                    "gmsh"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    import dolfinx
    versions["dolfinx"] = dolfinx.__version__
    return {"git_commit": commit, "git_dirty": dirty, "versions": versions}


class Recorder:
    """Collects point-evaluated snapshots of the current FE state."""

    def __init__(self, flow: ChannelFlow, points, boundary_points,
                 obstacle_points, reference_point):
        self.flow = flow
        self.fields = PointEvaluator(flow.mesh, points)
        self.boundary = PointEvaluator(flow.mesh, boundary_points)
        self.obstacle = PointEvaluator(flow.mesh, obstacle_points)
        self.reference = PointEvaluator(flow.mesh, [reference_point])
        # grad(u) is discontinuous at the nodes, so its nodal values would
        # depend on the evaluating cell. Use the continuous L2 projection.
        gradient_space = fem.functionspace(flow.mesh, element(
            "Lagrange", flow.mesh.basix_cell(), flow.V.ufl_element().degree,
            shape=(2, 2)))
        self.gradient = fem.Function(gradient_space)
        g, w = ufl.TrialFunction(gradient_space), ufl.TestFunction(gradient_space)
        self.projection = fem.petsc.LinearProblem(
            ufl.inner(g, w) * flow.dx,
            ufl.inner(ufl.grad(flow.velocity), w) * flow.dx,
            u=self.gradient, petsc_options_prefix="gradient_projection_",
            petsc_options=MUMPS)
        self.data = {k: [] for k in (
            "snapshot_times", "velocity", "pressure", "velocity_gradient",
            "boundary_velocity_fem", "boundary_pressure", "surface_pressure",
            "reference_pressure", "inflow_speed")}

    def __call__(self):
        flow = self.flow
        self.projection.solve()
        ChannelFlow._check(self.projection.solver, "Gradient projection")
        d = self.data
        d["snapshot_times"].append(flow.time)
        d["inflow_speed"].append(flow.inflow_speed)
        d["velocity"].append(self.fields(flow.velocity))
        d["pressure"].append(self.fields(flow.pressure)[:, 0])
        d["velocity_gradient"].append(
            self.fields(self.gradient).reshape(-1, 2, 2))
        d["boundary_velocity_fem"].append(self.boundary(flow.velocity))
        d["boundary_pressure"].append(self.boundary(flow.pressure)[:, 0])
        d["surface_pressure"].append(self.obstacle(flow.pressure)[:, 0])
        d["reference_pressure"].append(self.reference(flow.pressure)[0, 0])

    def arrays(self) -> dict:
        return {k: np.asarray(v) for k, v in self.data.items()}


def solve_case(geometry: ChannelGeometry, mesh_settings: MeshSettings,
               params: dict, output_path: Path):
    """Solve one case and write the archive (rank 0 only)."""
    mesh, _, facet_tags = build_mesh(geometry, mesh_settings)
    speed = params["inflow_speed"]
    flow = ChannelFlow(mesh, facet_tags, geometry, params["viscosity"], speed,
                       degree=params["polynomial_degree"])

    points = field_points(flow)
    b_points, b_normals, b_labels = boundary_samples(
        geometry, params["boundary_points"])
    theta = obstacle_angles(params["boundary_points"])
    obstacle_points = b_points[b_labels == OBSTACLE]
    recorder = Recorder(flow, points, b_points, obstacle_points,
                        (0.0, geometry.height / 2))

    force_names = ("drag", "lift", "drag_pressure", "drag_viscous",
                   "lift_pressure", "lift_viscous", "drag_surface",
                   "lift_surface")
    forces = {k: [] for k in force_names}
    force_time = []

    def record_forces():
        f = flow.forces()
        force_time.append(flow.time)
        # Totals are the volume (reaction) integrals, the accurate values;
        # the surface integrals give the pressure / viscous split.
        values = dict(drag=f.drag_volume, lift=f.lift_volume,
                      drag_pressure=f.drag_pressure,
                      drag_viscous=f.drag_viscous,
                      lift_pressure=f.lift_pressure,
                      lift_viscous=f.lift_viscous,
                      drag_surface=f.drag, lift_surface=f.lift)
        for k in force_names:
            forces[k].append(values[k])

    if params["mode"] == "steady":
        params["solver"] = flow.solve_steady(speed)
        recorder()
        record_forces()
    else:
        dt = params["dt"]
        steps = int(round(params["final_time"] / dt))
        if not np.isclose(steps * dt, params["final_time"]):
            raise ValueError("final_time must be a multiple of dt")
        record_start = int(round(params["record_start"] / dt))
        flow.start_transient()
        recorder()  # initial condition, t = 0
        for step in range(1, steps + 1):
            flow.step(dt, sine_ramp(params["ramp_time"]))
            flow.time = step * dt  # avoid round-off drift
            record_forces()
            if (step >= record_start and (step - record_start)
                    % params["save_every"] == 0) or step == steps:
                recorder()

    if mesh.comm.rank != 0:
        return
    data = recorder.arrays()
    is_dirichlet = b_labels != OUTLET
    boundary_velocity = np.full((len(data["snapshot_times"]), len(b_points), 2),
                                np.nan)
    for i, u in enumerate(data["inflow_speed"]):
        target = np.zeros((len(b_points), 2))
        inlet = b_labels == INLET
        target[inlet] = parabolic_profile(b_points[inlet].T, geometry, u).T
        boundary_velocity[i, is_dirichlet] = target[is_dirichlet]

    dynamic_pressure = 0.5 * speed ** 2
    gradients = data["velocity_gradient"]
    initial = {}
    if params["mode"] == "transient":
        initial = {"initial_velocity": data["velocity"][0],
                   "initial_pressure": data["pressure"][0]}

    metadata = {
        "schema_version": SCHEMA_VERSION,
        "parameters": params,
        "geometry": geometry.as_dict(),
        "mesh": {**mesh_settings.as_dict(), "hash": mesh_hash(geometry, mesh_settings),
                 "cells": mesh.topology.index_map(2).size_global},
        "reynolds_number": reynolds_number(geometry, speed, params["viscosity"]),
        "scales": {"length": geometry.reference_length, "velocity": speed,
                   "time": geometry.reference_length / speed,
                   "pressure": speed ** 2},
        "units": "dimensional (DFG benchmark units); pressure is kinematic p/rho",
        "outlet_condition": "do-nothing: (-p I + nu grad(u)) n = 0",
        "pressure_reference": PRESSURE_REFERENCE,
        "force_coefficients": "C = 2 F / (U_mean^2 L_ref); totals from the volume "
                              "(reaction) integral",
        "boundary_labels": FACET_TAG_NAMES,
        **_provenance(),
    }
    np.savez_compressed(
        output_path,
        coordinates=points,
        snapshot_times=data["snapshot_times"],
        inflow_speed=data["inflow_speed"],
        velocity=data["velocity"],
        pressure=data["pressure"],
        velocity_gradient=gradients,
        vorticity=gradients[..., 1, 0] - gradients[..., 0, 1],
        boundary_coordinates=b_points,
        boundary_normals=b_normals,
        boundary_labels=b_labels,
        boundary_velocity=boundary_velocity,
        boundary_traction=np.zeros((len(b_points), 2)),
        boundary_velocity_fem=data["boundary_velocity_fem"],
        boundary_pressure=data["boundary_pressure"],
        surface_angles=theta,
        surface_coordinates=obstacle_points,
        surface_pressure=data["surface_pressure"],
        reference_pressure=data["reference_pressure"],
        surface_pressure_coefficient=(
            data["surface_pressure"] - data["reference_pressure"][:, None])
        / dynamic_pressure,
        force_time=np.asarray(force_time),
        **{k: np.asarray(v) for k, v in forces.items()},
        collocation_points=collocation_points(
            geometry, params["collocation_points"], params["seed"],
            params["final_time"] if params["mode"] == "transient" else None),
        **initial,
        metadata=np.asarray(json.dumps(metadata)),
    )


def choose_mode(requested: str, reynolds: float, critical: float) -> str:
    regime = "steady" if reynolds < critical else "transient"
    if requested == "auto":
        return regime
    if requested == "steady" and regime == "transient":
        raise ValueError(
            f"Re = {reynolds:g} >= {critical:g}: a steady solution is unstable "
            "there. Use --mode transient (or auto).")
    return requested


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("aero_data"))
    parser.add_argument("--refinement", type=float,
                        default=PRODUCTION_MESH.refinement,
                        help="mesh refinement level (see MeshSettings)")
    parser.add_argument("--obstacle-radius", type=float, nargs="+",
                        default=[0.05])
    parser.add_argument("--inflow-speed", type=float, nargs="+", default=[1.0],
                        help="mean inflow speed")
    parser.add_argument("--viscosity", type=float, default=0.001)
    parser.add_argument("--mode", choices=("auto", "steady", "transient"),
                        default="auto")
    parser.add_argument("--critical-re", type=float, default=CRITICAL_RE,
                        help="steady below, transient at or above")
    parser.add_argument("--final-time", type=float, default=12.0)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--ramp-time", type=float, default=1.0)
    parser.add_argument("--record-start", type=float, default=8.0,
                        help="first time at which snapshots are stored")
    parser.add_argument("--save-every", type=int, default=3)
    parser.add_argument("--boundary-points", type=int, default=128)
    parser.add_argument("--collocation-points", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--polynomial-degree", type=int, default=2)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    mesh_settings = MeshSettings(refinement=args.refinement)
    cases = [(r, u) for r in args.obstacle_radius for u in args.inflow_speed]
    for case_id, (radius, speed) in enumerate(cases):
        geometry = ChannelGeometry(obstacle_radius=radius)
        reynolds = reynolds_number(geometry, speed, args.viscosity)
        params = {
            "obstacle_radius": radius, "inflow_speed": speed,
            "viscosity": args.viscosity, "reynolds_number": reynolds,
            "mode": choose_mode(args.mode, reynolds, args.critical_re),
            "critical_re": args.critical_re,
            "dt": args.dt, "final_time": args.final_time,
            "ramp_time": args.ramp_time, "record_start": args.record_start,
            "save_every": args.save_every,
            "boundary_points": args.boundary_points,
            "collocation_points": args.collocation_points, "seed": args.seed,
            "polynomial_degree": args.polynomial_degree,
        }
        output = args.output / f"case_{case_id:04d}.npz"
        solve_case(geometry, mesh_settings, params, output)
        if MPI.COMM_WORLD.rank == 0:
            print(f"Wrote {output} (Re = {reynolds:g}, {params['mode']})",
                  flush=True)


if __name__ == "__main__":
    main()
