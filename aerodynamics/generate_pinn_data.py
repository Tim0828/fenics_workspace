"""Generate aerodynamic data for physics-informed neural networks.

The default case is a channel with a parameterized circular obstacle.  A Gmsh
mesh can be supplied instead with ``--mesh``.  Each parameter case is written
to a separate compressed NumPy archive containing field snapshots and
randomly sampled collocation points.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gmsh
import numpy as np
from basix.ufl import element, mixed_element
from dolfinx import fem, io
from dolfinx.plot import vtk_mesh
from dolfinx.mesh import locate_entities_boundary
from mpi4py import MPI
from petsc4py import PETSc
import ufl
from ufl import FacetNormal, Measure, div, dot, grad, inner, nabla_grad, sym


def build_channel_mesh(length: float, height: float, obstacle_x: float,
                       obstacle_y: float, obstacle_radius: float,
                       mesh_size: float):
    """Create a channel mesh with a circular obstacle using Gmsh."""
    gmsh.initialize()
    gmsh.model.add("aerodynamic_channel")
    channel = gmsh.model.occ.addRectangle(0, 0, 0, length, height)
    obstacle = gmsh.model.occ.addDisk(
        obstacle_x, obstacle_y, 0, obstacle_radius, obstacle_radius
    )
    gmsh.model.occ.cut([(2, channel)], [(2, obstacle)])
    gmsh.model.occ.synchronize()
    surface = gmsh.model.getEntities(2)
    gmsh.model.addPhysicalGroup(2, [entity[1] for entity in surface])
    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", mesh_size)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", mesh_size)
    gmsh.model.mesh.generate(2)
    mesh_data = io.gmsh.model_to_mesh(
        gmsh.model, MPI.COMM_WORLD, rank=0, gdim=2
    )
    gmsh.finalize()
    return mesh_data.mesh


def load_gmsh_mesh(path: Path):
    """Load a 2-D Gmsh mesh from a ``.msh`` file."""
    gmsh.initialize()
    gmsh.open(str(path))
    mesh_data = io.gmsh.model_to_mesh(
        gmsh.model, MPI.COMM_WORLD, rank=0, gdim=2
    )
    gmsh.finalize()
    return mesh_data.mesh


def mark_boundaries(mesh, length: float, height: float, obstacle_x: float,
                    obstacle_y: float, obstacle_radius: float):
    """Mark inlet, outlet, walls, and obstacle facets."""
    tol = 1e-8
    markers = [
        (1, lambda x: np.isclose(x[0], 0.0, atol=tol)),
        (2, lambda x: np.isclose(x[0], length, atol=tol)),
        (3, lambda x: np.isclose(x[1], 0.0, atol=tol)
         | np.isclose(x[1], height, atol=tol)),
        (4, lambda x: np.isclose(
            (x[0] - obstacle_x) ** 2 + (x[1] - obstacle_y) ** 2,
            obstacle_radius ** 2, atol=5 * tol)),
    ]
    from scifem import create_entity_markers

    return create_entity_markers(mesh, mesh.topology.dim - 1, markers)


def inflow_profile(x, height: float, inflow_speed: float):
    values = np.zeros((2, x.shape[1]))
    values[0] = (
        1.5 * inflow_speed * x[1] * (height - x[1]) / (height / 2) ** 2
    )
    return values


def boundary_samples(mesh, tags, params):
    """Return facet midpoint samples and their boundary-condition labels."""
    fdim = mesh.topology.dim - 1
    mesh.topology.create_connectivity(fdim, 0)
    facet_to_vertex = mesh.topology.connectivity(fdim, 0)
    coordinates = mesh.geometry.x
    samples = []
    labels = []
    for tag in (1, 2, 3, 4):
        for facet in tags.find(tag):
            vertices = facet_to_vertex.links(facet)
            samples.append(coordinates[vertices].mean(axis=0)[:2])
            labels.append(tag)
    return np.asarray(samples), np.asarray(labels, dtype=np.int32)


def interior_samples(mesh, count, seed):
    """Sample points in the fluid domain by rejecting points outside cells."""
    import dolfinx.geometry

    coordinates = mesh.geometry.x[:, :mesh.geometry.dim]
    lower, upper = coordinates.min(axis=0), coordinates.max(axis=0)
    rng = np.random.default_rng(seed)
    tree = dolfinx.geometry.bb_tree(mesh, mesh.topology.dim)
    accepted = []
    while len(accepted) < count:
        candidates = rng.uniform(lower, upper, size=(max(count, 1000), 2))
        candidates_3d = np.column_stack(
            (candidates, np.zeros(len(candidates), dtype=candidates.dtype))
        )
        collisions = dolfinx.geometry.compute_collisions_points(
            tree, candidates_3d
        )
        cells = dolfinx.geometry.compute_colliding_cells(
            mesh, collisions, candidates_3d
        )
        accepted.extend(
            candidates[i] for i in range(len(candidates))
            if len(cells.links(i)) > 0
        )
    return np.asarray(accepted[:count])


def solve_case(mesh, tags, params, output_path: Path):
    """Solve one transient case and write PINN-ready arrays."""
    degree = params["polynomial_degree"]
    velocity_el = element(
        "Lagrange", mesh.basix_cell(), degree, shape=(mesh.geometry.dim,)
    )
    pressure_el = element("Lagrange", mesh.basix_cell(), degree - 1)
    W = fem.functionspace(mesh, mixed_element([velocity_el, pressure_el]))
    W0, W1 = W.sub(0), W.sub(1)
    V, velocity_map = W0.collapse()
    Q, pressure_map = W1.collapse()

    def boundary_dofs(tag):
        return fem.locate_dofs_topological(
            V=(W0, V), entity_dim=mesh.topology.dim - 1,
            entities=tags.find(tag)
        )

    inlet = fem.Function(V)
    inlet.interpolate(
        lambda x: inflow_profile(
            x, params["height"], params["inflow_speed"]
        )
    )
    zero = fem.Function(V)
    inlet_bc = fem.dirichletbc(inlet, boundary_dofs(1), W0)
    wall_bc = fem.dirichletbc(zero, boundary_dofs(3), W0)
    obstacle_bc = fem.dirichletbc(zero, boundary_dofs(4), W0)

    dt = params["dt"]
    viscosity = params["viscosity"]
    trial = ufl.TrialFunction(W)
    test_velocity, test_pressure = ufl.TestFunctions(W)
    state = fem.Function(W)
    previous = fem.Function(V)
    current_velocity, pressure = ufl.split(state)
    midpoint_velocity = (current_velocity + previous) / 2
    dx = Measure("dx", domain=mesh)
    if params["mode"] == "steady":
        residual_form = (
            inner(dot(current_velocity, nabla_grad(current_velocity)),
                  test_velocity)
            + dot(test_pressure, div(current_velocity))
            - dot(div(test_velocity), pressure)
            + inner(2 * viscosity * sym(nabla_grad(current_velocity)),
                    sym(nabla_grad(test_velocity)))
        ) * dx
    else:
        residual_form = (
            dot((current_velocity - previous) / dt, test_velocity)
            + inner(dot(midpoint_velocity, nabla_grad(midpoint_velocity)),
                    test_velocity)
            + dot(test_pressure, div(midpoint_velocity))
            - dot(div(test_velocity), pressure)
            + inner(2 * viscosity * sym(nabla_grad(midpoint_velocity)),
                    sym(nabla_grad(test_velocity)))
        ) * dx
    problem = fem.petsc.NonlinearProblem(
        residual_form, state,
        bcs=[inlet_bc, wall_bc, obstacle_bc],
        J=ufl.derivative(residual_form, state, trial),
        petsc_options={
            "snes_type": "newtonls", "ksp_type": "preonly",
            "pc_type": "lu", "pc_factor_mat_solver_type": "mumps",
        },
        petsc_options_prefix="aero_",
    )

    velocity_out = fem.Function(V, name="velocity")
    pressure_out = fem.Function(Q, name="pressure")
    gradient_element = element(
        "Discontinuous Lagrange", mesh.basix_cell(), max(degree - 1, 0),
        shape=(mesh.geometry.dim, mesh.geometry.dim),
    )
    gradient_space = fem.functionspace(mesh, gradient_element)
    gradient_out = fem.Function(gradient_space, name="velocity_gradient")
    gradient_expr = fem.Expression(
        grad(velocity_out), gradient_space.element.interpolation_points
    )

    point_cells, _, _ = vtk_mesh(V)
    point_coordinates = V.tabulate_dof_coordinates()[:, :mesh.geometry.dim]
    gradient_coordinates = gradient_space.tabulate_dof_coordinates()
    gradient_coordinates = gradient_coordinates[:, :mesh.geometry.dim]
    snapshot_times = []
    velocities = []
    pressures = []
    gradients = []
    drag_history = []
    lift_history = []
    pressure_tensor = ufl.Identity(mesh.geometry.dim)
    ds = Measure("ds", domain=mesh, subdomain_data=tags)
    fluid_stress = -pressure * pressure_tensor + 2 * viscosity * sym(
        nabla_grad(current_velocity)
    )
    e_x = ufl.as_vector((1.0, 0.0))
    e_y = ufl.as_vector((0.0, 1.0))
    traction = fluid_stress * FacetNormal(mesh)
    drag_form = fem.form(-dot(traction, e_x) * ds(4))
    lift_form = fem.form(-dot(traction, e_y) * ds(4))
    steps = 1 if params["mode"] == "steady" else int(
        np.ceil(params["final_time"] / dt)
    )
    for step in range(steps):
        problem.solve()
        velocity_out.x.array[:] = state.x.array[velocity_map]
        pressure_out.x.array[:] = state.x.array[pressure_map]
        gradient_out.interpolate(gradient_expr)
        drag_history.append(mesh.comm.allreduce(
            fem.assemble_scalar(drag_form), op=MPI.SUM
        ))
        lift_history.append(mesh.comm.allreduce(
            fem.assemble_scalar(lift_form), op=MPI.SUM
        ))
        if step % params["save_every"] == 0:
            snapshot_times.append(0.0 if params["mode"] == "steady"
                                  else (step + 1) * dt)
            velocities.append(
                velocity_out.x.array.reshape(-1, mesh.geometry.dim).copy()
            )
            pressures.append(pressure_out.x.array.copy())
            gradients.append(
                gradient_out.x.array.reshape(
                    -1, mesh.geometry.dim, mesh.geometry.dim
                ).copy()
            )
        previous.x.array[:] = velocity_out.x.array

    boundary_coordinates, boundary_labels = boundary_samples(mesh, tags, params)
    boundary_velocity = np.zeros_like(
        np.pad(boundary_coordinates, ((0, 0), (0, 1)))
    )[:, :mesh.geometry.dim]
    inlet_mask = boundary_labels == 1
    boundary_velocity[inlet_mask] = inflow_profile(
        boundary_coordinates[inlet_mask].T,
        params["height"],
        params["inflow_speed"],
    ).T
    boundary_pressure = np.zeros(len(boundary_coordinates))
    surface_coordinates = boundary_coordinates[boundary_labels == 4]
    pressure_coordinates = Q.tabulate_dof_coordinates()[:, :mesh.geometry.dim]
    if len(surface_coordinates):
        surface_pressure_indices = np.argmin(
            np.linalg.norm(
                surface_coordinates[:, None, :]
                - pressure_coordinates[None, :, :],
                axis=2,
            ),
            axis=1,
        )
        surface_pressure = np.asarray(pressures)[:, surface_pressure_indices]
    else:
        surface_pressure = np.empty((len(pressures), 0))
    collocation = interior_samples(
        mesh, params["collocation_points"], params["seed"]
    )
    initial_velocity = np.zeros_like(velocities[0])
    initial_pressure = np.zeros_like(pressures[0])
    reference_area = 2.0 * params["obstacle_radius"]
    dynamic_pressure = 0.5 * params["density"] * params["inflow_speed"] ** 2
    if dynamic_pressure <= 0:
        raise ValueError("inflow_speed and density must produce positive dynamic pressure")
    np.savez_compressed(
        output_path,
        coordinates=point_coordinates,
        gradient_coordinates=gradient_coordinates,
        velocity=np.asarray(velocities),
        pressure=np.asarray(pressures),
        velocity_gradient=np.asarray(gradients),
        snapshot_times=np.asarray(snapshot_times),
        collocation_points=collocation,
        boundary_coordinates=boundary_coordinates,
        boundary_labels=boundary_labels,
        boundary_velocity=boundary_velocity,
        boundary_pressure=boundary_pressure,
        surface_coordinates=surface_coordinates,
        surface_pressure=surface_pressure,
        surface_pressure_coefficient=surface_pressure / dynamic_pressure,
        initial_velocity=initial_velocity,
        initial_pressure=initial_pressure,
        drag=np.asarray(drag_history) / (dynamic_pressure * reference_area),
        lift=np.asarray(lift_history) / (dynamic_pressure * reference_area),
        mesh_cells=point_cells,
        parameters=np.asarray(json.dumps(params)),
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path)
    parser.add_argument("--output", type=Path, default=Path("aero_data"))
    parser.add_argument("--mesh-size", type=float, default=0.025)
    parser.add_argument("--obstacle-radius", type=float, nargs="+",
                        default=[0.05])
    parser.add_argument("--inflow-speed", type=float, nargs="+", default=[1.0])
    parser.add_argument("--final-time", type=float, default=0.5)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--collocation-points", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--polynomial-degree", type=int, default=2)
    parser.add_argument("--viscosity", type=float, default=0.001)
    parser.add_argument("--density", type=float, default=1.0)
    parser.add_argument("--mode", choices=("steady", "transient"),
                        default="transient")
    return parser.parse_args()


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for case_id, (radius, speed) in enumerate(
        (radius, speed)
        for radius in args.obstacle_radius
        for speed in args.inflow_speed
    ):
        params = {
            "length": 2.2, "height": 0.41, "obstacle_x": 0.2,
            "obstacle_y": 0.2, "obstacle_radius": radius,
            "inflow_speed": speed, "dt": args.dt,
            "final_time": args.final_time, "save_every": args.save_every,
            "collocation_points": args.collocation_points, "seed": args.seed,
            "polynomial_degree": args.polynomial_degree,
            "viscosity": args.viscosity,
            "density": args.density, "mode": args.mode,
        }
        mesh = (
            load_gmsh_mesh(args.mesh) if args.mesh else
            build_channel_mesh(
                params["length"], params["height"], params["obstacle_x"],
                params["obstacle_y"], radius, args.mesh_size
            )
        )
        tags = mark_boundaries(
            mesh, params["length"], params["height"],
            params["obstacle_x"], params["obstacle_y"], radius
        )
        output = args.output / f"case_{case_id:04d}.npz"
        solve_case(mesh, tags, params, output)
        print(f"Wrote {output}")


if __name__ == "__main__":
    main()
