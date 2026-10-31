from mpi4py import MPI
import numpy as np

from dolfinx import fem, mesh, io
from dolfinx.fem.petsc import LinearProblem
import ufl

from basix.ufl import element, mixed_element
from dolfinx.mesh import create_rectangle, locate_entities_boundary
from dolfinx.fem import (
    Function,
    functionspace,
    dirichletbc,
    locate_dofs_topological,
)

import pyvista as pv
from dolfinx import plot
import gmsh
import pyvista4dolfinx as p4d  # Easy plotting of Dolfinx
from scifem import create_entity_markers # Helper tools for dolfinx
import matplotlib.pyplot as plt


def simulation(h, el_type):
    # ----------------------------------------------------------
    # Geometry
    # ----------------------------------------------------------
    if not gmsh.isInitialized():
        gmsh.initialize()

    gmsh.clear()
    gmsh.model.add("stokes")


    # define the geometry and mesh using gmsh
    rectangle = gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)

    obstacle = gmsh.model.occ.addRectangle(
        0.35, 0.35, 0,
        0.30, 0.30
    )

    gmsh.model.occ.cut(
        [(2, rectangle)],
        [(2, obstacle)]
    )

    gmsh.model.occ.synchronize()
    domain_entities = gmsh.model.getEntities(dim=2)
    gmsh.model.addPhysicalGroup(domain_entities[0][0], [domain_entities[0][1]])

    gmsh.option.setNumber("Mesh.MeshSizeMax", 1.5*h)
    gmsh.option.setNumber("Mesh.MeshSizeMin", 0.5*h)
    # Define the variation of the meshsize
    # corner_field = gmsh.model.mesh.field.add("MathEval")

    # gmsh.model.mesh.field.setString(
    #     corner_field,
    #     "F",
    #     f"""
    #     {h}/5 +
    #     ((x-0.35)^2+(y-0.35)^2)/10 +
    #     ((x-0.65)^2+(y-0.35)^2)/10 +
    #     ((x-0.35)^2+(y-0.65)^2)/10 +
    #     ((x-1)^2+(y-1)^2)/10 +
    #     ((x)^2+(y)^2)/10 +
    #     ((x)^2+(y-1)^2)/10 +
    #     ((x-1)^2+(y-0)^2)/10 +
    #     ((x-0.65)^2+(y-0.65)^2)/10
    #     """
    # )
    # meshsize_min = gmsh.model.mesh.field.add("Min")
    # gmsh.model.mesh.field.setNumbers(meshsize_min, "FieldsList", [corner_field])
    # gmsh.model.mesh.field.setAsBackgroundMesh(meshsize_min)

    # Distance to obstacle edges
    dist = gmsh.model.mesh.field.add("Distance")

    obstacle_curves = []

    for dim, tag in gmsh.model.getEntities(1):  # all curves

        com = gmsh.model.occ.getCenterOfMass(dim, tag)

        x, y = com[0], com[1]

        on_obstacle = (
            (abs(x - 0.35) < 1e-8 and 0.35 <= y <= 0.65)
            or
            (abs(x - 0.65) < 1e-8 and 0.35 <= y <= 0.65)
            or
            (abs(y - 0.35) < 1e-8 and 0.35 <= x <= 0.65)
            or
            (abs(y - 0.65) < 1e-8 and 0.35 <= x <= 0.65)
        )

        if on_obstacle:
            obstacle_curves.append(tag)
    gmsh.model.mesh.field.setNumbers(
        dist,
        "CurvesList",
        obstacle_curves
    )

    threshold = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(threshold, "InField", dist)

    gmsh.model.mesh.field.setNumber(threshold, "SizeMin", h/2)
    gmsh.model.mesh.field.setNumber(threshold, "SizeMax", h)

    gmsh.model.mesh.field.setNumber(threshold, "DistMin", 0.05)
    gmsh.model.mesh.field.setNumber(threshold, "DistMax", 0.15)

    gmsh.model.mesh.field.setAsBackgroundMesh(threshold)

    # Generate the model
    gmsh.model.mesh.generate(2)
    gmsh.model.mesh.setOrder(1)

    mesh_data = io.gmsh.model_to_mesh(
        gmsh.model,
        MPI.COMM_WORLD,
        rank=0,
        gdim=2
    )

    mesh = mesh_data.mesh

    # tag the boundaries
    tag_inlet = 1
    tag_outlet = 2
    tag_outerwalls = 3
    tag_obstacle = 4

    marker_inlet = lambda x: np.isclose(x[0], 0.0)

    marker_outlet = lambda x: np.isclose(x[0], 1.0)

    marker_outerwalls = lambda x: (
        np.isclose(x[1], 0.0)
        | np.isclose(x[1], 1.0)
    )

    marker_obstacle = lambda x: (
        (
            np.isclose(x[0], 0.35)
            | np.isclose(x[0], 0.65)
        )
        & (x[1] >= 0.35)
        & (x[1] <= 0.65)
    ) | (
        (
            np.isclose(x[1], 0.35)
            | np.isclose(x[1], 0.65)
        )
        & (x[0] >= 0.35)
        & (x[0] <= 0.65)
    )

    mesh_tags = create_entity_markers(
        mesh,
        mesh.topology.dim - 1,
        [
            (tag_inlet, marker_inlet, True),
            (tag_outlet, marker_outlet, True),
            (tag_outerwalls, marker_outerwalls, True),
            (tag_obstacle, marker_obstacle, True),
        ]
    )

    if el_type == "P1P1" and h < 0.03:
        # Visual inspection
        p4d.set_interactive(False)
        p4d.plot(mesh, clear_plotter=True) # Plot mesh, starting with a cleared plotting canvas
        plotter = p4d.plot(mesh_tags, mesh=mesh)
        plotter.screenshot(f'./Q37_mesh{h}.png')
        print("Mesh plot saved as Q37_mesh.png")

    # ----------------------------------------------------------
    # Taylor-Hood spaces
    # ----------------------------------------------------------
    domain = mesh
    fdim = domain.topology.dim - 1

    if el_type == "P2P1":
        P2 = element("Lagrange", domain.basix_cell(), 2, shape=(2,))
        P1 = element("Lagrange", domain.basix_cell(), 1)
    elif el_type == "P1P1" or el_type == "P1P1s":
        P2 = element("Lagrange", domain.basix_cell(), 1, shape=(2,))
        P1 = element("Lagrange", domain.basix_cell(), 1)
    else:
        raise ValueError(f"Unknown element type {el_type}")

    TH = mixed_element([P2, P1])

    W = functionspace(domain, TH)

    (u, p) = ufl.TrialFunctions(W)
    (v, q) = ufl.TestFunctions(W)

    # ----------------------------------------------------------
    # Boundary markers
    # ----------------------------------------------------------

    def inflow(x):
        return np.isclose(x[0], 0.0)

    def outflow(x):
        return np.isclose(x[0], 1.0)

    def wall(x):
        outer = (
            np.isclose(x[1], 0.0)
            | np.isclose(x[1], 1.0)
        )

        obstacle = (
            (
                np.isclose(x[0], 0.35)
                | np.isclose(x[0], 0.65)
            )
            &
            (x[1] >= 0.35)
            &
            (x[1] <= 0.65)
        ) | (
            (
                np.isclose(x[1], 0.35)
                | np.isclose(x[1], 0.65)
            )
            &
            (x[0] >= 0.35)
            &
            (x[0] <= 0.65)
        )

        return outer | obstacle


    # ----------------------------------------------------------
    # Boundary conditions
    # ----------------------------------------------------------

    W0, map0 = W.sub(0).collapse()
    W1, map1 = W.sub(1).collapse()

    # Inflow profile
    uin = Function(W0)

    def inflow_profile(x):
        values = np.zeros((2, x.shape[1]))
        values[0] = 4.0 * x[1] * (1.0 - x[1])
        return values

    uin.interpolate(inflow_profile)

    inflow_facets = locate_entities_boundary(domain, fdim, inflow)
    inflow_dofs = locate_dofs_topological(
        (W.sub(0), W0),
        fdim,
        inflow_facets
    )

    bc_in = dirichletbc(uin, inflow_dofs, W.sub(0))

    # No-slip walls
    uwall = Function(W0)
    uwall.x.array[:] = 0.0

    wall_facets = locate_entities_boundary(domain, fdim, wall)

    wall_dofs = locate_dofs_topological(
        (W.sub(0), W0),
        fdim,
        wall_facets
    )

    bc_wall = dirichletbc(uwall, wall_dofs, W.sub(0))

    # Pressure outlet
    pout = Function(W1)
    pout.x.array[:] = 0.0

    out_facets = locate_entities_boundary(domain, fdim, outflow)

    out_dofs = locate_dofs_topological(
        (W.sub(1), W1),
        fdim,
        out_facets
    )

    bc_out = dirichletbc(pout, out_dofs, W.sub(1))

    bcs = [bc_in, bc_wall, bc_out]

    # ----------------------------------------------------------
    # Weak form
    # ----------------------------------------------------------

    mu = fem.Constant(domain, 1.0)
    tau = fem.Constant(domain, 0.001 *h*h)

    if el_type == "P2P1" or el_type == "P1P1":
        a = (
            2 * mu * ufl.inner(ufl.sym(ufl.grad(u)),
                            ufl.sym(ufl.grad(v))) * ufl.dx
            - p * ufl.div(v) * ufl.dx
            + q * ufl.div(u) * ufl.dx
        )
    else:
        a = (
            2 * mu * ufl.inner(ufl.sym(ufl.grad(u)),
                            ufl.sym(ufl.grad(v))) * ufl.dx
            - p * ufl.div(v) * ufl.dx
            + q * ufl.div(u) * ufl.dx
            + tau * ufl.inner(ufl.grad(p), ufl.grad(q)) * ufl.dx
        )

    L = fem.Constant(domain, (0.0, 0.0))
    rhs = ufl.inner(L, v) * ufl.dx

    # ----------------------------------------------------------
    # Solve
    # ----------------------------------------------------------

    problem = LinearProblem(
        a,
        rhs,
        bcs=bcs,
        petsc_options={
            "ksp_type": "preonly",
            "pc_type": "lu"
        }, 
        petsc_options_prefix="Q36_"
    )

    wh = problem.solve()

    uh, ph = wh.split()
    uh = wh.sub(0).collapse()
    ph = wh.sub(1).collapse()

    # ----------------------------------------------------------
    # Compute drag
    # ----------------------------------------------------------
    ds = ufl.Measure(
                "ds",
                domain=mesh,
                subdomain_data=mesh_tags
            )
    # Define the normal vector on the obstacle boundary
    n = ufl.FacetNormal(mesh)

    sigma = 2*mu*ufl.sym(ufl.grad(uh)) - ph*ufl.Identity(2)

    traction = sigma*n

    drag_form = traction[0] * ds(tag_obstacle) # Integrate the x-component of the traction over the obstacle boundary

    drag = fem.assemble_scalar(
        fem.form(drag_form)
    )
    return -drag



mesh_sizes = [0.5, 0.3, 0.2, 0.1, 0.05, 0.025]

drag_TH = []
drag_P1P1 = []
drag_P1P1s = [] # Store stabilized P1/P1 results separately for plotting

for h in mesh_sizes:

    drag_TH.append(
        simulation(h, "P2P1")
    )

    drag_P1P1.append(
        simulation(h, "P1P1")
    )

    drag_P1P1s.append(
        simulation(h, "P1P1s")
    )

gmsh.finalize()

plt.figure(figsize=(7,5))

# add crosses for nan values
for i, drag in enumerate(drag_TH):
    if np.isnan(drag):
        plt.plot(mesh_sizes[i], 39, "x", color="red", label="NaN (P1/P2)" if i == 0 else "")
plt.plot(
    mesh_sizes,
    drag_TH,
    "o-",
    label="P2/P1"
)

# add crosses for nan values
for i, drag in enumerate(drag_P1P1):
    if np.isnan(drag):
        plt.plot(mesh_sizes[i], 39, "x", color="red", label="NaN (P1/P1)" if i == 0 else "")
plt.plot(
    mesh_sizes,
    drag_P1P1,
    "s-",
    label="P1/P1 (without stabilization)"
)

# add crosses for nan values
for i, drag in enumerate(drag_P1P1s):
    if np.isnan(drag):
        plt.plot(mesh_sizes[i], 39, "x", color="red", label="NaN (P1/P1s)" if i == 0 else "")
plt.plot(
    mesh_sizes,
    drag_P1P1s,
    "d-",
    label="P1/P1 (with stabilization)"
)

plt.gca().invert_xaxis()
plt.title("Drag force vs mesh size")
plt.xlabel("Mesh size h")
plt.ylabel("Drag force [N]")
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.savefig("drag_vs_meshsize.png", dpi=300)