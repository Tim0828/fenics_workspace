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


# ----------------------------------------------------------
# Geometry
# ----------------------------------------------------------

h = 0.05

# define the geometry and mesh using gmsh
gmsh.initialize()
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

gmsh.option.setNumber("Mesh.MeshSizeMax", h)
# gmsh.option.setNumber("Mesh.MeshSizeMin", 0.8*h)

# corner_field = gmsh.model.mesh.field.add("MathEval")

# gmsh.model.mesh.field.setString(
#     corner_field,
#     "F",
#     f"""
#     {h}/4 +
#     ((x-0.35)^2+(y-0.35)^2)/10 +
#     ((x-0.65)^2+(y-0.35)^2)/10 +
#     ((x-0.35)^2+(y-0.65)^2)/4 +
#     ((x-0.65)^2+(y-0.65)^2)/4
#     """
# )
# meshsize_min = gmsh.model.mesh.field.add("Min")
# gmsh.model.mesh.field.setNumbers(meshsize_min, "FieldsList", [corner_field])
# gmsh.model.mesh.field.setAsBackgroundMesh(meshsize_min)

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

# Visual inspection
p4d.set_interactive(False)
p4d.plot(mesh, clear_plotter=True) # Plot mesh, starting with a cleared plotting canvas
plotter = p4d.plot(mesh_tags, mesh=mesh)
plotter.screenshot('./Q36_mesh.png')

# ----------------------------------------------------------
# Taylor-Hood spaces
# ----------------------------------------------------------
domain = mesh
fdim = domain.topology.dim - 1

P2 = element("Lagrange", domain.basix_cell(), 2, shape=(2,))
P1 = element("Lagrange", domain.basix_cell(), 1)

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

a = (
    2 * mu * ufl.inner(ufl.sym(ufl.grad(u)),
                       ufl.sym(ufl.grad(v))) * ufl.dx
    - p * ufl.div(v) * ufl.dx
    + q * ufl.div(u) * ufl.dx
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
# Velocity magnitude
# ----------------------------------------------------------

Vmag = functionspace(
    domain,
    ("CG", 1)
)

umag = Function(Vmag)

expr = fem.Expression(
    ufl.sqrt(ufl.dot(uh, uh)),
    Vmag.element.interpolation_points
)

umag.interpolate(expr)

# ----------------------------------------------------------
# Visualization
# ----------------------------------------------------------

if MPI.COMM_WORLD.rank == 0:

    import pyvista4dolfinx as p4d
    from dolfinx.fem import functionspace, Function, Expression

    # ----------------------------------------------------------
    # Velocity magnitude
    # ----------------------------------------------------------

    Vmag = functionspace(domain, ("CG", 1))

    umag = Function(Vmag)

    expr = Expression(
        ufl.sqrt(ufl.dot(uh, uh)),
        Vmag.element.interpolation_points
    )
    umag.interpolate(expr)

    # ----------------------------------------------------------
    # Plot
    # ----------------------------------------------------------

    plotter = p4d.Plotter(
        shape=(1, 2),
        window_size=[1800, 700],
        off_screen=True
    )

    # Pressure field
    p4d.plot(
        ph,
        name="Pressure",
        plotter=plotter,
        subplot=(0, 0)
    )

    # Velocity magnitude
    p4d.plot(
        umag,
        name="Velocity magnitude",
        plotter=plotter,
        subplot=(0, 1)
    )

    plotter.screenshot("stokes_square_obstacle.png")

    # ----------------------------------------------------------
# Filled contour plots with matplotlib
# ----------------------------------------------------------

if MPI.COMM_WORLD.rank == 0:

    import matplotlib.pyplot as plt
    import matplotlib.tri as tri
    from dolfinx import plot

    # ----- Pressure mesh -----
    p_topology, p_cell_types, p_geometry = plot.vtk_mesh(
        ph.function_space
    )

    triangles_p = p_topology.reshape((-1, 4))[:, 1:]

    x_p = p_geometry[:, 0]
    y_p = p_geometry[:, 1]

    triang_p = tri.Triangulation(
        x_p,
        y_p,
        triangles_p
    )

    p_values = ph.x.array.real

    # ----- Velocity magnitude mesh -----
    u_topology, u_cell_types, u_geometry = plot.vtk_mesh(
        umag.function_space
    )

    triangles_u = u_topology.reshape((-1, 4))[:, 1:]

    x_u = u_geometry[:, 0]
    y_u = u_geometry[:, 1]

    triang_u = tri.Triangulation(
        x_u,
        y_u,
        triangles_u
    )

    u_values = umag.x.array.real

    # ----- Figure -----
    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5),
        constrained_layout=True
    )

    # Pressure
    c1 = axes[0].tricontourf(
        triang_p,
        p_values,
        levels=30,
        cmap="coolwarm"
    )

    axes[0].set_title("Pressure")
    axes[0].set_aspect("equal")
    fig.colorbar(c1, ax=axes[0])

    # Velocity magnitude
    c2 = axes[1].tricontourf(
        triang_u,
        u_values,
        levels=30,
        cmap="viridis"
    )

    axes[1].set_title(r"Velocity magnitude $|\mathbf{u}|$")
    axes[1].set_aspect("equal")
    fig.colorbar(c2, ax=axes[1])

    plt.savefig(
        "Q36_contours.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved contour plot: Q36_contours.png")