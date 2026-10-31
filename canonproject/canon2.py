"""
Canon CBL assignment script
"""

# imports
from mpi4py import MPI
import pyvista # For parallel computing. Must be loaded first to properly initialize other modules
from dolfinx import fem, io
import numpy as np
import ufl
import gmsh
from dolfinx.mesh import locate_entities_boundary
from dolfinx.fem import (
    Constant,
    Function,
    bcs_by_block,
    dirichletbc,
    extract_function_spaces,
    form,
    functionspace,
    locate_dofs_topological,
)
from ufl import Measure, div, inner, dot, nabla_grad, sym, grad, FacetNormal, sqrt
from petsc4py import PETSc
from basix.ufl import element, mixed_element
import pyvista4dolfinx as p4d  # Easy plotting of Dolfinx objects
from scifem import create_entity_markers # Helper tools for dolfinx

# physical parameters
belt_u = - 4/3 # [m/s] Velocity of the moving belt at the bottom wall
ptot = 5.0 # Total pressure at inlet [Pa] (static + dynamic)


## == GEOMETRY and MESH
# geometry parameters
Ho = 0.3           # Height of outlet
L = 2.0           # Width of rectangle
H = 1.0           # Height of rectangle
dim = 2           # Geometrical dimension
h = Ho/10          # Target mesh size, used to control the number of elements in the mesh

# mesh parameters
mesh_order = 1    # Polynomial order of the spatial approximation of geometry

def create_canon_gmsh_model(L, H, Ho, mesh_order, h):
    model_rank = 0 # CPU core on which to generate the mesh
    gmsh.initialize()
    if MPI.COMM_WORLD.rank == model_rank:
        main_rectangle = gmsh.model.occ.addRectangle(0, 0, 0, L, H)
        cutout = gmsh.model.occ.addRectangle(0, Ho, 0, Ho/2, H-Ho)
        gmsh.model.occ.cut([(dim, main_rectangle)], [(dim, cutout)])
        gmsh.model.occ.synchronize()

        mesh_entities = gmsh.model.getEntities(dim=dim)
        gmsh.model.addPhysicalGroup(mesh_entities[0][0], [mesh_entities[0][1]])

        # # Mesh size options
        # # set finer mesh near the outlet corner (centered at (Ho/2, Ho)).
        # # Mesh size decreases to a fraction of h at the corner and increases away from it.
        # meshsize_outlet_corner = gmsh.model.mesh.field.add("MathEval")
        # # expression yields ~0.2*h at the corner and grows with distance (normalized by domain size)
        # norm = L**2 + H**2
        # geom_x = Ho/2
        # geom_y = Ho
        # expr = f"{h}*(0.7 + ((x-{geom_x})^2 + (y-{geom_y})^2)/{norm})"
        # gmsh.model.mesh.field.setString(meshsize_outlet_corner, "F", expr)
        # meshsize_right = gmsh.model.mesh.field.add("MathEval")
        # gmsh.model.mesh.field.setString(meshsize_right, "F", f"{h}*(1-(x/(1.2*{L})))")  # Linear increase from H/5/refinement_level left to H/refinement_level right
        # meshsize_min = gmsh.model.mesh.field.add("Min")
        # gmsh.model.mesh.field.setNumbers(meshsize_min, "FieldsList", [meshsize_outlet_corner, meshsize_right])
        # gmsh.model.mesh.field.setAsBackgroundMesh(meshsize_min)
        # gmsh.option.setNumber("Mesh.MeshSizeMin", 0.1*h)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)

        # Generate the mesh
        gmsh.model.mesh.generate(dim)
        gmsh.model.mesh.setOrder(mesh_order)

    return gmsh.model

gmsh_model = create_canon_gmsh_model(L, H, Ho, mesh_order, h)
mesh_data = io.gmsh.model_to_mesh(gmsh_model, MPI.COMM_WORLD, rank=0, gdim=2)
mesh = mesh_data.mesh
n = FacetNormal(mesh) # normal vector

# boundary markers
tol = 1e-8
marker_outlet = lambda xy: np.isclose(xy[0], 0.0) & (xy[1] <= Ho - tol) & (xy[1] >= 0.0 + tol) 
marker_right = lambda xy: np.isclose(xy[0], L) & (xy[1] >= 0.0 + tol)
marker_bottom = lambda xy: np.isclose(xy[1], 0.0)
marker_left = lambda xy: np.isclose(xy[0], Ho/2) & (xy[1] >= Ho - tol)
marker_others = lambda xy: (
      np.isclose(xy[1], H)
    | (np.isclose(xy[1], Ho)   & (xy[0] <= Ho/2 + tol))
) 
tag_outlet, tag_right, tag_bottom, tag_others, tag_left = 1, 2, 3, 4, 5
on_boundary = True # tag only boundary facets
mesh_tags = create_entity_markers(mesh, mesh.topology.dim-1,
                                  [(tag_outlet,marker_outlet,on_boundary),
                                   (tag_right,marker_right,on_boundary),
                                   (tag_bottom,marker_bottom,on_boundary),
                                   (tag_others,marker_others,on_boundary),
                                   (tag_left, marker_left, on_boundary)])

# plot mesh
p4d.set_interactive(False)
p4d.plot(mesh, clear_plotter=True) # Plot mesh, starting with a cleared plotting canvas
plotter = p4d.plot(mesh_tags, mesh=mesh)
plotter.screenshot('./canonproject/output/canon2_mesh.png')

# Mixed finite element spaces
u_el = element("Lagrange", mesh.basix_cell(), 2, shape=(mesh.geometry.dim,))
p_el = element("Lagrange", mesh.basix_cell(), 1)
# T_el = element("Lagrange", mesh.basix_cell(), 2)
W_el = mixed_element([u_el, p_el])
W = functionspace(mesh, W_el)
W0, W1 = W.sub(0), W.sub(1)
V, WV_map = W0.collapse()
P, WP_map = W1.collapse()
# T, WT_map = W2.collapse()

# integration meshs
dx = Measure('dx', domain=mesh)
ds = Measure('ds', domain=mesh, subdomain_data=mesh_tags)

def get_dofs(tag):
    return fem.locate_dofs_topological(V=(W0, V), entity_dim=mesh.topology.dim-1, entities=mesh_tags.find(tag))

def get_dofs_subspace(tag):
    return fem.locate_dofs_topological(W0, mesh.topology.dim-1, mesh_tags.find(tag))

def bottom_velocity_profile(xy):
    return np.stack([np.ones(xy.shape[1]) * belt_u, np.zeros(xy.shape[1])], axis=0)

def zero_velocity(xy):
    return np.stack([np.zeros(xy.shape[1]), np.zeros(xy.shape[1])], axis=0)

# Conveyer belt
belt_velocity = Function(V)
belt_velocity.interpolate(bottom_velocity_profile)
facets = locate_entities_boundary(mesh, 1, marker_bottom)
bc_belt = fem.dirichletbc(belt_velocity, dofs=get_dofs(tag_bottom), V=W0)

# no slip
noslip = fem.Function(V) # Zero function
noslip.interpolate(zero_velocity)
facets = locate_entities_boundary(mesh, 1, marker_others)
bc0 = fem.dirichletbc(noslip, dofs=get_dofs(tag_others), V=W0)

# # add inlet wall pressure BC
# pressure = fem.Function(P)
# pressure.interpolate(lambda x: 1e2 * np.ones(x.shape[1])) 
# bc1 = dirichletbc(pressure, dofs=get_dofs(tag_right), V=W0)

# collect dirichlet boundary conditions
bcs = [bc_belt, bc0]

# Define variational problem
(v, q) = ufl.TestFunctions(W)
u_p = fem.Function(W)
u, p = ufl.split(u_p)


# Constants 
rho = fem.Constant(mesh, PETSc.ScalarType(0.8)) # Density [kg/m^3] - superheated steam at ~150°C, 1 atm
nu = fem.Constant(mesh, PETSc.ScalarType(1e-2)) # Kinematic viscosity [Pa·s] - superheated steam
# k = fem.Constant(mesh, PETSc.ScalarType(0.028)) # Thermal conductivity [W/(m·K)] - superheated steam
g = fem.Constant(mesh, PETSc.ScalarType((0.0, -9.81))) # Gravity vector pointing downwards
p_in = fem.Constant(mesh, PETSc.ScalarType(-3.0)) # Total pressure
p_left = fem.Constant(mesh, PETSc.ScalarType(-0.5)) # pressure 
# c_p = fem.Constant(mesh, PETSc.ScalarType(1996.0)) # Specific heat capacity [J/(kg·K)] - superheated steam
# beta = fem.Constant(mesh, PETSc.ScalarType(1.0/423.15)) # Thermal expansion coefficient for ideal gas
# T_ref = fem.Constant(mesh, PETSc.ScalarType(0.0)) # Reference temperature for Boussinesq


def epsilon(u):
    return sym(nabla_grad(u))

# --- Original Galerkin Terms ---
LHS_galerkin = (
    inner(dot(u, nabla_grad(u)), v) * dx
    + dot(q, div(u)) * dx
    - dot(div(v), p) * dx
    + inner(2 * nu * epsilon(u), epsilon(v)) * dx
)

RHS_galerkin = p_in * dot(v, n) * ds(tag_right) + p_left * dot(v, n) * ds(tag_left)
# Cell size metric

# Velocity norm
v_norm = sqrt(dot(u, u))

# Stabilization parameter tau (advection-dominated limit shown here)
# For a more robust definition, you can use: 
tau = 1.0 / (sqrt((2.0*v_norm/h)**2 + (4.0*nu/(h**2))**2))
# tau = h / (2.0 * v_norm + 1e-8)
# --- SUPG Stabilization Terms ---
# Strong residual of the momentum equation
# Note: If you have a body force 'f', subtract it here: - f
residual = dot(u, nabla_grad(u)) + grad(p) - div(2 * nu * epsilon(u))
# 1. Convective stabilization term
v_upwind = dot(u, nabla_grad(v))
LHS_supg = tau * dot(residual, v_upwind) * dx

# --- Final Formulations ---
LHS = LHS_galerkin + LHS_supg 
RHS = RHS_galerkin

# reformulate as F(u,p;v,q) = 0 for nonlinear solver
F = LHS - RHS # fem.petsc.NonlinearProblem solves F(u,v) = 0

J = ufl.derivative(F, u_p, ufl.TrialFunction(W)) # Jacobian for Newton's method


# Step 1: Solve Stokes (no convection) for initial guess
F_stokes = (
      dot(q, div(u)) * dx
    - dot(div(v), p) * dx
    + inner(2*nu*epsilon(u), epsilon(v)) * dx
    - p_in * dot(v, n) * ds(tag_right)
    - p_left * dot(v, n) * ds(tag_left)
)
J_stokes = ufl.derivative(F_stokes, u_p, ufl.TrialFunction(W))
stokes_problem = fem.petsc.NonlinearProblem(
    F_stokes, u_p, bcs=bcs, J=J_stokes,
    petsc_options={"snes_type":"newtonls","ksp_type":"preonly",
                   "pc_type":"lu","pc_factor_mat_solver_type":"mumps"},
    petsc_options_prefix="canonproject/canon2_"
)
wh = stokes_problem.solve()  # u_p now holds a physically reasonable Stokes solution

problem = fem.petsc.NonlinearProblem(F, u_p, bcs=bcs, J=J,
                                    petsc_options={
        "snes_type": "newtonls",
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps"   
    },
                                      petsc_options_prefix="canonproject/canon2_")

# Step 2: Use Stokes solution as initial guess for full NS
print("Solving the problem...")
wh = problem.solve()

# Extract velocity and pressure for output and visualization
u_out, p_out = fem.Function(V, name='Velocity'), fem.Function(P, name='Pressure')
u_out.x.array[:] = u_p.x.array[WV_map]
p_out.x.array[:] = u_p.x.array[WP_map]

with io.VTXWriter(mesh.comm, f"canonproject/output/canon2_u.bp", [u_out]) as u_file:
    u_file.write(0.0)
with io.VTXWriter(mesh.comm, f"canonproject/output/canon2_p.bp", [p_out]) as p_file:
    p_file.write(0.0)

print("Done :)")

import matplotlib.pyplot as plt
import dolfinx

y_coords = np.linspace(0, H, 100)
points = np.zeros((3, 100))
points[1, :] = y_coords

bb_tree = dolfinx.geometry.bb_tree(mesh, mesh.topology.dim)
cell_candidates = dolfinx.geometry.compute_collisions_points(bb_tree, points.T)
colliding_cells = dolfinx.geometry.compute_colliding_cells(mesh, cell_candidates, points.T)

cells = []
points_on_proc = []
for i, point in enumerate(points.T):
    if len(colliding_cells.links(i)) > 0:
        points_on_proc.append(point)
        cells.append(colliding_cells.links(i)[0])

points_on_proc = np.array(points_on_proc, dtype=np.float64)
u_eval = u_out.eval(points_on_proc, cells)
ux = u_eval[:, 0]

plt.figure()
plt.plot(ux, points_on_proc[:, 1])
plt.xlabel("Velocity ux")
plt.ylabel("y")
plt.title("Velocity Profile at Outlet")
plt.grid(True)
plt.savefig('./canonproject/output/canon2_velocity_profile.png')

# bottom wall velocity profile
x_coords = np.linspace(0, L, 100)
points = np.zeros((3, 100))
points[0, :] = x_coords

cell_candidates = dolfinx.geometry.compute_collisions_points(bb_tree, points.T)
colliding_cells = dolfinx.geometry.compute_colliding_cells(mesh, cell_candidates, points.T)

cells = []
points_on_proc = []
for i, point in enumerate(points.T):
    if len(colliding_cells.links(i)) > 0:
        points_on_proc.append(point)
        cells.append(colliding_cells.links(i)[0])

points_on_proc = np.array(points_on_proc, dtype=np.float64)
u_eval = u_out.eval(points_on_proc, cells)
ux = u_eval[:, 0]

plt.figure()
plt.plot(ux, points_on_proc[:, 1])
plt.xlabel("Velocity ux")
plt.ylabel("y")
plt.title("Velocity Profile at Bottom Wall")
plt.grid(True)
plt.savefig('./canonproject/output/canon2_bottom_velocity.png')

uh, ph = wh.split()
uh = wh.sub(0).collapse()
ph = wh.sub(1).collapse()

# ----------------------------------------------------------
# Velocity magnitude
# ----------------------------------------------------------

Vmag = functionspace(
    mesh,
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

    Vmag = functionspace(mesh, ("CG", 1))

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

    plotter.screenshot("canonproject/output/canon2.png")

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
        "canonproject/output/canon2_contours.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved contour plot: canon2_contours.png")