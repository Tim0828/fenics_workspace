import numpy as np
import matplotlib.pyplot as plt


plot = True
output_path = "./quizzes/output/"


# Grid
n = 100
x = np.linspace(-1, 1, n)
y = np.linspace(-1, 1, n)
X, Y = np.meshgrid(x, y)

# L-shaped domain:
# remove lower-left quadrant [-1,0] x [-1,0]
domain = ~((X <= 0) & (Y <= 0))

# Polar coordinates adapted to the re-entrant corner
R = np.sqrt(X**2 + Y**2)

# Angle measured from the negative y-axis
Theta = np.arctan2(X, -Y)

# Put theta into [0, 2*pi)
Theta = np.mod(Theta, 2*np.pi)

# Exact solution
U = R**(2/3) * np.sin((2/3) * Theta)

# Mask outside domain
U = np.ma.masked_where(~domain, U)
if plot:
    # Plot
    fig, ax = plt.subplots(figsize=(6, 5))

    im = ax.pcolormesh(
        X, Y, U,
        shading='gouraud',
        cmap='jet'
    )

    ax.set_aspect('equal')
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)

    plt.colorbar(im, ax=ax)
    plt.savefig(f'{output_path}pcolormesh_plot.png')

## FEM ========================
from mpi4py import MPI
import numpy as np

from dolfinx import fem, mesh, io
from dolfinx.fem.petsc import LinearProblem
import ufl
from ufl import inner, grad, dx, ds, Measure, FacetNormal, dot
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

h = 0.14 # should result in ~500 elements
dim = 2

# define the geometry and mesh using gmsh
gmsh.initialize()
rectangle = gmsh.model.occ.addRectangle(-1, -1, 0, 2, 2)
cutout = gmsh.model.occ.addRectangle(-1, -1, 0, 1, 1)
gmsh.model.occ.cut([(2, rectangle)], [(2, cutout)])
gmsh.model.occ.synchronize()

domain_entities = gmsh.model.getEntities(dim=2)
gmsh.model.addPhysicalGroup(domain_entities[0][0], [domain_entities[0][1]])

gmsh.option.setNumber("Mesh.MeshSizeMax", h)

gmsh.model.mesh.generate(dim)
gmsh.model.mesh.setOrder(1)

mesh_data = io.gmsh.model_to_mesh(
    gmsh.model,
    MPI.COMM_WORLD,
    rank=0,
    gdim=dim
)

mesh = mesh_data.mesh

tag_outer, tag_inner = 1, 2

def marker_outer(xy):
    return np.isclose(xy[0], -1) | np.isclose(xy[0], 1) | np.isclose(xy[1], -1) | np.isclose(xy[1], 1)

def marker_inner(xy):
    return np.isclose(xy[0], 0) & np.less_equal(xy[1], 0) | np.isclose(xy[1], 0) & np.less_equal(xy[0], 0)

mesh_tags = create_entity_markers(
    mesh,
    mesh.topology.dim - 1,
    [
        (tag_outer, marker_outer, True),
        (tag_inner, marker_inner, True),
    ]
)

if plot:
    # Visual inspection
    p4d.set_interactive(False)
    p4d.plot(mesh, clear_plotter=True) # Plot mesh, starting with a cleared plotting canvas
    plotter = p4d.plot(mesh_tags, mesh=mesh)
    plotter.screenshot(f'{output_path}Q45_mesh.png')

V = functionspace(mesh, ("Lagrange", 1))
u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)

n = FacetNormal(mesh)

def true_solution(xy):
    r = ufl.sqrt(xy[0]**2 + xy[1]**2)
    theta = ufl.atan2(xy[0], -xy[1])
    theta = ufl.conditional(theta < 0, theta + 2*ufl.pi, theta)
    return r**(ufl.as_ufl(2.0/3.0)) * ufl.sin((2.0/3.0)*theta)

# External data (boundary and volume)
xy = ufl.SpatialCoordinate(mesh)
u_exact = true_solution(xy)
n = ufl.FacetNormal(mesh)

u_ex = fem.Function(V)
u_ex.interpolate(fem.Expression(
    u_exact,
    V.element.interpolation_points
))

gN = dot(grad(u_exact), n)

# Integration domains
dx = Measure('dx',domain=mesh)
ds = Measure('ds',domain=mesh, subdomain_data=mesh_tags)

# Weak formulation
a = inner(grad(u), grad(v)) * dx
L = v * gN * ds(tag_outer)

# Dirichlet boundary conditions
def get_dofs(tag):
    return locate_dofs_topological(V=V, entity_dim=mesh.topology.dim-1, entities=mesh_tags.find(tag))
zero = fem.Function(V)
bc_inner = dirichletbc(zero, get_dofs(tag_inner))

# Solve the problem
problem = fem.petsc.LinearProblem(a, L, bcs=[bc_inner], petsc_options={"ksp_type": "preonly", "pc_type": "lu"}, petsc_options_prefix="Q45_")
uh = problem.solve()


error_field = fem.Function(V)
error_field.x.array[:] =  u_ex.x.array - uh.x.array

def plot_field(field, name, filename):
    p4d.set_interactive(False)
    plotter = p4d.Plotter()
    # contour plot of the field
    p4d.plot(field, name=name, warp=False, plotter=plotter)
    plotter.screenshot(filename)

plot_field(uh, "uh", f'{output_path}Q45_uh.png')
plot_field(u_ex, "u_ex", f'{output_path}Q45_u_ex.png')
plot_field(error_field, "error", f'{output_path}Q45_error.png')