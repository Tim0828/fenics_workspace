import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

import ufl
import basix.ufl
import pyvista
from dolfinx import mesh, fem, io, log
from dolfinx.fem.petsc import NonlinearProblem
from dolfinx.nls.petsc import NewtonSolver
from dolfinx import fem, io  # The python front-end to FEniCSx' FEM routines
import gmsh  # For creating meshes
import ufl  # Unified Form Language: FEniCS' python module for writing weak forms
from ufl import Measure, grad, inner
import pyvista4dolfinx as p4d  # Easy plotting of Dolfinx objects
import pyvista  # For advanced 3D visualization
from scifem import create_entity_markers # Helper tools for dolfinx
from ufl import div, dot, sym, nabla_grad
from basix.ufl import element, mixed_element
from dolfinx.io import VTKFile
from dolfinx.plot import vtk_mesh

# ==========================================================
# Create rectangle mesh with gmsh
# ==========================================================

def create_gmsh_model(L, H, outlet_height, mesh_order=1):
    """Create a rectangular domain with gmsh."""
    dim = 2
    model_rank = 0
    
    gmsh.initialize()
    if MPI.COMM_WORLD.rank == model_rank:
        # Create rectangle: width L, height H
        rectangle = gmsh.model.occ.addRectangle(0, 0, 0, L, H)
        gmsh.model.occ.synchronize()
        
        # Add all entities as physical group
        domain_entities = gmsh.model.getEntities(dim=dim)
        gmsh.model.addPhysicalGroup(dim, [ent[1] for ent in domain_entities])
        
        # Mesh size options
        gmsh.option.setNumber("Mesh.MeshSizeMin", 0.01)
        gmsh.option.setNumber("Mesh.MeshSizeMax", 0.05)
        
        # Generate mesh
        gmsh.model.mesh.generate(dim)
        gmsh.model.mesh.setOrder(mesh_order)
    
    return gmsh.model

# Domain and mesh parameters
L = 2.0           # Width of rectangle
H = 1.0           # Height of rectangle
outlet_h = 0.3    # Height of outlet on left side

# Create gmsh model and convert to dolfinx mesh
gmsh_model = create_gmsh_model(L, H, outlet_h)
mesh_data = io.gmsh.model_to_mesh(gmsh_model, MPI.COMM_WORLD, rank=0, gdim=2)
domain = mesh_data.mesh
gmsh.finalize()

tdim = domain.topology.dim
fdim = tdim - 1

# Define boundary markers as lambda functions
marker_inlet = lambda xy: np.isclose(xy[0], L)                    # Right side (x=L)
marker_outlet = lambda xy: np.isclose(xy[0], 0.0) & (xy[1] <= outlet_h)  # Lower left
marker_moving_wall = lambda xy: np.isclose(xy[1], 0.0)            # Bottom (y=0)
marker_static_wall_top = lambda xy: np.isclose(xy[1], H)          # Top (y=H)
marker_static_wall_left = lambda xy: np.isclose(xy[0], 0.0) & (xy[1] > outlet_h)  # Upper left

# Tags for boundaries
tag_inlet, tag_outlet = 1, 2
tag_moving_wall, tag_static_top, tag_static_left = 3, 4, 5
on_boundary = True

# Create mesh tags using create_entity_markers
facet_tags = create_entity_markers(
    domain, fdim,
    [(tag_inlet, marker_inlet, on_boundary),
     (tag_outlet, marker_outlet, on_boundary),
     (tag_moving_wall, marker_moving_wall, on_boundary),
     (tag_static_top, marker_static_wall_top, on_boundary),
     (tag_static_left, marker_static_wall_left, on_boundary)]
)

# Plot mesh with tags using pyvista4dolfinx
p4d.set_interactive(False)
p4d.plot(domain, clear_plotter=True)
plotter = p4d.plot(facet_tags, mesh=domain)
plotter.screenshot('./output/canon1_mesh.png')


# Define measures & normals
ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)
dx = ufl.Measure("dx", domain=domain)
n = ufl.FacetNormal(domain)

# ==========================================================

# Dolfinx uses basix for element definitions
v_el = basix.ufl.element("Lagrange", domain.topology.cell_name(), 2, shape=(domain.geometry.dim,))
p_el = basix.ufl.element("Lagrange", domain.topology.cell_name(), 1)
T_el = basix.ufl.element("Lagrange", domain.topology.cell_name(), 1)

W_el = basix.ufl.mixed_element([v_el, p_el, T_el])
W = fem.functionspace(domain, W_el)

# ==========================================================

w = fem.Function(W)
u, p, T = ufl.split(w)
v, q, S = ufl.TestFunctions(W)

# Constants (Must be cast to PETSc scalar types in Dolfinx)
rho = fem.Constant(domain, PETSc.ScalarType(0.8)) # Density [kg/m^3] - superheated steam at ~150°C, 1 atm
mu = fem.Constant(domain, PETSc.ScalarType(1.3e-5)) # Dynamic viscosity [Pa·s] - superheated steam
k = fem.Constant(domain, PETSc.ScalarType(0.028)) # Thermal conductivity [W/(m·K)] - superheated steam
g = fem.Constant(domain, PETSc.ScalarType((0.0, -9.81))) # Gravity vector pointing downwards
p_total = fem.Constant(domain, PETSc.ScalarType(1000.0)) # Total pressure at inlet (static + dynamic)
c_p = fem.Constant(domain, PETSc.ScalarType(1996.0)) # Specific heat capacity [J/(kg·K)] - superheated steam
beta = fem.Constant(domain, PETSc.ScalarType(1.0/423.15)) # Thermal expansion coefficient for ideal gas
T_ref = fem.Constant(domain, PETSc.ScalarType(0.0)) # Reference temperature for Boussinesq

# ==========================================================

F_fluid = (
    - 0.5 * rho * ufl.inner(ufl.dot(ufl.grad(v), u), u) * dx 
    + 0.5 * rho * ufl.inner(ufl.dot(ufl.grad(u), u), v) * dx 
    - ufl.div(v) * p * dx 
    + ufl.div(u) * q * dx 
    + mu * ufl.inner(ufl.grad(u), ufl.grad(v)) * dx 
    + 0.5 * rho * (ufl.dot(u, n))**2 * ufl.dot(v, n) * ds(2) # Outlet (tag=2)
    - ufl.dot(v, rho * (1 - beta * (T - T_ref)) * g) * dx 
    + p_total * ufl.dot(v, n) * ds(1)                        # Inlet (tag=1, right side)
)

F_heat = (
    k * ufl.dot(ufl.grad(T), ufl.grad(S)) * dx 
    + rho * c_p * ufl.dot(u, ufl.grad(T)) * S * dx
)

F = F_fluid + F_heat
J = ufl.derivative(F, w)

# ==========================================================

bcs = []

# To apply BCs to a mixed space in Dolfinx, we must extract ("collapse") the sub-spaces
W0, _ = W.sub(0).collapse() # Velocity subspace
W2, _ = W.sub(2).collapse() # Temperature subspace

# 1. No-slip on static walls: u = (0, 0) (tags 4=top and 5=upper left)
u_zero = fem.Function(W0)
u_zero.x.array[:] = 0.0
# Static walls: top and upper left
static_dofs_top = fem.locate_dofs_topological((W.sub(0), W0), fdim, facet_tags.find(tag_static_top))
static_dofs_left = fem.locate_dofs_topological((W.sub(0), W0), fdim, facet_tags.find(tag_static_left))
bcs.append(fem.dirichletbc(u_zero, static_dofs_top, W.sub(0)))
bcs.append(fem.dirichletbc(u_zero, static_dofs_left, W.sub(0)))

# Moving wall (tag 3=bottom)
u_wall = fem.Function(W0)
def wall_velocity(x):
    values = np.zeros((2, x.shape[1]), dtype=PETSc.ScalarType)
    values[0] = 1.0 # 1 m/s in x direction
    return values
u_wall.interpolate(wall_velocity)
moving_dofs_bottom = fem.locate_dofs_topological((W.sub(0), W0), fdim, facet_tags.find(tag_moving_wall))
bcs.append(fem.dirichletbc(u_wall, moving_dofs_bottom, W.sub(0)))


# 2. Inlet Temperature: T = 1.0 (tag 1 = right inlet)
T_in = fem.Function(W2)
T_in.x.array[:] = 1.0
inlet_dofs_T = fem.locate_dofs_topological((W.sub(2), W2), fdim, facet_tags.find(tag_inlet))
bcs.append(fem.dirichletbc(T_in, inlet_dofs_T, W.sub(2)))

# 3. Cold static walls: T = 0
T_cold = fem.Function(W2)
T_cold.x.array[:] = 0.0
cold_dofs_top = fem.locate_dofs_topological((W.sub(2), W2), fdim, facet_tags.find(tag_static_top))
cold_dofs_left = fem.locate_dofs_topological((W.sub(2), W2), fdim, facet_tags.find(tag_static_left))
cold_dofs_bottom = fem.locate_dofs_topological((W.sub(2), W2), fdim, facet_tags.find(tag_moving_wall))
bcs.append(fem.dirichletbc(T_cold, cold_dofs_top, W.sub(2)))
bcs.append(fem.dirichletbc(T_cold, cold_dofs_left, W.sub(2)))
bcs.append(fem.dirichletbc(T_cold, cold_dofs_bottom, W.sub(2)))

# ==========================================================

# Set up nonlinear problem
ns_problem = fem.petsc.NonlinearProblem(
    F, w, bcs=bcs, J=J, 
    petsc_options={"snes_type": "newtonls", "ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"},
    petsc_options_prefix="canon1_"
)

print("Solving coupled fluid-heat problem...")
ns_problem.solve()


# Extract and export results
u_out = w.sub(0).collapse()
u_out.name = 'Velocity'
p_out = w.sub(1).collapse()
p_out.name = 'Pressure'
T_out = w.sub(2).collapse()
T_out.name = 'Temperature'

# Export solutions
with io.VTXWriter(domain.comm, "output/canon1_u.bp", [u_out]) as u_file:
    u_file.write(0.0)

with io.VTXWriter(domain.comm, "output/canon1_T.bp", [T_out]) as T_file:
    T_file.write(0.0)

with io.VTXWriter(domain.comm, "output/canon1_p.bp", [p_out]) as p_file:
    p_file.write(0.0)

print("Solution exported successfully!")

# ==========================================================
