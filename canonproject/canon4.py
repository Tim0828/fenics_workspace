"""
    Canon 4: Couette flow with outlet pressure condition and gravity, using SUPG and PSPG stabilization.
"""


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
    dirichletbc,
    form,
    functionspace,
    locate_dofs_topological,
)
from ufl import Measure, div, inner, dot, nabla_grad, sym, grad, FacetNormal, sqrt
from petsc4py import PETSc
from basix.ufl import element, mixed_element
import pyvista4dolfinx as p4d  # Easy plotting of Dolfinx objects
from scifem import create_entity_markers # Helper tools for dolfinx
from canon_helpers import *
name = "canon4"

# physical parameters
belt_u = - 4/3 # [m/s] Velocity of the moving belt at the bottom wall
p_atm = 0 # Pressure at the outlet
T_in = 473.15 # Inlet temperature [K] (200°C)
mu = 1.6e-5 # Dynamic viscosity [Pa·s] at 200°C, 100kPa for superheated steam (https://www.engineeringtoolbox.com/steam-viscosity-d_770.html)
G = -1e-4 # Pressure gradient in x direction [Pa/m] (negative for flow from right to left)

# Note: since I would assume that the walls are adiabatic and there is no heat source, computing temperature would not be very beneficial

## == GEOMETRY and MESH =======================================================
# geometry parameters [m]
Ho = 4e-4          # Height of outlet
L = 4.0e-3           # Width of rectangle
H = 2.9e-3           # Height of rectangle
dim = 2           # Geometrical dimension
h = Ho/5          # Target mesh size, used to control the number of elements in the mesh

# mesh parameters
mesh_order = 1    # Polynomial order of the spatial approximation of geometry

gmsh_model = create_canon_gmsh_model_var(dim, Ho, L, H, mesh_order, h, coarsening_level=1e-3)
mesh_data = io.gmsh.model_to_mesh(gmsh_model, MPI.COMM_WORLD, rank=0, gdim=2)
mesh = mesh_data.mesh
n = FacetNormal(mesh) # normal vector

# boundary markers
tol = 1e-12
marker_outlet = lambda xy: np.isclose(xy[0], 0.0) & (xy[1] <= Ho - tol) & (xy[1] >= 0.0 + tol) 
marker_right = lambda xy: np.isclose(xy[0], L) & (xy[1] >= 0.0 + tol)
marker_bottom = lambda xy: np.isclose(xy[1], 0.0)
marker_others = lambda xy: (
      np.isclose(xy[1], H)
    | (np.isclose(xy[0], Ho) & (xy[1] >= Ho - tol))
    | (np.isclose(xy[1], Ho)   & (xy[0] <= Ho + tol))
)
tag_outlet, tag_right, tag_bottom, tag_others = 1, 2, 3, 4
on_boundary = True # tag only boundary facets
mesh_tags = create_entity_markers(mesh, mesh.topology.dim-1,
                                  [(tag_outlet,marker_outlet,on_boundary),
                                   (tag_right,marker_right,on_boundary),
                                   (tag_bottom,marker_bottom,on_boundary),
                                   (tag_others,marker_others,on_boundary)])

plot_mesh(mesh, mesh_tags, 'canon4_mesh.png')

#===============================================================

# Mixed finite element spaces
u_el = element("Lagrange", mesh.basix_cell(), 2, shape=(mesh.geometry.dim,))
p_el = element("Lagrange", mesh.basix_cell(), 1)

W_el = mixed_element([u_el, p_el])
W = functionspace(mesh, W_el)
W0, W1 = W.sub(0), W.sub(1)
V, WV_map = W0.collapse()
P, WP_map = W1.collapse()

# =======================================================================

def get_dofs(tag):
    return fem.locate_dofs_topological(V=(W0, V), entity_dim=mesh.topology.dim-1, entities=mesh_tags.find(tag))

def bottom_velocity_profile(xy):
    return np.stack([np.ones(xy.shape[1]) * belt_u, np.zeros(xy.shape[1])], axis=0)

def zero_velocity(xy):
    return np.stack([np.zeros(xy.shape[1]), np.zeros(xy.shape[1])], axis=0)

def couette_velocity_profile(xy):
    return np.stack([belt_u * (1 - xy[1, :]/H), np.zeros(xy.shape[1])], axis=0)

def couette_poiseuille_velocity_profile(xy):
    return np.stack([belt_u * (1 - xy[1, :]/H) + G/(2 * mu) * xy[1, :] * (H - xy[1, :]), np.zeros(xy.shape[1])], axis=0)

# inlet velocity profile (couette flow)'
inlet_velocity_profile = Function(V)
inlet_velocity_profile.interpolate(couette_poiseuille_velocity_profile)
bc_inlet = fem.dirichletbc(inlet_velocity_profile, dofs=get_dofs(tag_right), V=W0)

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

# collect dirichlet boundary conditions
bcs = [bc_belt, bc0, bc_inlet]

# =======================================================================

# Define variational problem
(v, q) = ufl.TestFunctions(W)
u_p = fem.Function(W)
u, p = ufl.split(u_p)

# integration meshs
dx = Measure('dx', domain=mesh)
ds = Measure('ds', domain=mesh, subdomain_data=mesh_tags)

# Constants 
mu = fem.Constant(mesh, PETSc.ScalarType(mu)) # Dynamic viscosity [Pa·s] - superheated steam
g = fem.Constant(mesh, PETSc.ScalarType((0.0, -9.81))) # Gravity vector pointing downwards
patm = fem.Constant(mesh, PETSc.ScalarType(p_atm)) # outlet traction
M = fem.Constant(mesh, PETSc.ScalarType(0.01801528)) # Molar mass of water [kg/mol]
R = fem.Constant(mesh, PETSc.ScalarType(8.314462618)) # Universal gas constant [J/(mol·K)]
p_in = fem.Constant(mesh, PETSc.ScalarType(101325.0)) # Inlet pressure [Pa] (1 atm)
T = fem.Constant(mesh, PETSc.ScalarType(T_in)) # Temperature [K]

rho = p_in * M / (R * T) # density using ideal gas law
nu = mu / rho # Kinematic viscosity

def epsilon(u):
    return sym(nabla_grad(u))

# # Step 1: Solve Stokes (no convection) for initial guess
# F_stokes = (
#       dot(q, div(u)) * dx
#     - dot(div(v), p) * dx
#     + inner(2*nu*epsilon(u), epsilon(v)) * dx
#     - patm * dot(v, n) * ds(tag_outlet)
# )
# J_stokes = ufl.derivative(F_stokes, u_p, ufl.TrialFunction(W))
# stokes_problem = fem.petsc.NonlinearProblem(
#     F_stokes, u_p, bcs=bcs, J=J_stokes,
#     petsc_options={"snes_type":"newtonls","ksp_type":"preonly",
#                    "pc_type":"lu","pc_factor_mat_solver_type":"mumps"},
#     petsc_options_prefix="canon4_"
# )
# u_old = fem.Function(V, name="u_old") # for tau later
# print("Solving Stokes problem for initial guess...")
# wh = stokes_problem.solve()  # u_p now holds a physically reasonable Stokes solution
# plot_contours(wh, mesh, 'canon4_contours_stokes.png')
# print("Stokes problem solved.")

# --- Original Galerkin Terms ---
LHS_galerkin = (
    rho * inner(dot(u, nabla_grad(u)), v) * dx
    + dot(q, div(u)) * dx
    - dot(div(v), p) * dx
    + inner(2 * nu * epsilon(u), epsilon(v)) * dx
)

RHS_galerkin = patm * dot(v, n) * ds(tag_outlet) + dot(rho * g, v) * dx

# Momentum residual
residual = (
    rho * dot(u, nabla_grad(u))
    + grad(p)
    - div(2 * nu * epsilon(u)) - rho * g
)

# u_old.x.array[:] = u_p.sub(0).collapse().x.array # using static Stokes solution for tau computation
# # Stabilization parameter
# u_norm = sqrt(dot(u_old, u_old) + 1e-12)

# Stabilization parameter
u_norm = sqrt(dot(u, u) + 1e-12)

tau = 1.0 / sqrt(
    (2.0 * u_norm / h)**2
    + (4.0 * nu / h**2)**2
)

tau_supg = tau
tau_pspg = tau

# Grad-div parameter
gamma = 2.0 * h**2 / nu      # similar to paper

# SUPG
LHS_supg = tau_supg * dot(
    residual,
    rho * dot(u, nabla_grad(v))
) * dx

# PSPG
LHS_pspg = tau_pspg * dot(
    grad(q),
    residual
) * dx

# Grad-div
LHS_graddiv = gamma * div(u) * div(v) * dx

LHS = (
    LHS_galerkin
    # + LHS_supg
    # + LHS_pspg
    # + LHS_graddiv
)

RHS = RHS_galerkin

# reformulate as F(u,p;v,q) = 0 for nonlinear solver
F = LHS - RHS # fem.petsc.NonlinearProblem solves F(u,v) = 0
J = ufl.derivative(F, u_p, ufl.TrialFunction(W)) # Jacobian for Newton's method

problem = fem.petsc.NonlinearProblem(F, u_p , bcs=bcs, J=J,
                                    petsc_options={
        "snes_type": "newtonls",
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps"   
    },
    petsc_options_prefix=f"canonproject/{name}_")

print("Solving the problem...")
wh = problem.solve()
print("Problem solved.")
# Extract velocity and pressure for output and visualization
u_out, p_out = fem.Function(V, name='Velocity'), fem.Function(P, name='Pressure')
u_out.x.array[:] = u_p.x.array[WV_map]
p_out.x.array[:] = u_p.x.array[WP_map]

# Compute the volumetric flow rate over the outlet directly
flux_form = fem.form(dot(u_out, n) * ds(tag_outlet))
flux = mesh.comm.allreduce(fem.assemble_scalar(flux_form), op=MPI.SUM)

# flux at inlet
inlet_flux_form = fem.form(dot(inlet_velocity_profile, n) * ds(tag_right))
inlet_flux = mesh.comm.allreduce(fem.assemble_scalar(inlet_flux_form), op=MPI.SUM)

print(f"Computed flux at the outlet (integrated): {flux} m^2/s")
print(f"Computed flux at the inlet (integrated): {np.abs(inlet_flux)} m^2/s")
print(f"Difference between inlet and outlet flux: {np.abs(inlet_flux) - flux} m^2/s")

flux = plot_outlet_velocity_profile(u_out, mesh, Ho, 'canon4_outlet_velocity.png')
plot_contours(wh, mesh, 'canon4_contours.png')
print(f"Computed flux at the outlet: {flux} m^2/s")
print("if we assume a meter in the z direction \n")
print(f"Computed volumetric flow rate at the outlet: {flux*1e3} L/s")