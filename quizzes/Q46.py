import numpy as np
import matplotlib.pyplot as plt

run_simulation = False
plot = True
output_path = "./quizzes/output/"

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

def simulate(h):
    if not gmsh.isInitialized():
        gmsh.initialize()

    gmsh.clear()
    gmsh.model.add("stokes")

    dim = 2

    # define the geometry and mesh using gmsh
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

    return uh, u_ex

def calculate_H1_error(uh, u_ex):
    # Compute the H1 error
    error_L2 = fem.assemble_scalar(fem.form(inner(uh - u_ex, uh - u_ex) * dx))
    error_H1_semi = fem.assemble_scalar(fem.form(inner(grad(uh - u_ex), grad(uh - u_ex)) * dx))
    error_H1 = np.sqrt(error_L2 + error_H1_semi)
    return error_H1

if run_simulation:
    h_values = np.logspace(-0.5, -2.5, 5)  # Mesh sizes to test
    errors = []
    for h in h_values:
        uh, u_ex = simulate(h)
        error_H1 = calculate_H1_error(uh, u_ex)
        errors.append(error_H1)
        print(f"h: {h:.4e}, H1 error: {error_H1:.4e}")

    gmsh.finalize()
    np.savez(f'{output_path}Q46_errors.npz', h_values=h_values, errors=errors)

if plot:
    data = np.load(f'{output_path}Q46_errors.npz')
    h_values = data['h_values']
    errors = data['errors']
    # start at first error
    expected_errors = errors[0]/h_values[0]*h_values  # Scale the expected error to match the first computed error

    plt.figure()
    plt.loglog(h_values, errors, marker='o', label='H1 error')
    # the expected rate in the case that the exact solution would have been sufficiently smooth: error ~ h^p where p is the polynomial degree of the finite element space (here p=1)
    plt.loglog(h_values, expected_errors, linestyle='--', label='$h^1$ (expected rate if sufficiently smooth)')
    plt.loglog(h_values, (errors[0]/h_values[0]**(2/3)) *h_values**(2/3), linestyle='--', label='$h^{2/3}$ (observed rate)')
    plt.legend()
    plt.xlabel('Mesh size (h)')
    plt.ylabel('H1 error')
    plt.title('H1 error vs. mesh size')
    plt.xlim([h_values[0]*2, h_values[-1]/2])
    plt.grid(True, which="both", ls="--")
    plt.savefig(f'{output_path}Q46_error_convergence.png')
    plt.show()