"""
This example script illustrates:
- Simplest FEniCS usecase
- Error convergence study
"""

from mpi4py import MPI # For parallel computing. Must be loaded first to properly initialize other modules
import dolfinx
from dolfinx import fem  # The python front-end to FEniCSx' FEM routines
import numpy as np
import ufl  # Unified Form Language: FEniCS' python module for writing weak forms
from ufl import dx, grad, inner
import pyvista4dolfinx as p4d  # Easy plotting of Dolfinx objects
from scifem import create_entity_markers # Helper tools for dolfinx


source_function = lambda xy: 2*np.pi**2*ufl.sin(np.pi*xy[0])*ufl.sin(np.pi*xy[1])
true_solution = lambda xy: ufl.sin(np.pi*xy[0])*ufl.sin(np.pi*xy[1])

def solve_problem(N, P=1):
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD,N,N)

    # Mark the entire domain boundary
    marker_all = lambda xy: np.ones_like(xy[0])
    tag_bdy = 1
    on_boundary = True # Forces that only boundary facets are tagged
    mesh_tags = create_entity_markers(mesh, mesh.topology.dim-1, [(tag_bdy,marker_all,on_boundary)])

    # Finite element space of linear Lagrangian basis functions
    V = fem.functionspace(mesh, ("Lagrange", P))
    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)

    # External data (boundary and volume)
    xy = ufl.SpatialCoordinate(mesh)
    f = source_function(xy)
    exact_expr = fem.Expression(true_solution(xy), V.element.interpolation_points)
    u_bc = fem.Function(V)
    u_bc.interpolate(exact_expr)

    # Weak formulation
    a = inner(grad(u), grad(v)) * dx
    L = inner(f, v) * dx

    # Dirichlet boundary conditions
    dofs_bdy = fem.locate_dofs_topological(V=V, entity_dim=mesh.topology.dim-1, entities=mesh_tags.find(tag_bdy))
    bc = fem.dirichletbc(u_bc, dofs=dofs_bdy)

    # Solve the problem
    problem = fem.petsc.LinearProblem(a, L, bcs=[bc], petsc_options={"ksp_type": "preonly", "pc_type": "lu"}, petsc_options_prefix="demo01_")
    uh = problem.solve()
    
    return uh, u_bc


def compute_L2_error(N, P=1):
    # Solve for the FEM approximation
    uh, _ = solve_problem(N,P)
    mesh = uh.function_space.mesh
    xy = ufl.SpatialCoordinate(mesh)

    # Obtain true solution and fem approximation on refined mesh
    V_exact = fem.functionspace(mesh, ("Lagrange", P+3)) # Create higher order function space
    u_true, uh_ = fem.Function(V_exact), fem.Function(V_exact)
    u_true.interpolate( fem.Expression(true_solution(xy), V_exact.element.interpolation_points) )
    uh_.interpolate(uh)

    # Compute the L2 error
    error_field = u_true-uh_
    error = fem.form(ufl.inner(error_field, error_field) * dx)
    error_value = fem.assemble_scalar(error)
    error_value = mesh.comm.allreduce(error_value, op=MPI.SUM) # In case of parallel computation, sum values from different cores

    return float(np.sqrt(error_value))


if __name__ == "__main__":
    # Polynomial order of approximation
    P = 1

    # Show an example solution
    uh_example, u_true_coarse = solve_problem(5,P)
    p4d.set_interactive(False)
    plotter = p4d.Plotter(shape=(1, 2))
    p4d.plot(uh_example, name="u_h", warp=True, plotter=plotter, subplot=(0,0))
    p4d.plot(u_true_coarse, name="u", warp=True, plotter=plotter, subplot=(0,1))
    plotter.screenshot('./output/demo01_solution.png')

    # Compute errors for span of element numbers
    elements_in_x = [4,8,16,32,64]
    L2_errors = [ compute_L2_error(N,P=P) for N in elements_in_x ]
    orders = [ float(np.log(e1/e2)/np.log(N2/N1)) for e1,e2,N1,N2 in zip(L2_errors[:-1],L2_errors[1:],elements_in_x[:-1],elements_in_x[1:])]

    # Output results
    print(f"{elements_in_x = }")
    print(f"{L2_errors = }")
    print(f"{orders = }")

    # Save convergence plot
    from matplotlib import pyplot as plt
    plt.loglog(elements_in_x,L2_errors, '-x')
    plt.xlabel('$1/h$')
    plt.ylabel('$e_{L2}$')
    plt.savefig("./output/demo01_convergence.png")
    
    print("Script finished successfully. Figures and solution output can be found in the output/ folder.")