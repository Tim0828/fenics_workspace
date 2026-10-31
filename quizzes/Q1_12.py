from mpi4py import MPI # For parallel computing. Must be loaded first to properly initialize other modules
from dolfinx import fem, io  # The python front-end to FEniCSx' FEM routines
import gmsh  # For creating meshes
from petsc4py import PETSc
import numpy as np
import ufl  # Unified Form Language: FEniCS' python module for writing weak forms
from ufl import Measure, div, inner, dot, sym, nabla_grad, grad, outer, FacetNormal, ds, dx
from basix.ufl import element, mixed_element
import pyvista4dolfinx as p4d  # Easy plotting of Dolfinx objects
from scifem import create_entity_markers # Helper tools for dolfinx
import matplotlib.pyplot as plt



def q112(h, save_plot=False):
    # Problem parameters
    k_val   = 4.0
    h_size  = h             # characteristic mesh size
    cx, cy  = 0.25, 0.75    # exclusion centre
    we      = 0.3            # width of exclusion
    p = 1 # mesh order

    true_solution = lambda xy: 1 + ufl.cos(xy[0]-2)*ufl.cos(2*xy[1]-3)
    source_function = lambda xy: 20*ufl.cos(xy[0]-2)*ufl.cos(2*xy[1]-3)

    # --- Mesh
    gmsh.initialize()
    gmsh.option.setNumber("Mesh.MeshSizeMin", h_size)
    gmsh.option.setNumber("Mesh.MeshSizeMax", h_size)

    big_square = gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)
    hole = gmsh.model.occ.addRectangle(cx-we/2, cy-we/2, 0, we, we)
    gmsh.model.occ.cut([(2, big_square)], [(2, hole)])
    gmsh.model.occ.synchronize()

    domain_entities = gmsh.model.getEntities(dim=2)
    gmsh.model.addPhysicalGroup(domain_entities[0][0], [domain_entities[0][1]])

    gmsh.model.mesh.generate(2)
    gmsh.model.mesh.setOrder(p)

    # Transferring gmsh model to dolfinx mesh
    mesh_data = io.gmsh.model_to_mesh(gmsh.model, MPI.COMM_WORLD, rank=0, gdim=2)
    mesh = mesh_data.mesh
    n = FacetNormal(mesh)

    # Markers for marking the different relevant boundaries
    marker_outer = lambda xy: np.isclose(xy[0], 0.0) | np.isclose(xy[0], 1.0) | np.isclose(xy[1], 0.0) | np.isclose(xy[1], 1.0)
    marker_hole = lambda xy: np.isclose(xy[0], cx-we/2) | np.isclose(xy[0], cx+we/2) | np.isclose(xy[1], cy-we/2) | np.isclose(xy[1], cy+we/2) # type: ignore

    # The MeshTags object holds information on which facets or elements to tag with that tag.
    tag_outer, tag_hole = 1, 2
    on_boundary = True # Ensures that only boundary facets are tagged (although the markers above are sufficiently exact)
    mesh_tags = create_entity_markers(mesh, mesh.topology.dim-1, [(tag_outer, marker_outer, on_boundary), (tag_hole, marker_hole, on_boundary)])

    # Visual inspection
    p4d.set_interactive(False)
    p4d.plot(mesh, clear_plotter=True) # Plot mesh, starting with a cleared plotting canvas
    plotter = p4d.plot(mesh_tags, mesh=mesh)
    plotter.screenshot('./output/Q1_12_mesh.png')

    # FE space
    V  = fem.functionspace(mesh, ("Lagrange", p))
    T  = ufl.TrialFunction(V)
    w  = ufl.TestFunction(V)
    
    xy = ufl.SpatialCoordinate(mesh)
    s  = source_function(xy)

    # Dirichlet BC
    exact_expr = fem.Expression(true_solution(xy), V.element.interpolation_points)
    T_bc = fem.Function(V)
    T_bc.interpolate(exact_expr) # type: ignore
    dofs_D = fem.locate_dofs_topological(
        V=V, entity_dim=mesh.topology.dim - 1,
        entities=mesh_tags.find(tag_hole)
    )
    bc = fem.dirichletbc(T_bc, dofs=dofs_D)

    # Neumann BC
    n   = ufl.FacetNormal(mesh)

    # Analytical gradient of exact solution
    dT_dx1 = -ufl.sin(xy[0] - 2) * ufl.cos(2*xy[1] - 3)
    dT_dx2 = -2 * ufl.cos(xy[0] - 2) * ufl.sin(2*xy[1] - 3)

    n      = ufl.FacetNormal(mesh)
    g_N    = -k_val * (dT_dx1 * n[0] + dT_dx2 * n[1])   # scalar, exact
    
    ds_N = ds(subdomain_data=mesh_tags, subdomain_id=tag_outer)

    #weak form

    a = k_val * inner(grad(T), grad(w)) * dx
    L = inner(s, w) * dx + inner(g_N, w) * ds_N

    # --- solve
    problem = fem.petsc.LinearProblem(
        a, L, bcs=[bc],
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
        petsc_options_prefix="q112_"
    )
    Th = problem.solve()
    Th.name = "T^h"

    if save_plot:
        p4d.set_interactive(False)
        plotter = p4d.Plotter(shape=(1, 2))
        p4d.plot(Th,  name="T^h (FEM)", warp=False, show_mesh=True,  plotter=plotter, subplot=(0, 0))
        p4d.plot(T_bc, name="T (exact)", warp=False, show_mesh=False, plotter=plotter, subplot=(0, 1))
        plotter.screenshot("./output/Q1_12_solutions.png")

        plotter2 = p4d.Plotter()
        p4d.plot(Th,  name="T^h (FEM)", warp=False, show_mesh=True,  plotter=plotter2)
        plotter2.screenshot("./output/Q1_12_solution.png")

        
    V_ex  = fem.functionspace(mesh, ("Lagrange", 1 + 3))
    T_ex  = fem.Function(V_ex)
    Th_ex = fem.Function(V_ex)

    T_ex.interpolate(fem.Expression(true_solution(xy), V_ex.element.interpolation_points))
    Th_ex.interpolate(Th)

    err_field = T_ex - Th_ex
    err_form_L2 = fem.form(inner(err_field, err_field) * dx)
    err_form_H1_semi = fem.form(inner(grad(err_field), grad(err_field)) * dx)
    err_val_L2 = mesh.comm.allreduce(fem.assemble_scalar(err_form_L2), op=MPI.SUM)
    err_val_H1_semi = mesh.comm.allreduce(fem.assemble_scalar(err_form_H1_semi), op=MPI.SUM)
    
    H1_error = np.sqrt(err_val_L2 + err_val_H1_semi)
    
    gmsh.finalize()

    return H1_error 

h_grid = np.linspace(0.01, 1, 10)
errors = []
for h in h_grid:
    error = q112(h)
    errors.append(error)
    print(f"h={h:.3f}, H1 error={error:.3e}")

plt.figure()
plt.plot(h_grid, errors, marker='o')
plt.xlabel('Mesh size h')
plt.ylabel('H1 error')
plt.title('H1 error vs mesh size, expected convergence rate ~ h')

save_path = './output/Q1_12_convergence.png'
plt.savefig(save_path)
print(f"Convergence plot saved to {save_path}")