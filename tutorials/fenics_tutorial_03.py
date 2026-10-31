"""
This example script illustrates:
- The implementation of mixed formulations
"""

from mpi4py import MPI # For parallel computing. Must be loaded first to properly initialize other modules
from dolfinx import fem, io  # The python front-end to FEniCSx' FEM routines
import gmsh  # For creating meshes
import numpy as np
import ufl  # Unified Form Language: FEniCS' python module for writing weak forms
from ufl import Measure, div, inner, dot
from basix.ufl import element, mixed_element
import pyvista4dolfinx as p4d  # Easy plotting of Dolfinx objects
from scifem import create_entity_markers # Helper tools for dolfinx


# Simulation case specification
domain_parameters = {
    'L' : 1.4,  # Length
        'H' : 0.4,  # Height
            'c_x' : 0.2,  # x location of obstacle center
                'r' : 0.05,  # Radius of obstacle
                }
mesh_parameters = {
"refinement_level" : 2, # Higher value finer mesh
"mesh_order" : 2, # Polynomial order of the spatial approximation of geometry
"P": 2, # Polynomial order of the FEM approximation space
}
volume_source = lambda xy: 0
boundary_flux = lambda xy: 1000*ufl.sin(np.pi/domain_parameters['H']*xy[1])
boundary_value = lambda xy: ufl.conditional(condition = ufl.lt(xy[0],domain_parameters['L']/2), true_value = 275, false_value = 373)

# Geometrical model creation with gmsh
def create_gmsh_model(L,H,c_x,r,refinement_level=1,mesh_order=1,**kwargs):
        dim = 2 # Geometrical dimension
        model_rank = 0 # CPU core on which to generate the mesh

        gmsh.initialize()
        if MPI.COMM_WORLD.rank == model_rank:
                rectangle = gmsh.model.occ.addRectangle(0, 0, 0, L, H)
                obstacle = gmsh.model.occ.addDisk(c_x, H/2, 0, r, r)
                gmsh.model.occ.cut([(dim, rectangle)], [(dim, obstacle)])
                gmsh.model.occ.synchronize()

                domain_entities = gmsh.model.getEntities(dim=dim)
                gmsh.model.addPhysicalGroup(domain_entities[0][0], [domain_entities[0][1]])

                # Define the variation of the meshsize
                meshsize_left_right = gmsh.model.mesh.field.add("MathEval")
                gmsh.model.mesh.field.setString(meshsize_left_right, "F", f"({H/5}*(4*(x/{L})^2+1))/{refinement_level}")  # Quadratic increase from H/5/refinement_level left to H/refinement_level right
                meshsize_circle = gmsh.model.mesh.field.add("MathEval")
                gmsh.model.mesh.field.setString(meshsize_circle, "F", f"{r}/4*( (x-{c_x})^2 + (y-{H/2})^2 )/{r**2}/{refinement_level}")  # Quadratic increase from r/4/refinement_level at the circle boundary
                meshsize_min = gmsh.model.mesh.field.add("Min")
                gmsh.model.mesh.field.setNumbers(meshsize_min, "FieldsList", [meshsize_left_right,meshsize_circle])
                gmsh.model.mesh.field.setAsBackgroundMesh(meshsize_min)

                # Generate the model
                gmsh.model.mesh.generate(dim)
                gmsh.model.mesh.setOrder(mesh_order)

        return gmsh.model

# Transferring gmsh model to dolfinx mesh
gmsh_model = create_gmsh_model(**domain_parameters, **mesh_parameters)
mesh_data = io.gmsh.model_to_mesh(gmsh_model, MPI.COMM_WORLD, rank=0, gdim=2)
mesh = mesh_data.mesh
n = ufl.FacetNormal(mesh)

# Markers for marking the different relevant boundaries
marker_left = lambda xy: np.isclose(xy[0], 0.0)
marker_right = lambda xy: np.isclose(xy[0], domain_parameters['L'])
marker_horizontal = lambda xy: np.isclose(xy[1], 0.0) | np.isclose(xy[1], domain_parameters['H'])
marker_circle = lambda xy: np.isclose((xy[0]-domain_parameters['c_x'])**2 + (xy[1]-domain_parameters['H']/2)**2 - domain_parameters['r']**2, 0.0)

# The MeshTags object holds information on which facets or elements to tag with that tag.
tag_left, tag_right, tag_horizontal, tag_circle = 1, 2, 3, 4
on_boundary = True # Ensures that only boundary facets are tagged (although the markers above are sufficiently exact)
mesh_tags = create_entity_markers(mesh, mesh.topology.dim-1, 
[(tag_left,marker_left,on_boundary),
(tag_right,marker_right,on_boundary),
(tag_horizontal,marker_horizontal,on_boundary),
(tag_circle,marker_circle,on_boundary)])

# Visual inspection
p4d.set_interactive(False)
p4d.plot(mesh, clear_plotter=True) # Plot mesh, starting with a cleared plotting canvas
plotter = p4d.plot(mesh_tags, mesh=mesh)
plotter.screenshot('./output/demo03_mesh.png')

# Mixed finite element spaces
Q_el = element("BDM", mesh.basix_cell(), mesh_parameters['P'])
V_el = element("DG", mesh.basix_cell(), mesh_parameters['P'] - 1)
W_el = mixed_element([Q_el, V_el])
W = fem.functionspace(mesh, W_el)
(sigma, u) = ufl.TrialFunctions(W)
(tau, v) = ufl.TestFunctions(W)

# Extract the two subspaces from the mixed space, for easy access later on
W0 = W.sub(0)
W1 = W.sub(1)
Q, WQ_map = W0.collapse()
V, WV_map = W1.collapse()

# Integration domains
dx = Measure('dx',domain=mesh)
ds = Measure('ds',domain=mesh, subdomain_data=mesh_tags)

# External data (boundary and volume)
xy = ufl.SpatialCoordinate(mesh)
f = volume_source(xy)
g = boundary_flux(xy)
h = boundary_value(xy)
sigma_left = fem.Function(Q)
sigma_left.interpolate(fem.Expression(ufl.as_vector([g,0]), Q.element.interpolation_points))
sigma_horizontal = fem.Function(Q) # Zero

# Weak formulation
a = inner(sigma, tau) * dx - inner(u, div(tau)) * dx - inner(v, div(sigma)) * dx
L = -inner(f, v) * dx - dot(tau, n) * h * ds(tag_right) - dot(tau,n) * h * ds(tag_circle)

# Dirichlet boundary conditions
def get_dofs(tag):
        return fem.locate_dofs_topological(V=(W0, Q), entity_dim=mesh.topology.dim-1, entities=mesh_tags.find(tag))
bc_left = fem.dirichletbc(sigma_left, dofs=get_dofs(tag_left), V=W0)
bc_horizontal = fem.dirichletbc(sigma_horizontal, dofs=get_dofs(tag_horizontal), V=W0)

# Solve the problem
problem = fem.petsc.LinearProblem(a, L, bcs=[bc_left,bc_horizontal], petsc_options={"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}, petsc_options_prefix="demo03_")
w = problem.solve() # Mixed solution

# Separating the mixed solution for plotting
sigmah, uh = fem.Function(Q), fem.Function(V)
sigmah.x.array[:] = w.x.array[WQ_map]
uh.x.array[:] = w.x.array[WV_map]

# Plot solution
plotter = p4d.Plotter(shape=(1,2),window_size=[1800, 700])
p4d.plot(uh, name="Temperature", plotter=plotter, subplot=(0,0))
p4d.plot(sigmah, name="Heat flux", factor=1E-5, plotter=plotter, subplot=(0,1))
plotter.screenshot('./output/demo03_solution.png')

# Export solution for visualization in Paraview
with io.VTXWriter(mesh.comm, "./output/demo03_solution.bp", [uh]) as writer:
        writer.write(0.0)

print("Script finished successfully. Figures and solution output can be found in the output/ folder.")