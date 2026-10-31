"""
Canon CBL assignment script
"""


from mpi4py import MPI # For parallel computing. Must be loaded first to properly initialize other modules
from dolfinx import fem, io  # The python front-end to FEniCSx' FEM routines
import gmsh  # For creating meshes
import numpy as np
import ufl  # Unified Form Language: FEniCS' python module for writing weak forms
from ufl import Measure, grad, inner
import pyvista4dolfinx as p4d  # Easy plotting of Dolfinx objects
import pyvista  # For advanced 3D visualization
from scifem import create_entity_markers # Helper tools for dolfinx
from ufl import div, dot, sym, nabla_grad
from basix.ufl import element, mixed_element
from dolfinx.io import VTKFile
from dolfinx.plot import vtk_mesh

# Simulation case specification
domain_parameters = {
    'L' : 2,  # Length
    'H' : 0.4,  # Total height
    'h' : 0.2,  # Height of the outlet
    'nu' : 0.001, # Kinematic viscosity
}
nu = 0.001
mesh_parameters = {
    "mesh_order" : 2, # Polynomial order of the spatial approximation of geometry
    "P": 2, # Polynomial order of the FEM approximation space
}

outlet_bound = lambda xy: ufl.conditional(
    condition = ufl.lt(xy[1], domain_parameters['h']), 
    true_value = True, false_value = False)
bottom_bound = lambda xy: ufl.conditional(
    condition = ufl.lt(xy[1], 1e-6), true_value = True, false_value = False)
right_bound = lambda xy: ufl.conditional(
    condition = ufl.gt(xy[0], domain_parameters['L']-1e-6), 
    true_value = True, false_value = False)
top_wall_bound = lambda xy: ufl.conditional(
    condition = ufl.gt(xy[1], domain_parameters['H']-1e-6), 
    true_value = True, false_value = False)
left_wall_bound = lambda xy: ufl.conditional(
    condition=ufl.And(ufl.lt(xy[0], 1e-6), ufl.gt(xy[1], domain_parameters['h']+1e-6)), 
    true_value=True, false_value=False
)
def create_gmsh_model(L,H,h,mesh_order=1, **kwargs):
    dim = 2 # Geometrical dimension
    model_rank = 0 # CPU core on which to generate the mesh

    gmsh.initialize()
    if MPI.COMM_WORLD.rank == model_rank:
        rectangle = gmsh.model.occ.addRectangle(0, 0, 0, L, H)
        rectangle2 = gmsh.model.occ.addRectangle(-h, 0, 0, h, h)
        gmsh.model.occ.synchronize()

        domain_entities = gmsh.model.getEntities(dim=dim)
        gmsh.model.addPhysicalGroup(dim, [ent[1] for ent in domain_entities])

        # meshsize refinement
        gmsh.option.setNumber("Mesh.MeshSizeMin", 0.01)
        gmsh.option.setNumber("Mesh.MeshSizeMax", 0.05)

        # Generate the model
        gmsh.model.mesh.generate(dim)
        gmsh.model.mesh.setOrder(mesh_order)

    return gmsh.model

# Transferring gmsh model to dolfinx mesh
gmsh_model = create_gmsh_model(**domain_parameters, **mesh_parameters)
mesh_data = io.gmsh.model_to_mesh(gmsh_model, MPI.COMM_WORLD, rank=0, gdim=2)
mesh = mesh_data.mesh
gmsh.finalize()

# Markers for marking the different relevant boundaries
# Using numpy conditions since these evaluate point coordinates directly
marker_left_wall = lambda xy: np.isclose(xy[0], -domain_parameters['h'])
marker_right_wall = lambda xy: np.isclose(xy[0], domain_parameters['L'])
marker_bottom = lambda xy: np.isclose(xy[1], 0.0)
marker_top = lambda xy: np.isclose(xy[1], domain_parameters['H'])
marker_outlet = lambda xy: np.isclose(xy[0], 0.0) & (xy[1] <= domain_parameters['h'])
marker_top_rect2 = lambda xy: np.isclose(xy[1], domain_parameters['h']) & (xy[0] > -domain_parameters['h'] - 1e-6) & (xy[0] < 1e-6)
marker_bottom_rect2 = lambda xy: np.isclose(xy[1], 0.0) & (xy[0] > -domain_parameters['h'] - 1e-6) & (xy[0] < 1e-6)

# Tags for each boundary
tag_left_wall, tag_right_wall, tag_bottom, tag_top, tag_outlet = 1, 2, 3, 4, 5
tag_top_rect2, tag_bottom_rect2 = 6, 7
on_boundary = True # Ensures that only boundary facets are tagged

# Create mesh tags
mesh_tags = create_entity_markers(mesh, mesh.topology.dim-1, 
                                  [(tag_left_wall, marker_left_wall, on_boundary),
                                   (tag_right_wall, marker_right_wall, on_boundary),
                                   (tag_bottom, marker_bottom, on_boundary),
                                   (tag_top, marker_top, on_boundary),
                                   (tag_outlet, marker_outlet, on_boundary),
                                   (tag_top_rect2, marker_top_rect2, on_boundary),
                                   (tag_bottom_rect2, marker_bottom_rect2, on_boundary)])

# Visual inspection
# Plot mesh with tags using pyvista4dolfinx
p4d.set_interactive(False)
p4d.plot(mesh, clear_plotter=True)
plotter = p4d.plot(mesh_tags, mesh=mesh)
plotter.screenshot('./output/canon0_mesh.png')

Ve = element("Lagrange", mesh.basix_cell(), mesh_parameters['P'], shape=(mesh.geometry.dim,))
Qe = element("Lagrange", mesh.basix_cell(), mesh_parameters['P']-1)
W_el = mixed_element([Ve, Qe])
W = fem.functionspace(mesh, W_el)

W0, W1 = W.sub(0), W.sub(1)
V, WV_map = W0.collapse()
Q, WQ_map = W1.collapse()

# --- 2. Definition of Boundary Condition Values ---
# Prescribed bottom velocity (e.g., constant horizontal velocity v_x = 1.0)
def bottom_velocity(xy):
    values = np.zeros((2, xy.shape[1]))
    values[0] = -4.0/3.0
    return values

def right_velocity(xy):
    values = np.zeros((2, xy.shape[1]))
    y = xy[1]
    H, nu = domain_parameters['H'], domain_parameters['nu']
    values[0] = -1.0/(2*nu)*y**2 + (4.0/(3*H) + H/(2*nu))*y - 4.0/3.0
    return values

u_bottom = fem.Function(V)
u_bottom.interpolate(bottom_velocity)

u_right = fem.Function(V)
u_right.interpolate(right_velocity)

u_noslip = fem.Function(V) # Zero vector function for the rigid walls

# --- 3. Apply Dirichlet Boundary Conditions ---
def get_dofs(tag, function_space):
    return fem.locate_dofs_topological(V=function_space, entity_dim=mesh.topology.dim-1, entities=mesh_tags.find(tag))

# u=0 at left wall and top wall
bc_left_wall = fem.dirichletbc(u_noslip, dofs=get_dofs(tag_left_wall, (W0, V)), V=W0)
bc_top_wall = fem.dirichletbc(u_noslip, dofs=get_dofs(tag_top, (W0, V)), V=W0)

# Prescribed velocity at bottom
bc_bottom = fem.dirichletbc(u_bottom, dofs=get_dofs(tag_bottom, (W0, V)), V=W0)
bc_right_wall = fem.dirichletbc(u_right, dofs=get_dofs(tag_right_wall, (W0, V)), V=W0)

# Natural Neumann boundary condition (p=0, zero-traction) happens implicitly at the outlet and right bounding edges
bcs = [bc_left_wall, bc_top_wall, bc_bottom, bc_right_wall]

# --- 4. Weak formulation for Stationary Navier-Stokes ---
n = ufl.FacetNormal(mesh)
ds = ufl.Measure('ds', domain=mesh, subdomain_data=mesh_tags)

v, q = ufl.TestFunctions(W)
u_p = fem.Function(W) # Holds both u and p
u, p = ufl.split(u_p)
w_trial = ufl.TrialFunction(W) # Used to compute the Jacobian



def epsilon(u):
    return sym(nabla_grad(u))

# The stationary form (no (u_new - u_previous) / dt term)
F = (
    inner(dot(u, nabla_grad(u)), v) * ufl.dx
    + dot(q, div(u)) * ufl.dx
    - dot(div(v), p) * ufl.dx
    + inner(2 * nu * epsilon(u), epsilon(v)) * ufl.dx
    + 100.0 * dot(v, n) * ds(tag_outlet)
)

# --- 5. Solve the non-linear problem ---
J = ufl.derivative(F, u_p, w_trial)

# Using MUMPS direct solver for the Newton iterations
ns_problem = fem.petsc.NonlinearProblem(
    F, u_p, bcs=bcs, J=J, 
    petsc_options={"snes_type": "newtonls", "ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"},
    petsc_options_prefix="canon0_"
)

print("Solving stationary Navier-Stokes problem...")
ns_problem.solve()

# --- 6. Extract and Export Results ---
u_out, p_out = fem.Function(V, name='Velocity'), fem.Function(Q, name='Pressure')
u_out.x.array[:] = u_p.x.array[WV_map]
p_out.x.array[:] = u_p.x.array[WQ_map]

with io.VTXWriter(mesh.comm, f"output/canon0_u.bp", [u_out]) as u_file:
    u_file.write(0.0)
with io.VTXWriter(mesh.comm, f"output/canon0_p.bp", [p_out]) as p_file:
    p_file.write(0.0)


import matplotlib.pyplot as plt
import dolfinx

y_coords = np.linspace(0, domain_parameters['h'], 100)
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
plt.savefig('./output/canon0_velocity_profile.png')

# Plot velocity field with streamlines
cells, types, x = vtk_mesh(V)
num_dofs = x.shape[0]
gdim = mesh.geometry.dim

values = np.zeros((num_dofs, 3), dtype=np.float64)
values[:, :gdim] = u_out.x.array.reshape(num_dofs, V.dofmap.index_map_bs)

# Create a point cloud and add vector data
grid = pyvista.UnstructuredGrid(cells, types, x)
grid["vectors"] = values
grid.set_active_vectors("vectors")

# Create glyphs to show direction
glyphs = grid.glyph(orient="vectors", factor=0.01)

# Create streamlines
streamlines = grid.streamlines(
    vectors="vectors", source_radius=1, n_points=100
)

# Create plotter with streamlines
plotter = pyvista.Plotter(off_screen=True)
plotter.add_text("Velocity Field with Streamlines", position="upper_edge", font_size=14, color="black")
plotter.add_mesh(grid, style="wireframe", opacity=0.3)
plotter.add_mesh(glyphs, color="red", opacity=0.7)
plotter.add_mesh(streamlines.tube(radius=0.002), color="blue")
plotter.view_xy()
plotter.screenshot('./output/canon0_velocity.png')
print("Finished!")