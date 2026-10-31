"""
This is a more involved example, where we solve the time-dependent Navier-Stokes equations.
It is based on this benchmark problem: wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark2_re100.html
"""

from mpi4py import MPI # For parallel computing. Must be loaded first to properly initialize other modules
from dolfinx import fem, io  # The python front-end to FEniCSx' FEM routines
from dolfinx.plot import vtk_mesh
import gmsh  # For creating meshes
from petsc4py import PETSc
import numpy as np
import ufl  # Unified Form Language: FEniCS' python module for writing weak forms
from ufl import Measure, div, inner, dot, sym, nabla_grad, grad, outer, FacetNormal
from basix.ufl import element, mixed_element
import pyvista4dolfinx as p4d  # Easy plotting of Dolfinx objects
import pyvista as pv
from PIL import Image
from scifem import create_entity_markers # Helper tools for dolfinx


nu = 0.001 # Kinematic viscosity
dt = 0.01 # Time-step size
T = 5  # Final time
domain_parameters = {
    'L' : 2.2,  # Length
    'H' : 0.41,  # Height
    'c_x' : 0.2,  # x location of obstacle center
    'c_y' : 0.2,  # xy location of obstacle center
    'r' : 0.05,  # Radius of obstacle
}
mesh_parameters = {
    "refinement_level" : 2, # Higher value finer mesh
    "mesh_order" : 2, # Polynomial order of the spatial approximation of geometry
    "P": 2, # Polynomial order of the FEM approximation space
}
def inflow(xy):
    values = np.zeros((2,xy.shape[1]))
    values[0] = 1.5 * xy[1] * (0.41 - xy[1]) / (0.205**2)
    return values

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

        mesh_entities = gmsh.model.getEntities(dim=dim)
        gmsh.model.addPhysicalGroup(mesh_entities[0][0], [mesh_entities[0][1]])

        # Define the variation of the meshsize
        meshsize_left_right = gmsh.model.mesh.field.add("MathEval")
        gmsh.model.mesh.field.setString(meshsize_left_right, "F", f"({H/5}*((x/{L})+1))/{refinement_level}")  # Linear increase from H/5/refinement_level left to H/refinement_level right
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
n = FacetNormal(mesh)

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
plotter.screenshot('./output/demo04_mesh.png')

# Mixed finite element spaces
Ve = element("Lagrange", mesh.basix_cell(), mesh_parameters['P'], shape=(mesh.geometry.dim,))
Qe = element("Lagrange", mesh.basix_cell(), mesh_parameters['P']-1) # Taylor-Hood pair: P/P-1
W_el = mixed_element([Ve, Qe])
W = fem.functionspace(mesh, W_el)
W0 = W.sub(0)
W1 = W.sub(1)
V, WV_map = W0.collapse()
Q, WQ_map = W1.collapse()

# Integration meshs
dx = Measure('dx',domain=mesh)
ds = Measure('ds',domain=mesh, subdomain_data=mesh_tags)

# External data (boundary and volume)
u_inflow = fem.Function(V)
u_inflow.interpolate(inflow)
u_noslip = fem.Function(V) # Zero function

# Functions
w_trial = ufl.TrialFunction(W)
v, q = ufl.TestFunctions(W)
u_p = fem.Function(W)
u_new, p = ufl.split(u_p)
u_previous = fem.Function(V)

# Crank-Nicolson time-stepping
u = (u_new+u_previous)/2
dudt = (u_new-u_previous)/dt 

# Strain operator
def epsilon(u):
    return sym(nabla_grad(u))

# Weak formulation
F =   dot( dudt		     , v           )*dx \
  + inner( dot(u,nabla_grad(u)), v     )*dx \
+ dot( q              , div(u)         )*dx \
    - dot( div(v)         , p          )*dx \
  + inner( 2*nu*epsilon(u), epsilon(v) )*dx
    
# Dirichlet boundary conditions
def get_dofs(tag):
    return fem.locate_dofs_topological(V=(W0, V), entity_dim=mesh.topology.dim-1, entities=mesh_tags.find(tag))
bc_inflow = fem.dirichletbc(u_inflow, dofs=get_dofs(tag_left), V=W0)
bc_noslip_wall = fem.dirichletbc(u_noslip, dofs=get_dofs(tag_horizontal), V=W0)
bc_noslip_cylinder = fem.dirichletbc(u_noslip, dofs=get_dofs(tag_circle), V=W0)
bcs = [bc_inflow,bc_noslip_wall,bc_noslip_cylinder]

# Set up nonlinear problem
J = ufl.derivative(F,u_p,w_trial)
ns_problem = fem.petsc.NonlinearProblem(F,u_p,bcs=bcs,J=J, petsc_options={"snes_type": "newtonls","ksp_type": "preonly","pc_type": "lu","pc_factor_mat_solver_type": "mumps"}, petsc_options_prefix="demo4_")

# Output VTK
u_out, p_out = fem.Function(V, name='u'), fem.Function(Q, name='p')
u_file = io.VTXWriter(mesh.comm, f"output/demo4_u.bp", [u_out])
p_file = io.VTXWriter(mesh.comm, f"output/demo4_p.bp", [p_out])

cells, cell_types, points = vtk_mesh(V)
velocity_grid = pv.UnstructuredGrid(cells, cell_types, points)
velocity_grid["velocity"] = np.zeros((points.shape[0], 3), dtype=np.float64)
velocity_grid.set_active_vectors("velocity")
streamline_source = pv.Line(
    pointa=(0.01, 0.01, 0.0),
    pointb=(0.01, domain_parameters["H"] - 0.01, 0.0),
    resolution=30,
)
streamline_plotter = pv.Plotter(off_screen=True)
streamline_frames = []

def write_streamline_frame(u, time):
    values = np.zeros((points.shape[0], 3), dtype=np.float64)
    values[:, :mesh.geometry.dim] = u.x.array.reshape(
        points.shape[0], V.dofmap.index_map_bs
    )
    velocity_grid["velocity"] = values
    streamlines = velocity_grid.streamlines_from_source(
        streamline_source,
        vectors="velocity",
        integration_direction="forward",
        initial_step_length=0.1,
        min_step_length=0.01,
        max_step_length=0.2,
        max_steps=2000,
        terminal_speed=1e-5,
    )

    streamline_plotter.clear()
    streamline_plotter.add_mesh(velocity_grid, style="wireframe", opacity=0.15)
    streamline_plotter.add_mesh(streamlines.tube(radius=0.003), color="royalblue")
    streamline_plotter.add_text(
        f"Fluid streamlines, t = {time:.2f}", position="upper_edge", font_size=12
    )
    streamline_plotter.view_xy()
    streamline_frames.append(Image.fromarray(streamline_plotter.screenshot(return_img=True)))

# Time stepping
t = 0
tstep = 0
try:
    while t+0.5*dt < T:
        ns_problem.solve()
        u_out.x.array[:] = u_p.x.array[WV_map]
        p_out.x.array[:] = u_p.x.array[WQ_map]
        
        if tstep%10==0 :
            print(f"Solved for time {t:.2f}")

            # Export solution
            u_file.write(t)
            p_file.write(t)
            write_streamline_frame(u_out, t)

        # Prepare for next timestep
        u_previous.x.array[:] = u_p.x.array[WV_map]
        tstep += 1
        t += dt
finally:
    # Properly close the output files, even if the simulation fails
    u_file.close()
    p_file.close()
    streamline_plotter.close()
    if streamline_frames:
        streamline_frames[0].save(
            "output/demo04_streamlines.gif",
            save_all=True,
            append_images=streamline_frames[1:],
            duration=200,
            loop=0,
        )

    # Show final solution, even if simulation fails
    plotter = p4d.plot(u_out, name="Velocity", factor=0.2)
    plotter.screenshot('./output/demo04_solution.png')
    
print("Script finished successfully. Figures and solution output can be found in the output/ folder.")
