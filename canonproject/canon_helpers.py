# imports
from mpi4py import MPI
import pyvista # For parallel computing. Must be loaded first to properly initialize other modules
import dolfinx
import matplotlib.pyplot as plt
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

def create_canon_gmsh_model_design(dim: int, Ho: float, L: float, H: float, mesh_order: int, h: float):

    model_rank = 0 # CPU core on which to generate the mesh
    if not gmsh.is_initialized():
        gmsh.initialize()
    gmsh.clear()
    if MPI.COMM_WORLD.rank == model_rank:
        main_rectangle = gmsh.model.occ.addRectangle(0, 0, 0, L, H)
        cutout1 = gmsh.model.occ.addRectangle(0, Ho, 0, Ho, Ho)
        cutout2 = gmsh.model.occ.addRectangle(0, 6*Ho, 0, Ho, H-6*Ho)

        gmsh.model.occ.cut(
            [(dim, main_rectangle)],
            [(dim, cutout1), (dim, cutout2)]
        )

        gmsh.model.occ.synchronize()

        mesh_entities = gmsh.model.getEntities(dim=dim)
        gmsh.model.addPhysicalGroup(mesh_entities[0][0], [mesh_entities[0][1]])

    # meshsize
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)

        
    # Generate the mesh
    gmsh.model.mesh.generate(dim)
    gmsh.model.mesh.setOrder(mesh_order)

    return gmsh.model

def create_canon_gmsh_model(dim: int, Ho: float, L: float, H: float, mesh_order: int, h: float):

    model_rank = 0 # CPU core on which to generate the mesh
    if not gmsh.is_initialized():
        gmsh.initialize()
    gmsh.clear()
    if MPI.COMM_WORLD.rank == model_rank:
        main_rectangle = gmsh.model.occ.addRectangle(0, 0, 0, L, H)
        cutout = gmsh.model.occ.addRectangle(0, Ho, 0, Ho, H-Ho)
        gmsh.model.occ.cut([(dim, main_rectangle)], [(dim, cutout)])
        gmsh.model.occ.synchronize()

        mesh_entities = gmsh.model.getEntities(dim=dim)
        gmsh.model.addPhysicalGroup(mesh_entities[0][0], [mesh_entities[0][1]])

    # meshsize
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)

        
    # Generate the mesh
    gmsh.model.mesh.generate(dim)
    gmsh.model.mesh.setOrder(mesh_order)

    return gmsh.model

def create_canon_gmsh_model_var(dim: int, Ho: float, L: float, H: float, mesh_order: int, h_min: float, coarsening_level: float):
    """ Creates a gmsh model of the canon geometry with variable mesh size, refined near the corners.
    h_max = h_min (1 + coarsening_level) at the corners, and transitions to h_min away from the corners.
    """
    model_rank = 0 # CPU core on which to generate the mesh
    if not gmsh.is_initialized():
        gmsh.initialize()
    gmsh.clear()
    if MPI.COMM_WORLD.rank == model_rank:
        main_rectangle = gmsh.model.occ.addRectangle(0, 0, 0, L, H)
        cutout = gmsh.model.occ.addRectangle(0, Ho, 0, Ho, H-Ho)
        gmsh.model.occ.cut([(dim, main_rectangle)], [(dim, cutout)])
        gmsh.model.occ.synchronize()

        mesh_entities = gmsh.model.getEntities(dim=dim)
        gmsh.model.addPhysicalGroup(mesh_entities[0][0], [mesh_entities[0][1]])

    # meshsize
    corners = [(0, 0), (L, 0), (L, H), (0, H), (Ho/2, Ho), (0, Ho)]

    corner_fields = []

    norm = L**2 + H**2

    for corner in corners:
        field = gmsh.model.mesh.field.add("MathEval")


        expr = (
            f"{h_min} + {coarsening_level} * "
            f"(((x-{corner[0]})^2 + (y-{corner[1]})^2)/{norm})"
        )

        gmsh.model.mesh.field.setString(field, "F", expr)
        corner_fields.append(field)

    meshsize_min = gmsh.model.mesh.field.add("Min")
    gmsh.model.mesh.field.setNumbers(meshsize_min, "FieldsList", corner_fields)
    gmsh.model.mesh.field.setAsBackgroundMesh(meshsize_min)

        
    # Generate the mesh
    gmsh.model.mesh.generate(dim)
    gmsh.model.mesh.setOrder(mesh_order)

    return gmsh.model

# plot mesh
def plot_mesh(mesh, mesh_tags, filename):
    p4d.set_interactive(False)
    p4d.plot(mesh, clear_plotter=True) # Plot mesh, starting with a cleared plotting canvas
    plotter = p4d.plot(mesh_tags, mesh=mesh)
    plotter.screenshot(f'./canonproject/output/{filename}')

def compute_flux_at_x(u, n, mesh_tags, tag_outlet):
    # Compute the flux at the outlet by integrating u·n over the outlet boundary
    ds = Measure("ds", domain=u.function_space.mesh, subdomain_data=mesh_tags)
    flux = assemble(dot(u, n) * ds(tag_outlet))
    return flux

from PIL import Image

def save_gif(png_paths, gif_path, duration=500, loop=0):
    """Combine a list of PNG paths into an animated GIF."""
    frames = [Image.open(p) for p in png_paths]
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration,   # ms per frame
        loop=loop,           # 0 = loop forever
    )
    print(f"GIF saved → {gif_path}")

def plot_outlet_velocity_profile(u_out, mesh, H, filename):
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
    plt.xlabel("Velocity ux [m/s]")
    plt.ylabel("y [mm]")
    plt.title("Velocity Profile at Outlet")
    plt.grid(True)
    plt.savefig(f'./canonproject/output/{filename}')

    # compute and return the flux at the outlet
    flux = np.trapezoid(ux, points_on_proc[:, 1])
    return flux



def plot_contours(wh, mesh, filename):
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
            f"./canonproject/output/{filename}",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(f"Saved contour plot: {filename}")

