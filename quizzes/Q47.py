"""
Adaptive Mesh Refinement for the L-shaped Domain Poisson Problem
================================================================
Strategy (per iteration):
  1. Solve  −Δu = 0  with exact Neumann data on the outer boundary and
     homogeneous Dirichlet data on the re-entrant corner edges.
  2. Compute the per-cell L2 error indicator
         η_K = ‖u_h − u_ex‖_{L2(K)}
     by assembling the squared error against DG0 test functions.
  3. Derive a locally optimal mesh-size field.  For P1 elements in 2D,
         η_K ≈ C · h_K²   ⟹   h_K_new = h_K · √(η_target / η_K)
     where η_target = (N_cells / N_target) · mean(η) ensures the rebuilt
     mesh contains roughly N_target elements.
  4. Scatter the per-cell sizes to mesh nodes (conservative min), write
     a Gmsh scalar-on-triangles (.pos) background-mesh file, and let
     Gmsh regenerate the geometry-fitted mesh from that size field.
  5. Repeat.
"""

import os
import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

from dolfinx import fem, io
import ufl
from ufl import inner, grad, Measure, dot

from dolfinx.fem import Function, functionspace, dirichletbc, locate_dofs_topological
from dolfinx.fem.petsc import LinearProblem

import gmsh
import pyvista4dolfinx as p4d
from scifem import create_entity_markers

# ── configuration ─────────────────────────────────────────────────────────────

OUTPUT   = "./quizzes/output/"
POS_FILE = OUTPUT + "bg_size.pos"   # rewritten each iteration
os.makedirs(OUTPUT, exist_ok=True)

TAG_OUTER, TAG_INNER = 1, 2   # boundary tags: outer square / re-entrant corner

N_ITER    = 5      # number of solve → adapt cycles
N_TARGET  = 500    # desired element count (kept roughly constant)
H_INIT    = 0.14   # uniform mesh size for iteration 0 (≈ 500 elements)
H_MIN     = 0.005  # safeguard: never refine below this size
H_MAX     = 0.30   # safeguard: never coarsen above this size


# ─────────────────────────────────────────────────────────────────────────────
# Mesh construction
# ─────────────────────────────────────────────────────────────────────────────

def build_mesh(h_uniform: float = None, pos_file: str = None):
    """
    Create the L-shaped domain  [-1,1]² \\ [-1,0]²  with Gmsh.

    h_uniform : use a spatially constant target size (first iteration).
    pos_file  : path to a .pos background-mesh file produced by write_pos()
                (subsequent iterations).
    """
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 0)

    rect   = gmsh.model.occ.addRectangle(-1, -1, 0, 2, 2)
    cutout = gmsh.model.occ.addRectangle(-1, -1, 0, 1, 1)
    gmsh.model.occ.cut([(2, rect)], [(2, cutout)])
    gmsh.model.occ.synchronize()

    # Physical group required by dolfinx's gmsh importer
    dom = gmsh.model.getEntities(dim=2)
    gmsh.model.addPhysicalGroup(dom[0][0], [dom[0][1]])

    if pos_file is not None:
        # Load the scalar size field from the previous solve
        gmsh.merge(pos_file)
        bg = gmsh.model.mesh.field.add("PostView")
        gmsh.model.mesh.field.setNumber(bg, "ViewIndex", 0)
        gmsh.model.mesh.field.setAsBackgroundMesh(bg)
        # Disable Gmsh's built-in overrides so the field fully controls sizes
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints",         0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature",      0)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeMin", H_MIN)
        gmsh.option.setNumber("Mesh.MeshSizeMax", H_MAX)
    else:
        gmsh.option.setNumber("Mesh.MeshSizeMax", h_uniform)

    gmsh.model.mesh.generate(2)
    gmsh.model.mesh.setOrder(1)

    mesh_data = io.gmsh.model_to_mesh(gmsh.model, MPI.COMM_WORLD, rank=0, gdim=2)
    gmsh.finalize()
    return mesh_data.mesh


# ─────────────────────────────────────────────────────────────────────────────
# Exact solution  u = r^{2/3} sin(2θ/3)
# ─────────────────────────────────────────────────────────────────────────────

def exact_ufl(xy):
    """
    Re-entrant corner solution in UFL.
    θ is measured from the negative y-axis, mapped into [0, 2π).
    """
    r     = ufl.sqrt(xy[0]**2 + xy[1]**2)
    theta = ufl.atan2(xy[0], -xy[1])
    theta = ufl.conditional(theta < 0, theta + 2 * ufl.pi, theta)
    return r ** ufl.as_ufl(2.0 / 3.0) * ufl.sin((2.0 / 3.0) * theta)


# ─────────────────────────────────────────────────────────────────────────────
# PDE solver
# ─────────────────────────────────────────────────────────────────────────────

def _boundary_tags(msh):
    """Tag outer-square facets (1) and re-entrant-corner facets (2)."""
    return create_entity_markers(
        msh,
        msh.topology.dim - 1,
        [
            (TAG_OUTER, lambda xy: (
                np.isclose(xy[0], -1) | np.isclose(xy[0], 1) |
                np.isclose(xy[1], -1) | np.isclose(xy[1], 1)
            ), True),
            (TAG_INNER, lambda xy: (
                (np.isclose(xy[0], 0) & (xy[1] <= 0)) |
                (np.isclose(xy[1], 0) & (xy[0] <= 0))
            ), True),
        ],
    )


def solve(msh):
    """
    Solve −Δu = 0 on the L-shaped domain.

    Boundary conditions (driven by the exact solution):
      • Homogeneous Dirichlet  u = 0          on the re-entrant edges
      • Neumann                ∇u·n = g_N     on the outer square

    Returns
    -------
    uh       : FE solution  (Function in V)
    u_ex_fn  : interpolated exact solution  (Function in V)
    """
    tags = _boundary_tags(msh)
    V    = functionspace(msh, ("Lagrange", 1))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)

    xy      = ufl.SpatialCoordinate(msh)
    u_exact = exact_ufl(xy)
    g_N     = dot(grad(u_exact), ufl.FacetNormal(msh))

    dx = Measure('dx', domain=msh)
    ds = Measure('ds', domain=msh, subdomain_data=tags)

    a = inner(grad(u), grad(v)) * dx
    L = v * g_N * ds(TAG_OUTER)

    dofs_inner = locate_dofs_topological(V, msh.topology.dim - 1, tags.find(TAG_INNER))
    bc         = dirichletbc(Function(V), dofs_inner)   # zero DOFs on inner edges

    uh = LinearProblem(
        a, L, bcs=[bc],
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
        petsc_options_prefix="Q47_",
    ).solve()

    # Interpolate exact solution into the same space for error computation
    u_ex_fn = Function(V)
    u_ex_fn.interpolate(fem.Expression(u_exact, V.element.interpolation_points))

    return uh, u_ex_fn


# ─────────────────────────────────────────────────────────────────────────────
# Error analysis
# ─────────────────────────────────────────────────────────────────────────────

def global_L2_error(msh, uh, u_ex_fn):
    """‖u_h − u_ex‖_{L2(Ω)}."""
    dx   = Measure('dx', domain=msh)
    diff = uh - u_ex_fn
    return np.sqrt(abs(fem.assemble_scalar(fem.form(inner(diff, diff) * dx))))

def global_H1_error(msh, uh, u_ex_fn):
    """‖u_h − u_ex‖_{H1(Ω)}."""
    dx   = Measure('dx', domain=msh)
    diff = uh - u_ex_fn
    error_L2 = fem.assemble_scalar(fem.form(inner(diff, diff) * dx))
    error_H1_semi = fem.assemble_scalar(fem.form(inner(grad(diff), grad(diff)) * dx))
    return np.sqrt(error_L2 + error_H1_semi)


def cell_error_indicators(msh, uh, u_ex_fn):
    """
    Per-cell H1 error  η_K = ‖u_h − u_ex‖_{H1(K)}.

    Assembling  ∫_K (u_h − u_ex)² ψ_K dx  against DG0 basis functions ψ_K
    yields the squared local error.  Taking the square root gives η_K.
    """
    W    = functionspace(msh, ("DG", 0))
    w    = ufl.TestFunction(W)
    dx   = Measure('dx', domain=msh)
    diff = uh - u_ex_fn

    err_form = fem.form((inner(diff, diff)) * w * dx)
    err_vec  = fem.petsc.assemble_vector(err_form)
    err_vec.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)

    return np.sqrt(np.abs(err_vec.array_r))   # shape: (n_cells,)


def cell_diameters(msh):
    """
    Characteristic element size  h_K ≈ √(2 · area_K)  for each cell.
    Vectorised over all local cells.
    """
    msh.topology.create_connectivity(2, 0)
    coords  = msh.geometry.x[:, :2]            # (N_nodes, 2)
    c2v     = msh.topology.connectivity(2, 0)
    n_cells = msh.topology.index_map(2).size_local

    verts  = np.array([c2v.links(k) for k in range(n_cells)])  # (N, 3)
    p      = coords[verts]                                       # (N, 3, 2)
    v1, v2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    areas  = 0.5 * np.abs(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0])
    return np.sqrt(2.0 * areas)


# ─────────────────────────────────────────────────────────────────────────────
# Mesh-size adaptation
# ─────────────────────────────────────────────────────────────────────────────

def adapt_sizes(eta, h_K, n_target=N_TARGET):
    """
    Compute the desired local element size to equidistribute the error
    while keeping the total cell count near n_target.

    Derivation
    ----------
    For P1 elements in 2D:  η_K ≈ C · h_K²
    Equidistribution goal:  η_K_new = η_target  ∀K
    ⟹  h_K_new = h_K · √(η_target / η_K)

    Setting  η_target = (N_cells / n_target) · mean(η)  implies
    ∑_K (h_K / h_K_new)² ≈ n_target  (approx. new cell count in 2D).
    """
    n_cells    = len(eta)
    eta_target = (n_cells / (n_target * 0.67)) * eta.mean()
    h_new      = h_K * np.sqrt(eta_target / (eta + 1e-14))
    return np.clip(h_new, H_MIN, H_MAX)


def cells_to_nodes(msh, h_cell):
    """
    Scatter per-cell sizes to nodes by taking the minimum over adjacent
    cells (conservative: the finest needed resolution at each node wins).
    """
    msh.topology.create_connectivity(2, 0)
    n_nodes = msh.geometry.x.shape[0]
    c2v     = msh.topology.connectivity(2, 0)
    n_cells = msh.topology.index_map(2).size_local

    verts  = np.array([c2v.links(k) for k in range(n_cells)])  # (N, 3)
    h_node = np.full(n_nodes, np.inf)
    for j in range(3):
        np.minimum.at(h_node, verts[:, j], h_cell)
    return h_node


def write_pos(filename, msh, h_node):
    """
    Write a Gmsh 'Scalar on Triangles' (.pos) file.

    Each triangle entry encodes the desired mesh size at its three vertices.
    Gmsh's PostView field interpolates these linearly inside each triangle
    to produce a spatially varying size field for the new mesh.

    Format:
        ST(x0,y0,0, x1,y1,0, x2,y2,0){h0, h1, h2};
    """
    msh.topology.create_connectivity(2, 0)
    coords  = msh.geometry.x
    c2v     = msh.topology.connectivity(2, 0)
    n_cells = msh.topology.index_map(2).size_local
    verts   = np.array([c2v.links(k) for k in range(n_cells)])

    with open(filename, 'w') as fh:
        fh.write('View "h_bg" {\n')
        for k in range(n_cells):
            v0, v1, v2 = verts[k]
            x = coords[[v0, v1, v2], 0]
            y = coords[[v0, v1, v2], 1]
            h = h_node[[v0, v1, v2]]
            fh.write(
                f'ST({x[0]:.8f},{y[0]:.8f},0,'
                f'{x[1]:.8f},{y[1]:.8f},0,'
                f'{x[2]:.8f},{y[2]:.8f},0)'
                f'{{{h[0]:.8f},{h[1]:.8f},{h[2]:.8f}}};\n'
            )
        fh.write('};\n')


# ─────────────────────────────────────────────────────────────────────────────
# Plotting helper
# ─────────────────────────────────────────────────────────────────────────────

def plot_field(field, name, filename):
    p4d.set_interactive(False)
    plotter = p4d.Plotter()
    p4d.plot(field, name=name, warp=False, plotter=plotter)
    plotter.screenshot(filename)
    print(f"   → {filename}")

def plot_field_with_annotation(field, name, filename, title, annotation):
    p4d.set_interactive(False)
    plotter = p4d.Plotter()
    p4d.plot(field, name=name, warp=False, plotter=plotter)
    plotter.add_text(annotation, position='lower_left', font_size=12, color='black')
    plotter.add_title(title, font_size=14, color='black')
    plotter.screenshot(filename)
    print(f"   → {filename}")

# ─────────────────────────────────────────────────────────────────────────────
# Adaptive refinement loop
# ─────────────────────────────────────────────────────────────────────────────

history = []   # [(iter, n_cells, L2_error)]

print(f"Starting adaptive refinement: {N_ITER} iterations, target {N_TARGET} elements\n")

msh = build_mesh(h_uniform=H_INIT)

for it in range(N_ITER):
    n_cells = msh.topology.index_map(2).size_local
    print(f"── Iteration {it + 1}/{N_ITER}  |  {n_cells} cells ──")

    # ── Solve ────────────────────────────────────────────────────────────────
    uh, u_ex_fn = solve(msh)

    # ── Global error ─────────────────────────────────────────────────────────
    H1 = global_H1_error(msh, uh, u_ex_fn)
    history.append((it + 1, n_cells, H1))
    print(f"   Global H1 error = {H1:.4e}")

    # ── Save plots ───────────────────────────────────────────────────────────
    V      = uh.function_space
    err_fn = Function(V)
    err_fn.x.array[:] = u_ex_fn.x.array - uh.x.array

    plot_field_with_annotation(uh,      f"u_h (iter {it+1})",     f"{OUTPUT}uh_iter{it+1}.png", "FE solution, iteration " + str(it+1), f"H1 error: {H1:.2e} \n Uniform mesh H1 error: {history[0][2]:.2e}")
    plot_field(u_ex_fn, "u_exact",                 f"{OUTPUT}u_ex_iter{it+1}.png")
    plot_field(err_fn,  f"error (iter {it+1})",    f"{OUTPUT}error_iter{it+1}.png")

    if it == N_ITER - 1:
        break   # last solve done — no need to rebuild mesh

    # ── Compute per-cell error indicators ────────────────────────────────────
    eta = cell_error_indicators(msh, uh, u_ex_fn)
    h_K = cell_diameters(msh)

    # ── Compute target sizes and write .pos background field ─────────────────
    h_new_cell = adapt_sizes(eta, h_K)
    h_new_node = cells_to_nodes(msh, h_new_cell)
    write_pos(POS_FILE, msh, h_new_node)

    # ── Rebuild mesh driven by the new size field ─────────────────────────────
    msh = build_mesh(pos_file=POS_FILE)
    print()


# ─────────────────────────────────────────────────────────────────────────────
# Convergence summary
# ─────────────────────────────────────────────────────────────────────────────

print("\n─── Convergence history ─────────────────────────────")
print(f"{'Iter':>4}  {'Cells':>6}  {'H1 error':>12}  {'Reduction':>10}")
for i, (it, nc, L2) in enumerate(history):
    if i == 0:
        print(f"{it:>4}  {nc:>6}  {L2:>12.4e}  {'—':>10}")
    else:
        reduction = history[i-1][2] / L2
        print(f"{it:>4}  {nc:>6}  {L2:>12.4e}  {reduction:>10.2f}×")

