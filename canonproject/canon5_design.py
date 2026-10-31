

from mpi4py import MPI
import pyvista                      # must be loaded first
from dolfinx import fem, io
from dolfinx.mesh import refine as dolfinx_refine
import numpy as np
import ufl
import gmsh
from dolfinx.fem import (
    Constant, Function, dirichletbc, functionspace, locate_dofs_topological,
)
from ufl import Measure, div, inner, dot, nabla_grad, sym, grad, FacetNormal, sqrt
from petsc4py import PETSc
from basix.ufl import element, mixed_element
import pyvista4dolfinx as p4d
from scifem import create_entity_markers
from canon_helpers import *

name = "canon5_design"

# ── Physical parameters (identical to canon4) ──────────────────────────────────
belt_u  = -4/3          # [m/s]   belt velocity (bottom wall)
p_atm   =  1e-5            # [Pa]    pressure at outlet
T_in    =  473.15       # [K]     inlet temperature (200 °C)
mu_val  =  1.6e-5       # [Pa·s]  dynamic viscosity, superheated steam @ 200 °C
G       = -1e-5           # [Pa/m]  pressure gradient for Couette–Poiseuille inlet

# ── Geometry parameters (identical to canon4) ──────────────────────────────────
Ho         = 4e-4        # [m]  outlet slot height
L          = 4.0e-3      # [m]  domain width
H          = 2.9e-3      # [m]  domain height
dim        = 2
mesh_order = 1
tol        = 1e-12       # coordinate tolerance for boundary lambdas

# Integer boundary tags — kept as module-level constants so every function
# can reference them without extra arguments.
TAG_OUTLET, TAG_RIGHT, TAG_BOTTOM, TAG_PUMP, TAG_OTHERS = 1, 2, 3, 4, 5

# ── AMR parameters ─────────────────────────────────────────────────────────────
AMR_ITER = 20       # max iters
H_INIT   = Ho / 4  # initial coarse mesh size; AMR will refine selectively
THETA    = 0.5     # Dörfler bulk parameter (0 < θ ≤ 1; 0.5 is standard)
VAREPSILON_MIN_DEL = 1e-6


# ─────────────────────────────────────────────────────────────────────────────
# Mesh construction  (canon4 pattern)
# ─────────────────────────────────────────────────────────────────────────────

def build_initial_mesh():
    """
    Build the canon L-shaped geometry on a coarse uniform mesh.
    Calls gmsh.finalize() so that gmsh is not needed for later refinements.
    """
    # gmsh_model = create_canon_gmsh_model_var(
    #     dim, Ho, L, H, mesh_order, H_INIT, coarsening_level=1e-3
    # )
    gmsh_model = create_canon_gmsh_model_design(
        dim, Ho, L, H, mesh_order, H_INIT
    )
    mesh_data = io.gmsh.model_to_mesh(gmsh_model, MPI.COMM_WORLD, rank=0, gdim=2)
    gmsh.finalize()   # all subsequent refinement is done inside dolfinx
    return mesh_data.mesh


def make_boundary_tags(mesh):
    """
    Tag boundary facets using the same coordinate lambdas as canon4.
    Safe to call on any refinement of the canon geometry because the
    boundary coordinates are preserved exactly by dolfinx.mesh.refine.
    """
    marker_outlet = lambda xy: (
        np.isclose(xy[0], 0.0, atol=tol)
        & (xy[1] <= Ho - tol) & (xy[1] >= tol)
    )
    marker_right  = lambda xy: (
        np.isclose(xy[0], L, atol=tol) & (xy[1] >= tol)
    )
    marker_bottom = lambda xy: np.isclose(xy[1], 0.0, atol=tol)
    marker_pump   = lambda xy: np.isclose(xy[0], 0.0, atol=tol) & (xy[1] <= 6*Ho) & (xy[1] >= 2*Ho)
    marker_others = lambda xy: (
          np.isclose(xy[1], H,    atol=tol) & (xy[0] >= Ho) # ceiling
        | (np.isclose(xy[0], Ho, atol=tol) & (xy[1] >= Ho)) # vertical wall
        | (np.isclose(xy[1], Ho,   atol=tol) & (xy[0] <= Ho + tol))
        | (np.isclose(xy[1], 2*Ho,   atol=tol) & (xy[0] <= Ho + tol))
        | (np.isclose(xy[1], 6*Ho,   atol=tol) & (xy[0] <= Ho + tol))
    )
    return create_entity_markers(
        mesh, mesh.topology.dim - 1,
        [(TAG_OUTLET, marker_outlet, True),
         (TAG_RIGHT,  marker_right,  True),
         (TAG_BOTTOM, marker_bottom, True),
         (TAG_PUMP, marker_pump, True),
         (TAG_OTHERS, marker_others, True)],
    )


# ─────────────────────────────────────────────────────────────────────────────
# Function spaces, constants, BCs  (rebuilt on each new mesh after refinement)
# ─────────────────────────────────────────────────────────────────────────────

def make_function_spaces(mesh):
    """P2 velocity / P1 pressure (Taylor–Hood) mixed space."""
    u_el = element("Lagrange", mesh.basix_cell(), 2, shape=(mesh.geometry.dim,))
    p_el = element("Lagrange", mesh.basix_cell(), 1)
    W    = functionspace(mesh, mixed_element([u_el, p_el]))
    W0, W1 = W.sub(0), W.sub(1)
    V,  WV_map = W0.collapse()
    P,  WP_map = W1.collapse()
    return W, W0, W1, V, P, WV_map, WP_map


def make_constants(mesh):
    """
    Physical constants as dolfinx Constants (must be tied to a mesh).
    rho and nu are returned as UFL expressions so they compose naturally
    in variational forms.
    """
    mu   = Constant(mesh, PETSc.ScalarType(mu_val))
    g    = Constant(mesh, PETSc.ScalarType((0.0, -9.81)))
    patm = Constant(mesh, PETSc.ScalarType(p_atm))
    M    = Constant(mesh, PETSc.ScalarType(0.01801528))     # molar mass of water
    R    = Constant(mesh, PETSc.ScalarType(8.314462618))    # gas constant
    p_in = Constant(mesh, PETSc.ScalarType(101325.0))       # absolute pressure [Pa]
    T    = Constant(mesh, PETSc.ScalarType(T_in))
    rho  = p_in * M / (R * T)   # ideal gas law  [kg/m³]
    nu   = mu / rho              # kinematic viscosity [m²/s]
    return mu, g, patm, rho, nu


def make_bcs(mesh, W0, V, W1, P, mesh_tags):
    """
    Three Dirichlet BCs:
      • TAG_BOTTOM: belt velocity  u = (belt_u, 0)
      • TAG_OTHERS: no-slip        u = 0
      • TAG_RIGHT:  Couette–Poiseuille inlet profile
    TAG_OUTLET is left as a natural (Neumann) boundary.
    """
    def get_dofs(tag):
        return locate_dofs_topological(
            V=(W0, V), entity_dim=mesh.topology.dim - 1,
            entities=mesh_tags.find(tag),
        )

    belt_fn = Function(V)
    belt_fn.interpolate(
        lambda xy: np.stack(
            [np.full(xy.shape[1], belt_u), np.zeros(xy.shape[1])], axis=0
        )
    )

    noslip_fn = Function(V)
    noslip_fn.interpolate(
        lambda xy: np.stack(
            [np.zeros(xy.shape[1]), np.zeros(xy.shape[1])], axis=0
        )
    )

    inlet_fn = Function(V)
    inlet_fn.interpolate(
        # Couette–Poiseuille: belt-driven shear + pressure-gradient correction
        lambda xy: np.stack([
            belt_u * (1 - xy[1, :] / H)
            + G / (2 * mu_val) * xy[1, :] * (H - xy[1, :]),
            np.zeros(xy.shape[1]),
        ], axis=0)
    )
    # def pump_profile(xy):
    #     """Poiseuille flow in the pump channel (parabolic profile). Q = vbH/2 + GH^3/(12mu) - H0vb/2 - H0/6"""
    #     return np.stack([
    #         G/(2 * mu_val) * (xy[1, :] - Ho)*(H - xy[1, :]),
    #         np.zeros(xy.shape[1]),
    #     ], axis=0)


    return [
        dirichletbc(belt_fn,   get_dofs(TAG_BOTTOM), W0),
        dirichletbc(noslip_fn, get_dofs(TAG_OTHERS), W0),
        dirichletbc(inlet_fn,  get_dofs(TAG_RIGHT),  W0),
        ]


# ─────────────────────────────────────────────────────────────────────────────
# Shared strain-rate tensor  (used in both Stokes and NS forms)
# ─────────────────────────────────────────────────────────────────────────────

def epsilon(u):
    return sym(nabla_grad(u))


# ─────────────────────────────────────────────────────────────────────────────
# Stokes solver  (canon4 pattern, without gravity — cheaper initial guess)
# ─────────────────────────────────────────────────────────────────────────────

def solve_stokes(mesh, mesh_tags, W, W0, bcs):
    """
    Solve the Stokes problem (no convection, no gravity) for the initial
    flow field.  Returns the full mixed Function u_p.
    """
    mu, g, patm, rho, nu = make_constants(mesh)
    n  = FacetNormal(mesh)
    dx = Measure('dx', domain=mesh)
    ds = Measure('ds', domain=mesh, subdomain_data=mesh_tags)

    v, q = ufl.TestFunctions(W)
    u_p  = Function(W)
    u, p = ufl.split(u_p)

    F = (
          dot(q, div(u)) * dx
        - dot(div(v), p) * dx
        + inner(2 * mu * epsilon(u), epsilon(v)) * dx
        - patm * dot(v, n) * ds(TAG_OUTLET)
        - 0.5*patm * dot(v, n) * ds(TAG_PUMP)
    )
    J = ufl.derivative(F, u_p, ufl.TrialFunction(W))

    fem.petsc.NonlinearProblem(
        F, u_p, bcs=bcs, J=J,
        petsc_options={
            "snes_type": "newtonls", "ksp_type": "preonly",
            "pc_type": "lu", "pc_factor_mat_solver_type": "mumps",
        },
        petsc_options_prefix=f"canonproject/{name}_stokes_",
    ).solve()
    return u_p


# ─────────────────────────────────────────────────────────────────────────────
# Residual error indicator  (Q47.py cell_error_indicators pattern)
# ─────────────────────────────────────────────────────────────────────────────

def cell_residual_indicators(mesh, u_p, V, P, WV_map, WP_map):
    """
    Per-cell NS strong-form residual indicator:

        η_K = h_K ‖r(u^h, p^h)‖_{L²(K)}

    """
    u_fn = Function(V)
    u_fn.x.array[:] = u_p.x.array[WV_map]
    p_fn = Function(P)
    p_fn.x.array[:] = u_p.x.array[WP_map]

    mu, g, _, rho, nu = make_constants(mesh)

    # NS momentum residual at the Stokes solution
    # r = (
    #     rho * dot(u_fn, nabla_grad(u_fn))
    #   - div(2 * mu * epsilon(u_fn))
    #   + grad(p_fn)
    #   - rho * g
    # )
    # Stokes residual
    r = (
      - div(2 * mu * epsilon(u_fn))
      + grad(p_fn)
    )

    DG0    = functionspace(mesh, ("DG", 0))
    w      = ufl.TestFunction(DG0)
    h_cell = ufl.CellDiameter(mesh)
    dx     = Measure('dx', domain=mesh)

    eta_form = fem.form(h_cell**2 * inner(r, r) * w * dx)
    eta_vec  = fem.petsc.assemble_vector(eta_form)
    eta_vec.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)

    return np.sqrt(np.abs(eta_vec.array_r))   # η_K,  shape: (n_local_cells,)


# ─────────────────────────────────────────────────────────────────────────────
# AMR: Dörfler marking + dolfinx refinement  (Q47.py pattern)
# ─────────────────────────────────────────────────────────────────────────────

def mark_dorfler(eta, theta=THETA):
    """
    Dörfler (bulk) marking: select the minimal set S with
        Σ_{K ∈ S} η_K² ≥ θ · Σ_K η_K²

    Cells are sorted descending by η_K² so S is of minimum cardinality.
    θ = 0.5 is the standard choice.  Increase θ to refine more aggressively.
    """
    total  = np.sum(eta**2)
    idx    = np.argsort(-eta**2)        # descending η_K²
    cumsum = np.cumsum(eta[idx]**2)
    n_mark = int(np.searchsorted(cumsum, theta * total)) + 1
    return idx[:n_mark]


def refine_marked_cells(mesh, cells_to_refine):
    """
    Refine the marked cells via dolfinx edge-bisection (no gmsh, no .pos).

    dolfinx.mesh.refine splits every edge shared by a marked cell; the
    resulting mesh is conforming (no hanging nodes) by construction.

    The caller must call make_boundary_tags() on the returned mesh, because
    MeshTags objects are invalidated by refinement.
    """
    mesh.topology.create_entities(1)                        # ensure edges exist
    mesh.topology.create_connectivity(mesh.topology.dim, 1) # cell → edge map
    c2e   = mesh.topology.connectivity(mesh.topology.dim, 1)
    edges = np.unique(np.concatenate([c2e.links(c) for c in cells_to_refine]))

    new_mesh, _, _ = dolfinx_refine(mesh, edges)
    new_mesh.topology.create_connectivity(                  # needed for tagging
        new_mesh.topology.dim, new_mesh.topology.dim - 1
    )
    return new_mesh


# ─────────────────────────────────────────────────────────────────────────────
# Navier–Stokes solver  (stabilised: SUPG + PSPG; canon4 formulation)
# ─────────────────────────────────────────────────────────────────────────────

def solve_navier_stokes(mesh, mesh_tags, W, W0, bcs, u_p_stokes):
    """
    Solve stabilised incompressible NS, warm-started from the Stokes solution.

    Stabilisation:
      • SUPG: adds streamline diffusion to the momentum equation
      • PSPG: stabilises the pressure against inf-sup violation
    The stabilisation parameter τ uses ufl.CellDiameter (cell-local h),
    which is more accurate on a non-uniform AMR mesh than the fixed scalar
    h used in canon4.
    """
    mu, g, patm, rho, nu = make_constants(mesh)
    n  = FacetNormal(mesh)
    dx = Measure('dx', domain=mesh)
    ds = Measure('ds', domain=mesh, subdomain_data=mesh_tags)

    v, q = ufl.TestFunctions(W)
    u_p  = Function(W)
    u_p.x.array[:] = u_p_stokes.x.array[:]   # warm start from Stokes
    u, p = ufl.split(u_p)

    # ── Galerkin ───────────────────────────────────────────────────────────
    LHS_galerkin = (
        rho * inner(dot(u, nabla_grad(u)), v) * dx
      + dot(q, div(u)) * dx
      - dot(div(v), p) * dx
      + inner(2 * mu * epsilon(u), epsilon(v)) * dx
    )
    RHS_galerkin = (
        patm * dot(v, n) * ds(TAG_OUTLET)
      + dot(rho * g, v) * dx
      + 0.5 *patm * dot(v, n) * ds(TAG_PUMP)
    )

    # ── Strong-form NS residual (same expression as the indicator) ─────────
    residual = (
        rho * dot(u, nabla_grad(u))
      + grad(p)
      - div(2 * mu * epsilon(u))
      - rho * g
    )

    # ── Cell-local stabilisation parameter τ ──────────────────────────────
    h_cell = ufl.CellDiameter(mesh)
    u_old = fem.Function(V, name="u_old") # for tau later
    u_old.x.array[:] = u_p.sub(0).collapse().x.array # using static Stokes solution for tau computation

    u_norm = sqrt(dot(u_old, u_old) + 1e-12)
    tau    = 1.0 / sqrt(
        (2.0 * u_norm / h_cell)**2
      + (4.0 * mu    / h_cell**2)**2
    )

    # ── SUPG + PSPG ───────────────────────────────────────────────────────
    LHS_supg = tau * dot(residual, rho * dot(u, nabla_grad(v))) * dx
    LHS_pspg = tau * dot(grad(q), residual) * dx

    F = LHS_galerkin + LHS_supg + LHS_pspg - RHS_galerkin
    J = ufl.derivative(F, u_p, ufl.TrialFunction(W))

    fem.petsc.NonlinearProblem(
        F, u_p, bcs=bcs, J=J,
        petsc_options={
            "snes_type": "newtonls", "ksp_type": "preonly",
            "pc_type": "lu", "pc_factor_mat_solver_type": "mumps",
        },
        petsc_options_prefix=f"canonproject/{name}_ns_",
    ).solve()

    u_out = Function(V, name='Velocity')
    p_out = Function(P, name='Pressure')
    u_out.x.array[:] = u_p.x.array[WV_map]
    p_out.x.array[:] = u_p.x.array[WP_map]
    # Compute the volumetric flow rate over the outlet directly
    flux_form = fem.form(dot(u_out, n) * ds(TAG_OUTLET))
    flux = mesh.comm.allreduce(fem.assemble_scalar(flux_form), op=MPI.SUM)


    def couette_poiseuille_velocity_profile(xy):
        return np.stack([belt_u * (1 - xy[1, :]/H) + G/(2 * mu) * xy[1, :] * (H - xy[1, :]), np.zeros(xy.shape[1])], axis=0)
    # flux at inlet
    inlet_velocity_profile = Function(V)
    inlet_velocity_profile.interpolate(couette_poiseuille_velocity_profile)
    inlet_flux_form = fem.form(dot(inlet_velocity_profile, n) * ds(TAG_RIGHT))
    inlet_flux = mesh.comm.allreduce(fem.assemble_scalar(inlet_flux_form), op=MPI.SUM)

    print(f"Computed flux at the outlet (integrated): {flux} m^2/s")
    print(f"Computed flux at the inlet (integrated): {np.abs(inlet_flux)} m^2/s")

    return u_p


# ═════════════════════════════════════════════════════════════════════════════
# Main: AMR loop on Stokes  →  final NS solve   (Q47.py pattern)
# ═════════════════════════════════════════════════════════════════════════════

history = []   # (iteration, n_cells, η_max, η_mean) for convergence tracking

print(f"\n{'='*60}")
print(f"  {name}: Stokes-residual AMR ({AMR_ITER} iterations) → NS")
print(f"{'='*60}\n")

mesh_png_paths = []
folder = './canonproject/output/'
# ── Initial mesh (canon4 pattern) ─────────────────────────────────────────────
mesh      = build_initial_mesh()
mesh_tags = make_boundary_tags(mesh)
plot_mesh(mesh, mesh_tags, f'{name}_mesh_iter0.png')
mesh_png_paths.append(f'{folder}{name}_mesh_iter0.png')

# ── AMR loop ──────────────────────────────────────────────────────────────────
for it in range(AMR_ITER):
    n_cells = mesh.topology.index_map(2).size_local
    print(f"── AMR iteration {it + 1}/{AMR_ITER}  |  {n_cells} cells ──")

    # Rebuild spaces and BCs on current mesh (required after each refinement)
    W, W0, W1, V, P, WV_map, WP_map = make_function_spaces(mesh)
    bcs = make_bcs(mesh, W0, V, W1, P, mesh_tags)

    # Step 2: Solve Stokes
    print("   Solving Stokes...")
    u_p_stokes = solve_stokes(mesh, mesh_tags, W, W0, bcs)
    print("   Stokes solved.")
    plot_contours(u_p_stokes, mesh, f'{name}_stokes_iter{it + 1}.png')

    # Step 3: Compute per-cell NS residual indicators
    eta = cell_residual_indicators(mesh, u_p_stokes, V, P, WV_map, WP_map)
    varepsilon = np.sqrt(np.sum(eta**2)) 
    print(f"   η_K: max={eta.max():.3e}  mean={eta.mean():.3e}  "
          f"$/varepsilon$={varepsilon:.3e}")
    history.append((it + 1, n_cells, eta.max(), eta.mean(), varepsilon))

    if it == AMR_ITER - 1:
        break   # keep this mesh and Stokes solution for the NS solve
    if it > 1:
        delta_varepsilon = np.abs(history[-2][-1] - history[-1][-1])
        if delta_varepsilon <= VAREPSILON_MIN_DEL: # early stopping
            break

    # Step 4: Dörfler marking
    marked = mark_dorfler(eta)
    print(f"   Marking {len(marked)}/{n_cells} cells "
          f"({100 * len(marked) / n_cells:.1f} %)")

    # Step 5: Refine + rebuild tags
    mesh      = refine_marked_cells(mesh, marked)
    mesh_tags = make_boundary_tags(mesh)
    n_new     = mesh.topology.index_map(2).size_local
    print(f"   → {n_new} cells after refinement\n")
    plot_mesh(mesh, mesh_tags, f'{name}_mesh_iter{it + 1}.png')
    mesh_png_paths.append(f'{folder}{name}_mesh_iter{it + 1}.png')

save_gif(
    mesh_png_paths,
    gif_path=f'{folder}{name}_mesh_evolution.gif',
    duration=600,
)

# ── Final NS solve on the AMR-refined mesh ────────────────────────────────────
n_cells = mesh.topology.index_map(2).size_local
print(f"\n── Final NS solve  |  {n_cells} cells ──")
print("Solving Navier–Stokes (warm-started from Stokes)...")
u_p_ns = solve_navier_stokes(mesh, mesh_tags, W, W0, bcs, u_p_stokes)
print("Navier–Stokes solved.")

# ── Post-processing (canon4 pattern) ─────────────────────────────────────────
u_out = Function(V, name='Velocity')
p_out = Function(P, name='Pressure')
u_out.x.array[:] = u_p_ns.x.array[WV_map]
p_out.x.array[:] = u_p_ns.x.array[WP_map]

with io.VTXWriter(mesh.comm, f"{folder}{name}_u.bp", [u_out]) as u_file:
    u_file.write(0.0)
with io.VTXWriter(mesh.comm, f"{folder}{name}_p.bp", [p_out]) as p_file:
    p_file.write(0.0)

flux = plot_outlet_velocity_profile(u_out, mesh, Ho, f'{name}_outlet_velocity.png')
plot_contours(u_p_ns, mesh, f'{name}_contours_ns.png')
plot_mesh(mesh, mesh_tags, f'{name}_mesh_final.png')

print(f"\nComputed outlet flux:          {flux:.4e} m²/s")
print(f"Volumetric flow rate (1 m deep): {flux * 1e3:.4e} L/s")



# ── Convergence summary ───────────────────────────────────────────────────────
print(f"\n─── AMR history ────────────────────────────────────────")
print(f"{'Iter':>4}  {'Cells':>6}  {'η_max':>12}  {'η_mean':>12}  {'ε':>12}")
for (it, nc, em, emean, epsilon) in history:
    print(f"{it:>4}  {nc:>6}  {em:>12.4e}  {emean:>12.4e}  {epsilon:>12.4e}")

# plot convergence history
its, n_cells, eta_max, eta_mean, varepsilon = zip(*history)
plt.figure(figsize=(8, 5))
plt.plot(its, eta_max, 'o-', label='η_max', color='blue')
plt.plot(its, eta_mean, 's-', label='η_mean', color='orange')
plt.plot(its, varepsilon, '^-', label='$\\varepsilon$', color='green')
plt.xlabel('AMR iteration')
plt.ylabel('Residual indicator')
plt.title('Residual Indicator Convergence')
plt.yscale('log')
plt.grid(True)
plt.legend()
plt.savefig(f'./canonproject/output/{name}_amr_convergence.png', dpi=300)
