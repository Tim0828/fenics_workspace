import numpy as np
import matplotlib.pyplot as plt
from mpi4py import MPI
from dolfinx import mesh, fem, geometry
from dolfinx.fem.petsc import LinearProblem
import ufl
from ufl import dx, grad, inner, dot, TestFunction, TrialFunction, CellDiameter

# ── Parameters ─────────────────────────────────────────────────────────────────
alpha_val = 1e-6
u_val     = np.array([-np.cos(np.pi / 6), -np.sin(np.pi / 6)])   # |u|=1, 30° below horizontal
u_norm    = float(np.linalg.norm(u_val))


# ── SUPG solver ────────────────────────────────────────────────────────────────
def solve_supg(n):
    msh = mesh.create_unit_square(MPI.COMM_WORLD, n, n)
    V   = fem.functionspace(msh, ("Lagrange", 1))

    u   = fem.Constant(msh, u_val.astype(np.float64))
    a_  = fem.Constant(msh, np.float64(alpha_val))
    tau = CellDiameter(msh) / (2.0 * u_norm)     # τ ~ h/(2|u|)

    T, w = TrialFunction(V), TestFunction(V)

    # Standard Galerkin + SUPG stabilisation (ΔT_h = 0 element-wise for P1)
    a = (dot(u, grad(T)) * w
         + a_ * inner(grad(T), grad(w))
         + tau * dot(u, grad(w)) * dot(u, grad(T))) * dx
    L = fem.Constant(msh, np.float64(0.0)) * w * dx

    # Γ_{D,1}: T = 1  on top (x₂=1) and right above x₂=0.75
    dofs_1 = fem.locate_dofs_geometrical(
        V, lambda x: np.isclose(x[1], 1.0)
                   | (np.isclose(x[0], 1.0) & (x[1] >= 0.75 - 1e-12)))
    # Γ_{D,0}: T = 0  on right below x₂=0.75
    dofs_0 = fem.locate_dofs_geometrical(
        V, lambda x: np.isclose(x[0], 1.0) & (x[1] < 0.75 - 1e-12))

    bcs = [fem.dirichletbc(np.float64(1.0), dofs_1, V),
           fem.dirichletbc(np.float64(0.0), dofs_0, V)]

    return msh, V, LinearProblem(a, L, bcs=bcs, petsc_options={"ksp_type": "preonly", "pc_type": "lu"}, petsc_options_prefix="q26_").solve()


# ── Solve ──────────────────────────────────────────────────────────────────────
ns      = [4, 8, 16, 32, 64, 128, 256]
results = [solve_supg(n) for n in ns]
msh_ref, V_ref, T_ref = results[-1]          # finest mesh = reference


# ── Non-matching interpolation via geometry point evaluation ───────────────────
def interp_to_fine(T_src, V_dst):
    msh_src = T_src.function_space.mesh
    gdim    = msh_src.geometry.dim
    coords  = V_dst.tabulate_dof_coordinates()          # (n_dofs, 3)
    pts     = np.ascontiguousarray(coords, dtype=np.float64)

    bb    = geometry.bb_tree(msh_src, msh_src.topology.dim)
    cands = geometry.compute_collisions_points(bb, pts)
    cells = geometry.compute_colliding_cells(msh_src, cands, pts)

    vals = np.zeros(pts.shape[0])
    p3   = np.zeros((1, 3))
    for i in range(pts.shape[0]):
        c = cells.links(i)
        if len(c):
            p3[0, :] = pts[i]
            vals[i] = T_src.eval(p3, c[:1])[0]

    T_dst = fem.Function(V_dst)
    T_dst.x.array[:] = vals
    return T_dst


# ── L² error against reference ─────────────────────────────────────────────────
hs, err_L2 = [], []

for i, n in enumerate(ns[:-1]):
    T_h       = results[i][2]
    T_h_fine  = interp_to_fine(T_h, V_ref)

    L2 = msh_ref.comm.allreduce(
             fem.assemble_scalar(
                 fem.form((T_h_fine - T_ref) ** 2 * dx)), op=MPI.SUM) ** 0.5

    hs.append(1.0 / n)
    err_L2.append(L2)
    print(f"n={n:4d}   h={1/n:.5f}   ||T_h - T_ref||_L2 = {L2:.3e}")

hs, err_L2 = np.array(hs), np.array(err_L2)
rates = np.log(err_L2[:-1] / err_L2[1:]) / np.log(hs[:-1] / hs[1:])
print("\nConvergence rates:", np.round(rates, 2))


# ── Plots ──────────────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))

# — Convergence —
ax1.loglog(hs, err_L2, "o-", color="#1f77b4", lw=1.8, ms=7, zorder=3,
           label=r"$\|T_h - T_{\mathrm{ref}}\|_{L^2}$")
ax1.loglog(hs, err_L2[0] * (hs / hs[0]) ** 2, "--", color="#d62728", lw=1.4,
           label=r"$\mathcal{O}(h^2)$")
ax1.loglog(hs, err_L2[0] * (hs / hs[0]) ** 1, ":",  color="#ff7f0e", lw=1.4,
           label=r"$\mathcal{O}(h)$")
for h, e, r in zip(hs[1:], err_L2[1:], rates):
    ax1.annotate(f"{r:.2f}", xy=(h, e), xytext=(6, 2),
                 textcoords="offset points", fontsize=9, color="#2ca02c")
ax1.set_xlabel(r"$h$", fontsize=13)
ax1.set_ylabel(r"$\|T_h - T_{\mathrm{ref}}\|_{L^2(\Omega)}$", fontsize=12)
ax1.set_title("SUPG P1 — convergence under mesh refinement", fontsize=12)
ax1.legend(fontsize=11)
ax1.grid(True, which="both", ls=":", alpha=0.5)

# — Solution on finest mesh —
c2d = V_ref.tabulate_dof_coordinates()
tcf = ax2.tricontourf(c2d[:, 0], c2d[:, 1], T_ref.x.array.real,
                      levels=40, cmap="RdYlBu_r")
plt.colorbar(tcf, ax=ax2, label=r"$T$")
ax2.set_xlabel(r"$x_1$", fontsize=13)
ax2.set_ylabel(r"$x_2$", fontsize=13)
ax2.set_title(fr"SUPG solution  ($n={ns[-1]}$,  $\alpha={alpha_val}$)", fontsize=12)
ax2.set_aspect("equal")

plt.tight_layout()
plt.savefig("supg_convergence.png", dpi=150, bbox_inches="tight")
plt.show()