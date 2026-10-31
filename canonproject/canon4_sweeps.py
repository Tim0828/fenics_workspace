"""
    Canon 4 Parametric Sweeps: Couette flow with outlet pressure condition 
    and gravity, using SUPG and PSPG stabilization.
"""

from mpi4py import MPI
import pyvista # For parallel computing. Must be loaded first
from dolfinx import fem, io
import dolfinx
import numpy as np
import ufl
import gmsh
from dolfinx.mesh import locate_entities_boundary
from dolfinx.fem import (
    Constant,
    Function,
    dirichletbc,
    form,
    functionspace,
    locate_dofs_topological,
)
from ufl import Measure, div, inner, dot, nabla_grad, sym, grad, FacetNormal, sqrt
from petsc4py import PETSc
from basix.ufl import element, mixed_element
import matplotlib.pyplot as plt

# User-provided helpers (ensure these are in your path)
from scifem import create_entity_markers 
from canon_helpers import create_canon_gmsh_model_var

def run_simulation(h_target, G_val, belt_u_val):
    """
    Runs the FEniCSx canon4 simulation for a given mesh size, 
    pressure gradient, and belt velocity. Returns the outlet flux.
    """
    # Fixed physical parameters
    p_atm = 0.0
    T_in = 473.15 
    mu_val = 1.6e-5 

    # Geometry parameters [m]
    Ho = 4e-4         
    L = 4.0e-3           
    H = 2.9e-3           
    dim = 2           
    mesh_order = 1    

    ## == GEOMETRY and MESH ==
    gmsh_model = create_canon_gmsh_model_var(dim, Ho, L, H, mesh_order, h_target, coarsening_level=1e-4)
    mesh_data = io.gmsh.model_to_mesh(gmsh_model, MPI.COMM_WORLD, rank=0, gdim=2)
    mesh = mesh_data.mesh
    n = FacetNormal(mesh)

    # Boundary markers
    tol = 1e-12
    marker_outlet = lambda xy: np.isclose(xy[0], 0.0) & (xy[1] <= Ho - tol) & (xy[1] >= 0.0 + tol) 
    marker_right = lambda xy: np.isclose(xy[0], L) & (xy[1] >= 0.0 + tol)
    marker_bottom = lambda xy: np.isclose(xy[1], 0.0)
    marker_others = lambda xy: (
          np.isclose(xy[1], H)
        | (np.isclose(xy[0], Ho/2) & (xy[1] >= Ho - tol))
        | (np.isclose(xy[1], Ho)   & (xy[0] <= Ho/2 + tol))
    )
    
    tag_outlet, tag_right, tag_bottom, tag_others = 1, 2, 3, 4
    on_boundary = True 
    mesh_tags = create_entity_markers(mesh, mesh.topology.dim-1,
                                      [(tag_outlet,marker_outlet,on_boundary),
                                       (tag_right,marker_right,on_boundary),
                                       (tag_bottom,marker_bottom,on_boundary),
                                       (tag_others,marker_others,on_boundary)])

    ## == FUNCTION SPACES ==
    u_el = element("Lagrange", mesh.basix_cell(), 2, shape=(mesh.geometry.dim,))
    p_el = element("Lagrange", mesh.basix_cell(), 1)
    W_el = mixed_element([u_el, p_el])
    W = functionspace(mesh, W_el)
    W0, W1 = W.sub(0), W.sub(1)
    V, WV_map = W0.collapse()
    P, WP_map = W1.collapse()

    def get_dofs(tag):
        return fem.locate_dofs_topological(V=(W0, V), entity_dim=mesh.topology.dim-1, entities=mesh_tags.find(tag))

    ## == BOUNDARY CONDITIONS ==
    # Define closures to capture the loop variables (belt_u_val, G_val)
    def bottom_velocity_profile(xy):
        return np.stack([np.ones(xy.shape[1]) * belt_u_val, np.zeros(xy.shape[1])], axis=0)

    def zero_velocity(xy):
        return np.stack([np.zeros(xy.shape[1]), np.zeros(xy.shape[1])], axis=0)

    def couette_poiseuille_velocity_profile(xy):
        return np.stack([belt_u_val * (1 - xy[1, :]/H) + G_val/(2 * mu_val) * xy[1, :] * (H - xy[1, :]), np.zeros(xy.shape[1])], axis=0)

    inlet_velocity_profile = Function(V)
    inlet_velocity_profile.interpolate(couette_poiseuille_velocity_profile)
    bc_inlet = fem.dirichletbc(inlet_velocity_profile, dofs=get_dofs(tag_right), V=W0)

    belt_velocity = Function(V)
    belt_velocity.interpolate(bottom_velocity_profile)
    bc_belt = fem.dirichletbc(belt_velocity, dofs=get_dofs(tag_bottom), V=W0)

    noslip = fem.Function(V)
    noslip.interpolate(zero_velocity)
    bc0 = fem.dirichletbc(noslip, dofs=get_dofs(tag_others), V=W0)

    bcs = [bc_belt, bc0, bc_inlet]

    ## == VARIATIONAL PROBLEM ==
    (v, q) = ufl.TestFunctions(W)
    u_p = fem.Function(W)
    u, p = ufl.split(u_p)

    dx = Measure('dx', domain=mesh)
    ds = Measure('ds', domain=mesh, subdomain_data=mesh_tags)

    mu = fem.Constant(mesh, PETSc.ScalarType(mu_val)) 
    g = fem.Constant(mesh, PETSc.ScalarType((0.0, -9.81))) 
    patm = fem.Constant(mesh, PETSc.ScalarType(p_atm)) 
    M = fem.Constant(mesh, PETSc.ScalarType(0.01801528)) 
    R = fem.Constant(mesh, PETSc.ScalarType(8.314462618)) 
    p_in = fem.Constant(mesh, PETSc.ScalarType(101325.0)) 
    T = fem.Constant(mesh, PETSc.ScalarType(T_in)) 

    rho = p_in * M / (R * T)
    nu = mu / rho 

    def epsilon(u):
        return sym(nabla_grad(u))

    # STOKES INITIAL GUESS
    F_stokes = (dot(q, div(u)) * dx - dot(div(v), p) * dx 
                + inner(2*nu*epsilon(u), epsilon(v)) * dx - patm * dot(v, n) * ds(tag_outlet))
    J_stokes = ufl.derivative(F_stokes, u_p, ufl.TrialFunction(W))
    stokes_problem = fem.petsc.NonlinearProblem(
        F_stokes, u_p, bcs=bcs, J=J_stokes,
        petsc_options={"snes_type":"newtonls","ksp_type":"preonly",
                       "pc_type":"lu","pc_factor_mat_solver_type":"mumps"},
                       petsc_options_prefix="canonproject/canon4_sweeps_"
    )
    u_old = fem.Function(V, name="u_old") # for tau later

    stokes_problem.solve() 

    # NAVIER-STOKES WITH SUPG/PSPG
    LHS_galerkin = (rho * inner(dot(u, nabla_grad(u)), v) * dx + dot(q, div(u)) * dx
                    - dot(div(v), p) * dx + inner(2 * nu * epsilon(u), epsilon(v)) * dx)
    RHS_galerkin = patm * dot(v, n) * ds(tag_outlet) + dot(rho * g, v) * dx

    residual = rho * dot(u, nabla_grad(u)) + grad(p) - div(2 * nu * epsilon(u)) - rho * g
    
    u_old.x.array[:] = u_p.sub(0).collapse().x.array # using static Stokes solution for tau computation
    # Stabilization parameter
    u_norm = sqrt(dot(u_old, u_old) + 1e-12)
    tau = 1.0 / sqrt((2.0 * u_norm / h_target)**2 + (4.0 * nu / h_target**2)**2)

    LHS_supg = tau * dot(residual, rho * dot(u, nabla_grad(v))) * dx
    LHS_pspg = tau * dot(grad(q), residual) * dx

    F = (LHS_galerkin + LHS_supg + LHS_pspg) - RHS_galerkin
    J = ufl.derivative(F, u_p, ufl.TrialFunction(W))

    problem = fem.petsc.NonlinearProblem(
        F, u_p, bcs=bcs, J=J,
        petsc_options={"snes_type": "newtonls", "ksp_type": "preonly",
                       "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"},
                       petsc_options_prefix="canonproject/canon4_sweeps_"
    )
    problem.solve()

    # EXTRACT VELOCITY & COMPUTE FLUX
    u_out = fem.Function(V)
    u_out.x.array[:] = u_p.x.array[WV_map]
    
    # Compute the volumetric flow rate over the outlet directly
    flux_form = fem.form(dot(u_out, n) * ds(tag_outlet))
    flux = mesh.comm.allreduce(fem.assemble_scalar(flux_form), op=MPI.SUM)

    # flux at inlet
    inlet_flux_form = fem.form(dot(inlet_velocity_profile, n) * ds(tag_right))
    inlet_flux = mesh.comm.allreduce(fem.assemble_scalar(inlet_flux_form), op=MPI.SUM)
    print(f"parameters: h={h_target:.2e}, G={G_val:.2e}, belt_u={belt_u_val:.2f}")
    print(f"Computed inlet flux: {inlet_flux:.6e} m^2/s, outlet flux: {flux:.6e} m^2/s")

    # get pressure at (x=L-H0, y=H/2) for pressure validation
    p_out = fem.Function(P)
    p_out.x.array[:] = u_p.x.array[WP_map]
    point = np.array([[L-Ho], [H/2], [0]]) # Point at which to evaluate pressure
    bb_tree = dolfinx.geometry.bb_tree(mesh, mesh.topology.dim)
    cell_candidates = dolfinx.geometry.compute_collisions_points(bb_tree, point.T)
    colliding_cells = dolfinx.geometry.compute_colliding_cells(mesh, cell_candidates, point.T)

    cells = []
    points_on_proc = []
    for i, point in enumerate(point.T):
        if len(colliding_cells.links(i)) > 0:
            points_on_proc.append(point)
            cells.append(colliding_cells.links(i)[0])

    points_on_proc = np.array(points_on_proc, dtype=np.float64)
    p_eval = p_out.eval(points_on_proc, cells)
    p = p_eval[0] if len(p_eval) > 0 else None

    return flux, p, inlet_flux

# =====================================================================
# Main execution block for Parametric Sweeps
# =====================================================================
run_h = False
run_G = True
run_belt = False
folder = './canonproject/output/'


if __name__ == "__main__":
    # Baseline Parameters
    base_h = 4e-4/10
    base_G = -1e-4
    base_belt_u = -4/3

    print("--- Starting Parametric Studies ---")
    if run_h:
        # 1. Convergence of Flow Rate over Mesh Size (h)
        print("\nStudy 1: Mesh Convergence")
        h_vals = [base_h * 4, base_h * 2, base_h, base_h / 2, base_h / 3.5, base_h / 5] # Sweeping from coarse to fine
        flux_h = []
        inlet_fluxes = []
        for h in h_vals:
            f, _, inlet_flux = run_simulation(h, base_G, base_belt_u)
            flux_h.append(f)
            inlet_fluxes.append(inlet_flux)
            print(f"  h = {h:.2e} m -> Flux = {f:.6e} m^2/s")
        np.savez(f'{folder}canon4_sweep_h_results.npz', h_vals=h_vals, flux_h=flux_h, inlet_flux=inlet_fluxes)
    else:
        h_data = np.load(f'{folder}canon4_sweep_h_results.npz', allow_pickle=True)
        h_vals = h_data['h_vals']
        flux_h = h_data['flux_h']
        inlet_fluxes = h_data['inlet_flux']

    if run_G:
        # 2. Flow Rate as a Function of Pressure p
        print("\nStudy 2: Pressure Gradient (G)")
        G_vals = np.linspace(0, -1e5, 5) # Sweeping from 0 to -1
        flux_G = []
        p_vals = []
        for G in G_vals:
            f, p, _ = run_simulation(base_h/2, G, base_belt_u)
            flux_G.append(f)
            p_vals.append(p)
            print(f"  p = {p:.2e} Pa -> Flux = {f:.6e} m^2/s")
        np.savez(f'{folder}canon4_sweep_G_results.npz', G_vals=G_vals, flux_G=flux_G, p_vals=p_vals)
    else:
        G_data = np.load(f'{folder}canon4_sweep_G_results.npz', allow_pickle=True)
        G_vals = G_data['G_vals']
        flux_G = G_data['flux_G']
        p_vals = G_data['p_vals']

    if run_belt:
        # 3. Flow Rate as a Function of Belt Velocity (belt_u)
        print("\nStudy 3: Belt Velocity")
        belt_vals = np.linspace(0, 10* base_belt_u, 5) # Sweeping from 0 to -3 m/s
        flux_belt = []
        for bu in belt_vals:
            f, _, _ = run_simulation(base_h/2, base_G, bu)
            flux_belt.append(f)
            print(f"  belt_u = {bu:.2f} m/s -> Flux = {f:.6e} m^2/s")
        np.savez(f'{folder}canon4_sweep_belt_results.npz', belt_vals=belt_vals, flux_belt=flux_belt)
    else:
        belt_data = np.load(f'{folder}canon4_sweep_belt_results.npz', allow_pickle=True)
        belt_vals = belt_data['belt_vals']
        flux_belt = belt_data['flux_belt']

    # =================================================================
    # Plotting the Results
    # =================================================================
    if MPI.COMM_WORLD.rank == 0:
        fig, axs = plt.subplots(1, 3, figsize=(15, 5))

        # Plot 1: Mesh Convergence
        axs[0].plot(h_vals, flux_h, 'o-', color='blue')
        axs[0].axhline(np.abs(inlet_fluxes[-1]), label=f'Inlet Flux = {inlet_fluxes[-1]:.2e} m^2/s')
        axs[0].set_title('Mesh Convergence')
        axs[0].set_xlabel('Mesh Size $h$ (m)')
        axs[0].set_ylabel('Flow Rate ($m^2/s$)')
        axs[0].set_xscale('log')
        axs[0].invert_xaxis() # Smaller h on the right
        axs[0].grid(True)
        axs[0].legend()

        # Plot 2: Pressure Gradient
        axs[1].plot(p_vals, flux_G, 's-', color='red')
        axs[1].set_title('Flow Rate vs. Chamber Pressure')
        axs[1].set_xlabel('Pressure $p$ (Pa)')
        axs[1].set_ylabel('Flow Rate ($m^2/s$)')
        axs[1].grid(True)

        # Plot 3: Belt Velocity
        axs[2].plot(belt_vals, flux_belt, '^-', color='green')
        axs[2].set_title('Flow Rate vs. Belt Velocity')
        axs[2].set_xlabel('Belt Velocity (m/s)')
        axs[2].set_ylabel('Flow Rate ($m^2/s$)')
        axs[2].invert_xaxis() # More negative belt_u on the right
        axs[2].grid(True)

        plt.tight_layout()
        plt.savefig(f'{folder}canon4_sweeps.png', dpi=300)
        print("\nStudies complete. Results saved to 'canon4_sweeps.png'.")

