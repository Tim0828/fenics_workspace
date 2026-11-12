"""Incompressible Navier-Stokes in a channel with an obstacle (DOLFINx).

Conventions (see dev_plan.md, section 0):

* Pressure is kinematic (p / rho); there is no density parameter.
* The viscous term is written in gradient (Laplace) form, so the natural
  outlet condition is the do-nothing condition (-p I + nu grad(u)) n = 0, as
  in the DFG benchmark. A Poiseuille flow satisfies it exactly. The symmetric
  form (traction-free outlet) is available as ``viscous_form="symmetric"``.
* The pressure level is fixed by the outlet condition (p ~ 0 there).
* Coefficients use C = 2 F / (U_ref^2 L_ref), with the fixed reference length
  ``geometry.reference_length`` (the DFG cylinder diameter).

Time stepping is BDF2 (backward Euler for the first step) with the
convecting velocity extrapolated to t_{n+1}. Velocity and pressure are both
solved at t_{n+1}, and forces are evaluated at the same level.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import dolfinx.fem.petsc  # noqa: F401  (explicit import, see D13)
import dolfinx.geometry
import numpy as np
import ufl
from basix.ufl import element, mixed_element
from dolfinx import fem
from mpi4py import MPI
from petsc4py import PETSc

from aerodynamics.geometry import INLET, OBSTACLE, OUTLET, WALLS, ChannelGeometry

MUMPS = {"ksp_type": "preonly", "pc_type": "lu",
         "pc_factor_mat_solver_type": "mumps"}


class SolverError(RuntimeError):
    """A nonlinear or linear solve did not converge."""


def parabolic_profile(x, geometry: ChannelGeometry, mean_speed: float):
    """Inflow velocity with the given mean speed (maximum = 1.5 * mean)."""
    h = geometry.height
    values = np.zeros((2, x.shape[1]))
    values[0] = 6.0 * mean_speed * x[1] * (h - x[1]) / h ** 2
    return values


# Inflow time factors g(t), multiplying the parabolic profile.
def constant_inflow(t: float) -> float:
    return 1.0


def sine_ramp(ramp_time: float) -> Callable[[float], float]:
    """sin(pi t / (2 T_r)) for t < T_r, then 1. Compatible with u_0 = 0."""
    def factor(t: float) -> float:
        return float(np.sin(0.5 * np.pi * t / ramp_time)) if t < ramp_time else 1.0
    return factor


def dfg_2d3(t: float) -> float:
    """Inflow factor of the DFG 2D-3 benchmark, sin(pi t / 8)."""
    return float(np.sin(np.pi * t / 8.0))


@dataclass
class ForceCoefficients:
    drag: float
    lift: float
    drag_pressure: float
    lift_pressure: float
    drag_viscous: float
    lift_viscous: float
    drag_volume: float
    lift_volume: float


class PointEvaluator:
    """Evaluate FE functions at fixed points, MPI-safe.

    Every rank returns the full ``(n_points, value_size)`` array. Points that
    lie marginally outside the discrete domain (e.g. on the exact circle when
    the mesh only approximates it) are evaluated in the closest cell.
    """

    def __init__(self, mesh, points: np.ndarray, max_distance: float = 1e-3):
        self.mesh = mesh
        points = np.asarray(points, dtype=np.float64)
        self.n = len(points)
        self.points = np.zeros((self.n, 3))
        self.points[:, :points.shape[1]] = points
        tdim = mesh.topology.dim
        num_cells = mesh.topology.index_map(tdim).size_local
        tree = dolfinx.geometry.bb_tree(mesh, tdim, padding=max_distance,
                                        entities=np.arange(num_cells, dtype=np.int32))
        candidates = dolfinx.geometry.compute_collisions_points(tree, self.points)
        colliding = dolfinx.geometry.compute_colliding_cells(mesh, candidates,
                                                             self.points)
        cells = np.full(self.n, -1, dtype=np.int32)
        for i in range(self.n):
            links = colliding.links(i)
            if len(links):
                cells[i] = links[0]
        missing = np.flatnonzero(cells < 0)
        if len(missing):
            # Closest owned cell among the bounding-box candidates.
            for i in missing:
                links = candidates.links(i)
                if not len(links):
                    continue
                distances = dolfinx.geometry.squared_distance(
                    mesh, tdim, links, np.repeat(self.points[i:i + 1],
                                                 len(links), axis=0))
                j = int(np.argmin(distances))
                if distances[j] <= max_distance ** 2:
                    cells[i] = links[j]
        # Resolve points found on several ranks: the lowest rank owns them.
        found = np.where(cells >= 0, mesh.comm.rank, mesh.comm.size)
        owner = np.empty_like(found)
        mesh.comm.Allreduce(found, owner, op=MPI.MIN)
        self.local = np.flatnonzero(owner == mesh.comm.rank)
        self.cells = cells[self.local]
        self.found = owner < mesh.comm.size

    def __call__(self, function: fem.Function) -> np.ndarray:
        size = int(np.prod(function.ufl_shape)) if function.ufl_shape else 1
        values = np.zeros((self.n, size))
        if len(self.local):
            values[self.local] = function.eval(self.points[self.local],
                                               self.cells).reshape(-1, size)
        total = np.zeros_like(values)
        self.mesh.comm.Allreduce(values, total, op=MPI.SUM)
        total[~self.found] = np.nan
        return total


class ChannelFlow:
    """Taylor-Hood (P_k / P_{k-1}) Navier-Stokes solver for one geometry."""

    def __init__(self, mesh, facet_tags, geometry: ChannelGeometry,
                 viscosity: float, reference_speed: float, degree: int = 2,
                 viscous_form: str = "gradient"):
        if viscous_form not in ("gradient", "symmetric"):
            raise ValueError(f"Unknown viscous_form {viscous_form!r}")
        self.mesh = mesh
        self.facet_tags = facet_tags
        self.geometry = geometry
        self.viscosity = viscosity
        self.reference_speed = reference_speed
        self.viscous_form = viscous_form
        gdim = mesh.geometry.dim
        fdim = mesh.topology.dim - 1

        cell = mesh.basix_cell()
        W = fem.functionspace(mesh, mixed_element([
            element("Lagrange", cell, degree, shape=(gdim,)),
            element("Lagrange", cell, degree - 1),
        ]))
        self.W = W
        self.V, self.velocity_map = W.sub(0).collapse()
        self.Q, self.pressure_map = W.sub(1).collapse()

        # Dirichlet data. The inlet function holds the profile for mean speed
        # 1 and is rescaled in place by ``set_inflow``.
        self._unit_inlet = fem.Function(self.V)
        self._unit_inlet.interpolate(
            lambda x: parabolic_profile(x, geometry, 1.0))
        self.inlet = fem.Function(self.V)
        zero = fem.Function(self.V)
        mesh.topology.create_connectivity(fdim, mesh.topology.dim)

        def dofs(tag):
            return fem.locate_dofs_topological(
                (W.sub(0), self.V), fdim, facet_tags.find(tag))

        self.bcs = [
            fem.dirichletbc(self.inlet, dofs(INLET), W.sub(0)),
            fem.dirichletbc(zero, dofs(WALLS), W.sub(0)),
        ]
        if geometry.has_obstacle:
            self.bcs.append(fem.dirichletbc(zero, dofs(OBSTACLE), W.sub(0)))

        self.state = fem.Function(W)            # (u, p) at t_{n+1}
        self.u_n = fem.Function(self.V)         # u at t_n
        self.u_nm1 = fem.Function(self.V)       # u at t_{n-1}
        self.velocity = fem.Function(self.V, name="velocity")
        self.pressure = fem.Function(self.Q, name="pressure")

        self.dx = ufl.Measure("dx", domain=mesh)
        self.ds = ufl.Measure("ds", domain=mesh, subdomain_data=facet_tags)
        self.n = ufl.FacetNormal(mesh)

        # Test function for the volume (Babuska-Miller) force: equal to a unit
        # vector on the obstacle and zero at all other boundary dofs.
        self._force_test = [fem.Function(self.V), fem.Function(self.V)]
        if geometry.has_obstacle:
            obstacle_dofs = fem.locate_dofs_topological(
                self.V, fdim, facet_tags.find(OBSTACLE))
            bs = self.V.dofmap.index_map_bs
            for component, function in enumerate(self._force_test):
                function.x.array[obstacle_dofs * bs + component] = 1.0
                function.x.scatter_forward()

        self._steady_problem = None
        self._transient_problem = None
        self._force_forms = None
        self.time = 0.0
        self._steps_taken = 0
        self.set_inflow(0.0)

    # ------------------------------------------------------------------ forms
    def viscous_term(self, u, v):
        nu = self.viscosity
        if self.viscous_form == "symmetric":
            return 2 * nu * ufl.inner(ufl.sym(ufl.grad(u)), ufl.sym(ufl.grad(v)))
        return nu * ufl.inner(ufl.grad(u), ufl.grad(v))

    def _momentum(self, u, p, v, advecting, time_derivative=None):
        """Momentum residual tested with ``v`` (without boundary terms)."""
        form = (ufl.dot(ufl.dot(ufl.grad(u), advecting), v)
                + self.viscous_term(u, v) - p * ufl.div(v))
        if time_derivative is not None:
            form = form + ufl.dot(time_derivative, v)
        return form * self.dx

    def set_inflow(self, mean_speed: float):
        self.inlet.x.array[:] = mean_speed * self._unit_inlet.x.array
        self.inlet.x.scatter_forward()
        self.inflow_speed = mean_speed

    def _split_state(self):
        self.velocity.x.array[:] = self.state.x.array[self.velocity_map]
        self.pressure.x.array[:] = self.state.x.array[self.pressure_map]
        self.velocity.x.scatter_forward()
        self.pressure.x.scatter_forward()

    @staticmethod
    def _check(solver, what: str):
        reason = solver.getConvergedReason()
        if reason <= 0:
            raise SolverError(f"{what} did not converge (PETSc reason {reason})")
        return reason

    # ----------------------------------------------------------------- steady
    def _build_steady(self):
        u, p = ufl.split(self.state)
        v, q = ufl.TestFunctions(self.W)
        residual = self._momentum(u, p, v, advecting=u) - q * ufl.div(u) * self.dx
        self._steady_problem = fem.petsc.NonlinearProblem(
            residual, self.state, bcs=self.bcs,
            J=ufl.derivative(residual, self.state, ufl.TrialFunction(self.W)),
            petsc_options_prefix="steady_ns_",
            petsc_options={**MUMPS, "snes_type": "newtonls",
                           "snes_linesearch_type": "bt", "snes_rtol": 1e-10,
                           "snes_atol": 1e-10, "snes_stol": 0.0,
                           "snes_max_it": 30},
        )

    def solve_steady(self, mean_speed: float, continuation_steps: int = 1,
                     max_attempts: int = 3) -> dict:
        """Newton solve with continuation in the inflow speed.

        If Newton fails, the solve restarts from zero with twice as many
        continuation steps, up to ``max_attempts`` times. Raises
        ``SolverError`` if all attempts fail.
        """
        if self._steady_problem is None:
            self._build_steady()
        snes = self._steady_problem.solver
        steps = continuation_steps
        for _ in range(max_attempts):
            self.state.x.array[:] = 0.0
            try:
                iterations = []
                for speed in np.linspace(mean_speed / steps, mean_speed, steps):
                    self.set_inflow(speed)
                    self._steady_problem.solve()
                    self._check(snes, f"Steady Newton at U={speed:g}")
                    iterations.append(snes.getIterationNumber())
                self._split_state()
                self.time = 0.0
                self._steps_taken = 0
                return {"continuation_steps": steps,
                        "newton_iterations": iterations}
            except SolverError:
                steps *= 2
        raise SolverError(f"Steady solve failed after {max_attempts} attempts")

    # -------------------------------------------------------------- transient
    def _build_transient(self):
        u, p = ufl.TrialFunctions(self.W)
        v, q = ufl.TestFunctions(self.W)
        self.dt = fem.Constant(self.mesh, PETSc.ScalarType(1.0))
        # BDF coefficients: (a0 u^{n+1} + a1 u^n + a2 u^{n-1}) / dt and
        # extrapolated convecting velocity e1 u^n + e2 u^{n-1}.
        self._bdf = [fem.Constant(self.mesh, PETSc.ScalarType(0.0))
                     for _ in range(5)]
        a0, a1, a2, e1, e2 = self._bdf
        advecting = e1 * self.u_n + e2 * self.u_nm1
        history = (a1 * self.u_n + a2 * self.u_nm1) / self.dt
        a = (self._momentum(u, p, v, advecting, time_derivative=a0 * u / self.dt)
             - q * ufl.div(u) * self.dx)
        L = -ufl.dot(history, v) * self.dx
        self._transient_problem = fem.petsc.LinearProblem(
            a, L, bcs=self.bcs, u=self.state,
            petsc_options_prefix="transient_ns_", petsc_options=MUMPS)

        # Volume force: the discrete momentum residual tested with the force
        # test functions, using exactly the terms of the time step.
        u1, p1 = ufl.split(self.state)
        dudt = (a0 * u1 + a1 * self.u_n + a2 * self.u_nm1) / self.dt
        self._transient_volume_forms = [
            fem.form(self._momentum(u1, p1, phi, advecting, dudt))
            for phi in self._force_test
        ]

    def start_transient(self, initial_velocity: fem.Function | None = None,
                        time: float = 0.0):
        """Set the initial state. Defaults to fluid at rest."""
        if self._transient_problem is None:
            self._build_transient()
        if initial_velocity is None:
            self.u_n.x.array[:] = 0.0
        else:
            self.u_n.x.array[:] = initial_velocity.x.array
        self.u_n.x.scatter_forward()
        self.u_nm1.x.array[:] = self.u_n.x.array
        self.state.x.array[self.velocity_map] = self.u_n.x.array
        self._split_state()
        self.time = time
        self._steps_taken = 0

    def step(self, dt: float, inflow_factor: Callable[[float], float]):
        """Advance one time step to t + dt (BDF1 for the first step)."""
        a0, a1, a2, e1, e2 = self._bdf
        if self._steps_taken == 0:
            values = (1.0, -1.0, 0.0, 1.0, 0.0)
        else:
            values = (1.5, -2.0, 0.5, 2.0, -1.0)
        for constant, value in zip(self._bdf, values):
            constant.value = value
        self.dt.value = dt
        self.set_inflow(self.reference_speed * inflow_factor(self.time + dt))
        self._transient_problem.solve()
        self._check(self._transient_problem.solver, f"Time step t={self.time + dt:g}")
        self.time += dt
        self._steps_taken += 1
        self._split_state()
        # Volume forces must be assembled before the history is shifted.
        self._last_volume_force = self._assemble_volume(self._transient_volume_forms)
        self.u_nm1.x.array[:] = self.u_n.x.array
        self.u_n.x.array[:] = self.velocity.x.array

    # ----------------------------------------------------------------- forces
    def _assemble(self, form) -> float:
        return self.mesh.comm.allreduce(fem.assemble_scalar(form), op=MPI.SUM)

    def _assemble_volume(self, forms) -> tuple[float, float]:
        # Force on the obstacle = - momentum residual tested with phi.
        return tuple(-self._assemble(form) for form in forms)

    def _build_force_forms(self):
        u, p = ufl.split(self.state)
        n = self.n
        ds = self.ds(OBSTACLE)
        # n is the outward normal of the fluid domain, so the force on the
        # obstacle is -int sigma n ds, with sigma = -p I + 2 nu eps(u).
        viscous = 2 * self.viscosity * ufl.sym(ufl.grad(u)) * n
        forms = {}
        for name, e in (("drag", ufl.as_vector((1.0, 0.0))),
                        ("lift", ufl.as_vector((0.0, 1.0)))):
            forms[f"{name}_pressure"] = fem.form(p * ufl.dot(n, e) * ds)
            forms[f"{name}_viscous"] = fem.form(-ufl.dot(viscous, e) * ds)
        self._force_forms = forms
        self._steady_volume_forms = [
            fem.form(self._momentum(u, p, phi, advecting=u))
            for phi in self._force_test
        ]

    def forces(self) -> ForceCoefficients:
        """Force coefficients on the obstacle for the current state.

        Surface integrals give the pressure / viscous split. The volume
        integral is the discrete reaction force and is the more accurate
        total. Call directly after ``solve_steady`` or ``step``.
        """
        if not self.geometry.has_obstacle:
            raise ValueError("No obstacle in this geometry")
        if self._force_forms is None:
            self._build_force_forms()
        scale = 2.0 / (self.reference_speed ** 2 * self.geometry.reference_length)
        values = {k: scale * self._assemble(f) for k, f in self._force_forms.items()}
        if self._steps_taken > 0:
            volume = self._last_volume_force
        else:
            volume = self._assemble_volume(self._steady_volume_forms)
        return ForceCoefficients(
            drag=values["drag_pressure"] + values["drag_viscous"],
            lift=values["lift_pressure"] + values["lift_viscous"],
            drag_volume=scale * volume[0], lift_volume=scale * volume[1],
            **values,
        )

    def flux(self, tag: int) -> float:
        u, _ = ufl.split(self.state)
        return self._assemble(fem.form(ufl.dot(u, self.n) * self.ds(tag)))

    def boundary_tags(self):
        return (INLET, OUTLET, WALLS) + ((OBSTACLE,) if self.geometry.has_obstacle else ())
