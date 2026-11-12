# Aerodynamics simulation: model, discretisation and code

This document describes the FEM reference solver in `aerodynamics/`: the
equations it solves, the boundary conditions, how they are discretised, how
aerodynamic quantities are computed, and where each part lives in the code.
The overall project plan is in [dev_plan.md](dev_plan.md); usage and the data
archive layout are in [README.md](README.md).

## 1. Problem setup

Two-dimensional incompressible flow through a channel past a circular
obstacle. The default dimensions are those of the DFG / Schäfer–Turek (1996)
benchmark.

```
 y=H  ┌──────────────────────────────────────────────────────────┐  Γ_wall
      │                                                          │
 Γ_in │ →      ●  (x_c, y_c), radius r                           │ Γ_out
      │ →         Γ_obs                                          │
 y=0  └──────────────────────────────────────────────────────────┘  Γ_wall
     x=0                                                        x=L
```

| Symbol | Meaning | Default | Code |
|---|---|---|---|
| $L, H$ | channel length, height | 2.2, 0.41 | `ChannelGeometry.length`, `.height` |
| $(x_c, y_c)$ | obstacle centre | (0.2, 0.2) | `.obstacle_x`, `.obstacle_y` |
| $r$, $D=2r$ | radius and diameter of the DFG circle (the obstacle can also be any `Shape`, see `shapes.py`) | 0.05, 0.1 | `.obstacle_radius`, `.diameter` |
| $\nu$ | kinematic viscosity | $10^{-3}$ | `viscosity` |
| $\bar U$ | mean inflow speed (reference speed) | case dependent | `reference_speed`, `--inflow-speed` |
| $L_\text{ref}$ | reference length for $Re$ and force coefficients, fixed while the shape changes | 0.1 ($=D$ of the DFG cylinder) | `.reference_length` |
| $Re = \bar U L_\text{ref}/\nu$ | Reynolds number | 20 (2D-1), 100 (2D-2) | `reynolds_number()` |

The fluid domain is $\Omega = (0,L)\times(0,H) \setminus \overline{B}$, with
$B$ the obstacle: the disc $B_r(x_c,y_c)$ for the DFG case, or the region
bounded by the curves of a `Shape`.
Its boundary is split into the inlet $\Gamma_\text{in}$ ($x=0$), the outlet
$\Gamma_\text{out}$ ($x=L$), the walls $\Gamma_\text{wall}$ ($y=0$ and $y=H$),
and the obstacle surface $\Gamma_\text{obs}$. $\mathbf n$ is always the unit
normal pointing **out of the fluid** (so into the obstacle on
$\Gamma_\text{obs}$).

## 2. Strong form

### 2.1 Governing equations

Unknowns: velocity $\mathbf u(\mathbf x,t)$ and **kinematic** pressure
$p = p_\text{phys}/\rho$. There is no density in the model.

$$
\begin{aligned}
\partial_t \mathbf u + (\mathbf u\cdot\nabla)\mathbf u
  - \nu\,\Delta\mathbf u + \nabla p &= \mathbf 0 &&\text{in } \Omega\times(0,T],\\
\nabla\cdot\mathbf u &= 0 &&\text{in } \Omega\times(0,T].
\end{aligned}
$$

For steady flow the time derivative is dropped.

The Cauchy stress of the (kinematic) fluid is

$$
\boldsymbol\sigma(\mathbf u,p) = -p\,\mathbf I + 2\nu\,\boldsymbol\varepsilon(\mathbf u),
\qquad
\boldsymbol\varepsilon(\mathbf u) = \tfrac12\big(\nabla\mathbf u + \nabla\mathbf u^{\mathsf T}\big).
$$

Because $\nabla\cdot\mathbf u = 0$, $\nabla\cdot(2\nu\boldsymbol\varepsilon(\mathbf u)) = \nu\Delta\mathbf u$,
so the momentum equation can be written either with the Laplacian or with
$\nabla\cdot\boldsymbol\sigma$. The two forms differ only in their natural
boundary condition (section 2.2).

### 2.2 Boundary conditions

| Boundary | Tag | Condition | Type |
|---|---|---|---|
| $\Gamma_\text{in}$ | 1 `INLET` | $\mathbf u = \mathbf g(y,t) = \big(6\bar U f(t)\,\dfrac{y(H-y)}{H^2},\ 0\big)$ | Dirichlet |
| $\Gamma_\text{out}$ | 2 `OUTLET` | $\nu\,\nabla\mathbf u\,\mathbf n - p\,\mathbf n = \mathbf 0$ (do-nothing) | natural |
| $\Gamma_\text{wall}$ | 3 `WALLS` | $\mathbf u = \mathbf 0$ (no slip) | Dirichlet |
| $\Gamma_\text{obs}$ | 4 `OBSTACLE` | $\mathbf u = \mathbf 0$ (no slip) | Dirichlet |

The inflow is parabolic with mean speed $\bar U f(t)$ and maximum
$1.5\,\bar U f(t)$ (`parabolic_profile`). The time factor $f(t)$ is one of:

| $f(t)$ | Used for | Code |
|---|---|---|
| $1$ | steady solves | `constant_inflow` |
| $\sin\!\big(\tfrac{\pi t}{2T_r}\big)$ for $t<T_r$, then $1$ | transient runs from rest (ramp time $T_r$, default 1) | `sine_ramp(T_r)` |
| $\sin(\pi t/8)$, $t\in[0,8]$ | DFG 2D-3 benchmark | `dfg_2d3` |

**Initial condition** (transient): $\mathbf u(\mathbf x,0) = \mathbf 0$. Since
$f(0)=0$ for both transient time factors, the initial condition and the inlet
data are compatible (no impulsive start).

**Outlet condition and pressure level.** The do-nothing condition is the one
used by the DFG benchmark. Fully developed Poiseuille flow satisfies it
exactly with $p=0$ at the outlet, so it also fixes the pressure level: no
extra pressure constraint is needed, and $p\approx 0$ on $\Gamma_\text{out}$.
The alternative traction-free condition $\boldsymbol\sigma\mathbf n = \mathbf 0$
belongs to the symmetric viscous form (`viscous_form="symmetric"`). Poiseuille
flow does not satisfy it, because of the shear term $\nu\,\partial_y u_x$, so
the default is the gradient form. A PINN outlet loss must use the same
condition as the FEM data:
$\big\|(-p\mathbf I + \tfrac{1}{Re}\nabla\mathbf u)\mathbf n\big\|^2$ in
nondimensional form.

### 2.3 Nondimensional form

The data generator records the scales; nondimensionalisation itself happens in
the PINN pipeline. With length $L_\text{ref}$, velocity $\bar U$, time $L_\text{ref}/\bar U$ and
pressure $\bar U^2$:

$$
\partial_{\hat t}\hat{\mathbf u} + (\hat{\mathbf u}\cdot\hat\nabla)\hat{\mathbf u}
 - \frac{1}{Re}\hat\Delta\hat{\mathbf u} + \hat\nabla\hat p = \mathbf 0,
\qquad \hat\nabla\cdot\hat{\mathbf u} = 0 .
$$

## 3. Weak form

### 3.1 Function spaces

$$
\begin{aligned}
V_{\mathbf g} &= \{\mathbf v\in H^1(\Omega)^2 : \mathbf v = \mathbf g \text{ on } \Gamma_\text{in},\
  \mathbf v = \mathbf 0 \text{ on } \Gamma_\text{wall}\cup\Gamma_\text{obs}\},\\
V_0 &= \{\mathbf v\in H^1(\Omega)^2 : \mathbf v = \mathbf 0 \text{ on } \Gamma_\text{in}\cup\Gamma_\text{wall}\cup\Gamma_\text{obs}\},\\
Q &= L^2(\Omega).
\end{aligned}
$$

Test functions vanish on all Dirichlet boundaries but **not** on the outlet.

### 3.2 Derivation

Multiply the momentum equation by $\mathbf v\in V_0$ and the continuity
equation by $q\in Q$, integrate over $\Omega$, and integrate the viscous and
pressure terms by parts:

$$
\int_\Omega(-\nu\Delta\mathbf u + \nabla p)\cdot\mathbf v\,dx
= \int_\Omega \nu\nabla\mathbf u:\nabla\mathbf v - p\,\nabla\cdot\mathbf v\,dx
- \int_{\partial\Omega}(\nu\nabla\mathbf u\,\mathbf n - p\,\mathbf n)\cdot\mathbf v\,ds .
$$

The boundary integral vanishes on $\Gamma_\text{in}$, $\Gamma_\text{wall}$ and
$\Gamma_\text{obs}$ because $\mathbf v=\mathbf 0$ there. On
$\Gamma_\text{out}$ it vanishes because of the do-nothing condition. That is
why this condition is called *natural*: it is built into the weak form and
never imposed explicitly.

### 3.3 Steady problem

Find $(\mathbf u,p)\in V_{\mathbf g}\times Q$ such that for all
$(\mathbf v,q)\in V_0\times Q$

$$
\int_\Omega \big((\mathbf u\cdot\nabla)\mathbf u\big)\cdot\mathbf v
 + \nu\,\nabla\mathbf u:\nabla\mathbf v
 - p\,\nabla\cdot\mathbf v
 - q\,\nabla\cdot\mathbf u \;dx = 0 .
$$

### 3.4 Transient problem

Find $(\mathbf u(t),p(t))\in V_{\mathbf g(t)}\times Q$ with
$\mathbf u(0)=\mathbf 0$ such that for all $(\mathbf v,q)\in V_0\times Q$

$$
\int_\Omega \partial_t\mathbf u\cdot\mathbf v
 + \big((\mathbf u\cdot\nabla)\mathbf u\big)\cdot\mathbf v
 + \nu\,\nabla\mathbf u:\nabla\mathbf v
 - p\,\nabla\cdot\mathbf v
 - q\,\nabla\cdot\mathbf u \;dx = 0 .
$$

With `viscous_form="symmetric"` the viscous term is
$2\nu\,\boldsymbol\varepsilon(\mathbf u):\boldsymbol\varepsilon(\mathbf v)$
and the natural condition becomes $\boldsymbol\sigma\mathbf n=\mathbf 0$.

## 4. Discretisation

### 4.1 Space

- **Mesh** (`geometry.build_mesh`): unstructured triangles from Gmsh. The size
  is $2\pi r/64$ on the obstacle (64 facets) and grows linearly to the far
  size $0.04$ over a distance of $0.1$. A wake box behind the obstacle
  ($x_c-2r \le x \le x_c+1$, $|y-y_c|\le 3r$) caps the size at $0.02$. The
  mesh uses the smaller of the two sizes at each point. `MeshSettings.refinement`
  divides all sizes.
- **Curved geometry:** quadratic (P2) cells, so the obstacle facets are
  curved with midside nodes on the exact circle (`geometry_order=2`).
- **Elements:** Taylor–Hood $P_2/P_1$ (`degree=2`): continuous quadratic
  velocity and continuous linear pressure. The pair is inf–sup stable, so no
  pressure stabilisation is needed.
- **Boundary tags** come from Gmsh physical groups created together with the
  geometry, not from coordinate checks on the mesh.

### 4.2 Steady solver

The discrete version of 3.3 is solved with Newton's method (PETSc SNES,
backtracking line search, exact Jacobian from `ufl.derivative`, MUMPS LU).
Starting from rest, the inflow speed can be increased in
`continuation_steps` stages. If Newton fails, the solve restarts with twice as
many stages, up to `max_attempts`, and then raises `SolverError`.

### 4.3 Time stepping

BDF2 with an extrapolated convecting velocity (semi-implicit), so each step is
a single **linear** solve. Given $\mathbf u^n$, $\mathbf u^{n-1}$, find
$(\mathbf u^{n+1},p^{n+1})$ with $\mathbf u^{n+1}=\mathbf g(t^{n+1})$ on
$\Gamma_\text{in}$ and $\mathbf 0$ on walls and obstacle, such that

$$
\int_\Omega
\frac{a_0\mathbf u^{n+1} + a_1\mathbf u^{n} + a_2\mathbf u^{n-1}}{\Delta t}\cdot\mathbf v
+ \big((\mathbf u^{*}\cdot\nabla)\mathbf u^{n+1}\big)\cdot\mathbf v
+ \nu\,\nabla\mathbf u^{n+1}:\nabla\mathbf v
- p^{n+1}\,\nabla\cdot\mathbf v
- q\,\nabla\cdot\mathbf u^{n+1}\;dx = 0,
\qquad \mathbf u^{*} = e_1\mathbf u^{n} + e_2\mathbf u^{n-1}.
$$

| Step | $(a_0,a_1,a_2)$ | $(e_1,e_2)$ |
|---|---|---|
| first step (BDF1 / backward Euler) | $(1,-1,0)$ | $(1,0)$ |
| later steps (BDF2) | $(\tfrac32,-2,\tfrac12)$ | $(2,-1)$ |

Velocity and pressure are both unknowns at $t^{n+1}$, so stored snapshots and
forces are at a consistent time level. The scheme is second order in time.
The verification runs show that the DFG 2D-3 lift peak needs
$\Delta t \lesssim 0.00125$ to reach the benchmark range (see section 6).

### 4.4 Discrete-to-code map

| Term | Code (`solver.py`) |
|---|---|
| $((\mathbf b\cdot\nabla)\mathbf u)\cdot\mathbf v + \nu\nabla\mathbf u:\nabla\mathbf v - p\nabla\cdot\mathbf v$ (+ time term) | `ChannelFlow._momentum(u, p, v, advecting, time_derivative)` |
| viscous term, gradient or symmetric | `ChannelFlow.viscous_term` |
| steady residual and Newton problem | `ChannelFlow._build_steady`, `solve_steady` |
| BDF bilinear form and right-hand side | `ChannelFlow._build_transient` |
| BDF coefficients $a_i$, $e_i$ (switched after step 1) | `ChannelFlow._bdf`, `step` |
| $\mathbf g(y,t)$ | `parabolic_profile` × time factor, applied by `set_inflow` |

In UFL, `dot(grad(u), b)` is $(\nabla\mathbf u)\mathbf b = (\mathbf b\cdot\nabla)\mathbf u$,
because `grad(u)[i, j]` $=\partial_j u_i$.

## 5. Derived aerodynamic quantities

### 5.1 Force coefficients

Force on the obstacle (per unit depth, kinematic):

$$
\mathbf F = -\int_{\Gamma_\text{obs}} \boldsymbol\sigma(\mathbf u,p)\,\mathbf n\,ds,
\qquad
C_D = \frac{2F_x}{\bar U^2 L_\text{ref}},\quad C_L = \frac{2F_y}{\bar U^2 L_\text{ref}}.
$$

The minus sign is there because $\mathbf n$ points out of the fluid. In 2D-3
$\bar U = 1$ is fixed, although the inflow varies in time.

The solver computes $\mathbf F$ in two ways (`ChannelFlow.forces`):

1. **Surface integral**, split into a pressure part
   $\int_{\Gamma_\text{obs}} p\,\mathbf n\,ds$ and a viscous part
   $-\int_{\Gamma_\text{obs}} 2\nu\,\boldsymbol\varepsilon(\mathbf u)\mathbf n\,ds$.
   Fields `drag_pressure`, `drag_viscous`, `drag`, and likewise for lift.
2. **Volume integral** (Babuška–Miller), the reported total (`drag_volume`,
   `lift_volume`). Take $\boldsymbol\phi_i$ in the discrete velocity space,
   equal to $\mathbf e_i$ at the obstacle nodes and zero at all other boundary
   nodes. Testing the discrete momentum equation with $\boldsymbol\phi_i$
   leaves only the obstacle boundary term, so

   $$
   F_i = -\int_\Omega D_t\mathbf u_h\cdot\boldsymbol\phi_i
     + \big((\mathbf u^{*}\cdot\nabla)\mathbf u_h\big)\cdot\boldsymbol\phi_i
     + \nu\nabla\mathbf u_h:\nabla\boldsymbol\phi_i
     - p_h\nabla\cdot\boldsymbol\phi_i \;dx .
   $$

   Here $D_t$ and $\mathbf u^*$ are exactly the BDF terms of the time step
   just taken. Steady solves use no time term and $\mathbf u^*=\mathbf u_h$.
   This is the discrete reaction force. It converges at the optimal rate,
   whereas the surface integral loses accuracy through the gradient trace.

   The boundary term that remains is $\nu\nabla\mathbf u\,\mathbf n - p\mathbf n$,
   not $\boldsymbol\sigma\mathbf n$. On a no-slip boundary of a
   divergence-free field, $(\nabla\mathbf u)^{\mathsf T}\mathbf n =
   \mathbf n\,\partial_n(\mathbf u\cdot\mathbf n) = \mathbf 0$, so the two
   agree.

The tests require surface and volume drag to agree within 0.5 % for the DFG
circle on a coarse mesh. The per-sample QA of generated data (`qa.py`)
allows 2 %, because at sharp corners the surface integral converges slowly.

### 5.2 Other quantities

| Quantity | Definition | Code |
|---|---|---|
| Pressure difference | $\Delta p = p(x_c-r,y_c) - p(x_c+r,y_c)$ (front minus back stagnation point) | `benchmarks._pressure_difference` |
| Pressure coefficient | $C_p(\theta) = \dfrac{p(\theta)-p_\infty}{\tfrac12\bar U^2}$, $p_\infty = p(0,H/2)$ at the same time, $\theta=0$ at the front stagnation point | `generate_pinn_data.Recorder`, `obstacle_angles` |
| Strouhal number | $St = fD/\bar U$, with $f$ from the upward zero crossings of $C_L-\overline{C_L}$ over the last whole periods | `benchmarks.periodic_statistics` |
| Mass flux | $\int_{\Gamma}\mathbf u\cdot\mathbf n\,ds$ per boundary tag | `ChannelFlow.flux` |
| Vorticity | $\omega = \partial_x u_y - \partial_y u_x$ from the continuous $L^2$ projection of $\nabla\mathbf u$ | `generate_pinn_data.Recorder` |

Point values are taken with `PointEvaluator`. It evaluates the FE function
itself at arbitrary points (not the nearest DOF), and works in parallel: each
point is evaluated by one rank and the result is shared with all ranks.
Points on the exact circle that fall marginally outside the curved mesh are
evaluated in the closest cell.

## 6. Verification

The solver is checked against the DFG benchmarks (`benchmarks.py`). Results
are in [verification/](verification/); `python -m aerodynamics.benchmarks --report`
writes the convergence table
[verification/CONVERGENCE.md](verification/CONVERGENCE.md). The project is
restricted to steady flow, so only 2D-1 is an acceptance criterion. The
production mesh is refinement 1 (`geometry.PRODUCTION_MESH`).

| Case | Setup | Status |
|---|---|---|
| 2D-1 | steady, $\bar U=0.2$, $Re=20$ | **Acceptance criterion.** Passes from refinement 1 ($C_D$ +0.01 %, $C_L$ −0.34 %, $\Delta p$ −0.02 %). At refinement 3: $C_D=5.57953$ (ref. 5.57954), $C_L=0.0106191$ (ref. 0.0106189), $\Delta p=0.117531$ (ref. 0.117520) |
| 2D-2 | periodic shedding, $\bar U=1$, $Re=100$ | Reference only (transient). At refinement 1 and $\Delta t=0.0025$, $C_{L,\max}=0.976$ is below the range $[0.99,1.01]$: the wake mesh is too coarse for shedding |
| 2D-3 | $f(t)=\sin(\pi t/8)$ | Reference only (transient). $C_{D,\max}$ and $\Delta p(8)$ in range. $C_{L,\max}$ converges 0.517 → 0.498 → 0.493 for $\Delta t$ = 0.005 → 0.00125 at refinement 1, against the range $[0.47,0.49]$ |

Unit tests (`python -m pytest aerodynamics/tests`) cover:

- Exact Poiseuille flow, steady and transient.
- Analytic pressure drop.
- Boundary tagging: each boundary facet has exactly one tag, and each tag has
  the right total length.
- Mass conservation to round-off.
- Agreement of surface and volume forces.
- Failure of a non-converged solve raising `SolverError`.
- Point evaluation.
- The `.npz` archive schema.
- Shapes: area, signed distance (against brute force), corners, unions,
  validity rules.
- Shape meshes: full tagging, boundary deviation, no inverted cells
  (including regression shapes in `tests/data/`), unchanged DFG mesh.
- Grid extraction (exact Poiseuille), QA checks, the dataset pipeline
  (manifest, restart, merge) and the grid QoIs against FEM.

## 7. Code structure

```
aerodynamics/
├── shapes.py              obstacle shape families, validity rules, signed distance
├── geometry.py            geometry, mesh (circle or any shape), boundary tags
├── solver.py              Navier–Stokes solver, forces, point evaluation
├── benchmarks.py          DFG 2D-1/2D-2/2D-3 runs and convergence report
├── onset.py               shedding onset (critical Re) from growth rates
├── qa.py                  per-sample quality checks, mesh check on shapes
├── grid.py                network grid, FEM-to-grid extraction
├── dataset.py             dataset generation (init / generate / merge)
├── qoi.py                 drag, lift, C_p, C_f from grid fields
├── generate_pinn_data.py  earlier point-cloud archive per cylinder case
├── tests/                 pytest suite (coarse meshes, ~20 s)
├── verification/          benchmark results (.json, force histories .npz)
├── dev_plan.md            development plan
├── README.md              usage, workstation instructions
├── SCHEMA.md              dataset layout
└── SIMULATION.md          this document
```

### 7.1 Modules

**`shapes.py`**

- `Shape`: closed counter-clockwise polylines with their sharp corners; the
  geometric truth for both the mesh and the signed distance.
- Families `superellipse`, `fourier`, `naca`, `union`; `random_shape` draws
  until `check_shape` (design box, area, minimum feature, gap, curvature,
  self-intersection) passes.
- `signed_distance`: exact distance to the polylines (KD-tree candidates),
  positive in the fluid.

**`geometry.py`**

- `ChannelGeometry`: dimensions and obstacle (frozen dataclass): the circle,
  or `shape`. Setting `obstacle_radius=0` gives an empty channel.
  `reference_length` (0.1) scales $Re$ and the force coefficients.
- `MeshSettings`: mesh sizes and `refinement`, `geometry_order`.
- `build_mesh(geometry, settings, comm)`: Gmsh model, physical groups, size
  fields. Returns `(mesh, cell_tags, facet_tags)`. The mesh is generated on
  rank 0 and distributed.
- `INLET`, `OUTLET`, `WALLS`, `OBSTACLE` (1–4): facet tags.
- `mesh_hash`: identifies the mesh inputs.
- `min_jacobian_determinant`: smallest det J of the curved cells;
  `build_mesh` refuses meshes with inverted cells.

**`solver.py`**

- `ChannelFlow(mesh, facet_tags, geometry, viscosity, reference_speed, degree, viscous_form)`:
  sets up the mixed space $W = V\times Q$, the Dirichlet conditions and the
  forms.
  - `solve_steady(mean_speed)`: Newton with continuation (§4.2).
  - `start_transient()`, then `step(dt, inflow_factor)` repeatedly: BDF2
    (§4.3).
  - `forces()` → `ForceCoefficients` (§5.1); `flux(tag)`.
  - `velocity`, `pressure`: the current fields as separate functions on $V$
    and $Q$.
- `PointEvaluator(mesh, points)`: parallel point evaluation.
- Inflow time factors: `constant_inflow`, `sine_ramp`, `dfg_2d3`.
- `SolverError`: raised on any non-converged solve.

**`benchmarks.py`**

- `run_2d1`, `run_2d2`, `run_2d3`: set up, solve, extract QoIs.
- `REFERENCES`: reference values and acceptance ranges.
- `assess`: pass/fail per QoI.
- `report`: Markdown convergence table.

**`onset.py`**

- `run(Re, ...)`: steady solve, small cross-flow perturbation, time
  marching with constant inflow; returns the lift history.
- `envelope_peaks`, `fit_growth`: growth rate $\sigma$ and frequency of the
  lift deviation, $|C_L - C_{L,\text{steady}}| \propto e^{\sigma t}$, from
  the envelope peaks in the linear regime (after $5\,D/U$, amplitude between
  $10^{-8}$ and $0.02$).
- `critical_reynolds`: $Re_c$ by linear interpolation of $\sigma(Re)$
  between the two runs that bracket $\sigma = 0$ (a Hopf bifurcation), with a
  quadratic fit through neighbouring runs as a cross-check.
- `report`: re-fits the stored histories in memory (`--refit` also rewrites
  the run files), tabulates $\sigma$ and $St$ per refinement, time step and
  perturbation amplitude, and extrapolates $Re_c$ to $\Delta t\to0$.
  Result: $Re_c \approx 49.0$ for a second-order time error (49.3 for first
  order; the order is not verified). Relative to $\Delta t\to0$, the time step
  $0.05\,D/U$ lowers $Re_c$ by about 0.7; the mesh changes it by less than 0.1.

**`qa.py`, `grid.py`, `dataset.py`, `qoi.py`**

- `qa.check_solution`: surface vs volume forces and mass balance against
  thresholds; `python -m aerodynamics.qa` checks the production mesh on
  shapes.
- `grid.Grid`, `obstacle_distance`, `extract_fields`: the node-centred
  network grid, the signed distance on it, and the FEM fields at its nodes
  ($u/U$, $p/U^2$; zero inside the obstacle).
- `dataset`: `init` (settings and manifest), `generate` (one case per MPI
  rank, restartable), `merge` (`.npy` shards); layout in SCHEMA.md.
- `qoi.control_volume_forces`, `qoi.surface_quantities`: drag and lift from a
  control-volume momentum balance, $C_p$ and $C_f$ along the contour, all
  from grid fields; `python -m aerodynamics.qoi` validates them against FEM.

**`generate_pinn_data.py`**

- `solve_case`: mesh, solve, sample, write the archive.
- `choose_mode`: steady or transient from $Re$ and `--critical-re`.
- `Recorder`: snapshots of the fields at the field points, boundary samples,
  surface pressure and reference pressure.
- `boundary_samples`: points on the exact geometry, with normals and labels.
- `SCHEMA`: the archive layout.

### 7.2 Call sequence

```
build_mesh ──► ChannelFlow ──┬─► solve_steady ─────────────┬─► forces / PointEvaluator
                             │                             │
                             └─► start_transient           │
                                   └─► step × N ───────────┘   (every step)

benchmarks.run_*     : the sequence above + QoI extraction + assess → JSON
generate_pinn_data   : the sequence above + Recorder snapshots     → .npz (rank 0)
dataset.generate     : shape → build_mesh (COMM_SELF) → solve_steady → check_solution
                       → extract_fields → cases/<id>.npz, one case per MPI rank
```

### 7.3 Parallel runs

Every module works under `mpirun -n <ranks>`:

- The mesh is distributed over the ranks.
- Assembled scalars (forces, fluxes) are summed over ranks.
- `PointEvaluator` returns global arrays on every rank.
- Only rank 0 writes files.

Serial and parallel archives agree to round-off.
