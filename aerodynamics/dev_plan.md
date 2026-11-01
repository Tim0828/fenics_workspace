## Development plan

### 0. Scope, conventions, and current state

#### Goal

Train a conditional PINN for 2-D incompressible flow past an obstacle in a
channel. It predicts **fields** \((u_x,u_y,p)\). Aerodynamic QoIs (\(C_D\),
\(C_L\), \(C_p\), wall shear, Strouhal number) are derived from those fields
and are used to evaluate the model.

The default geometry and parameters in `generate_pinn_data.py` (channel
\(2.2\times0.41\), cylinder at \((0.2,0.2)\), \(r=0.05\), parabolic inflow
with mean speed \(\bar U\), \(\nu=10^{-3}\)) match the **DFG / Schäfer–Turek
(1996) benchmark**. We use it as the verification anchor for the whole
project:

| Case | \(\bar U\) | Re | Regime | Reference values |
|---|---|---|---|---|
| 2D-1 | 0.2 | 20 | steady | \(C_D=5.5795\), \(C_L=0.010619\), \(\Delta p=0.11752\) |
| 2D-2 | 1.0 | 100 | periodic shedding | \(C_{D,\max}\in[3.22,3.24]\), \(C_{L,\max}\in[0.99,1.01]\), \(St\in[0.295,0.305]\) |
| 2D-3 | \(1.5\sin(\pi t/8)\) peak | 0–100 | transient, \(t\in[0,8]\) | \(C_{D,\max}=2.9509\), \(C_{L,\max}=0.4780\), \(\Delta p(8)=-0.1116\) |

\(Re=\bar U D/\nu\), \(D=2r\), and \(C=2F/(\rho\bar U^2 D)\). The code
already normalises this way.

#### Conventions (fix these before writing any more code)

- **Pressure is kinematic** (\(p/\rho\)), because the weak form has no
  \(\rho\). *Done:* `--density` has been removed.
- **Outlet condition.** *Decided:* the weak form uses the gradient (Laplace)
  viscous term \(\nu\nabla u:\nabla v\), so its natural boundary condition
  is the do-nothing condition \((-pI+\nu\nabla u)n=0\). This is the
  condition of the DFG benchmark, and Poiseuille flow satisfies it exactly
  (the traction-free condition \((-pI+2\nu\,\varepsilon(u))n=0\) of the
  symmetric form does not, because of the shear term). The symmetric form
  remains available as `viscous_form="symmetric"`. The PINN outlet loss must
  enforce the do-nothing condition.
- **Pressure gauge.** The outlet condition fixes the pressure level. \(C_p\)
  needs an explicit reference pressure \(p_\infty\) (for example the mean
  inlet-centreline pressure, or the outlet value). Record which one is used.
- **Nondimensionalise.** Lengths are scaled by \(D\), velocity by \(\bar U\),
  time by \(D/\bar U\) and pressure by \(\bar U^2\). The PINN is conditioned
  on \(Re\) (plus geometry ratios) instead of raw \(\nu\) and \(U\). This
  removes a redundant input direction and keeps inputs and outputs at
  \(\mathcal O(1)\).

#### Defects confirmed in the current generator

These were verified by running a coarse steady 2D-1 case and a short
transient case.

| # | Defect | Effect |
|---|---|---|
| D1 | `boundary_pressure` is 0 at **every** boundary sample | Wrong labels: the inlet pressure is about 0.13, not 0 |
| D2 | `boundary_velocity` is 0 on the **outlet** | Imposes a no-slip label where there is no Dirichlet condition |
| D3 | Obstacle samples are facet midpoints (chord midpoints) | At `mesh_size=0.04` they lie at \(r=0.0462\) instead of 0.05, i.e. inside the solid |
| D4 | Uniform mesh with no refinement at the obstacle | Only 8–12 facets on the cylinder. \(C_D=5.08\) against 5.58 (−9 %) |
| D5 | Impulsive start: \(u_0=0\) but the full inlet profile is imposed at \(t=0^+\) | Initial and boundary conditions are incompatible. Spike of \(C_D\approx33\) at the first step. Unusable as a PINN initial-condition loss |
| D6 | Crank–Nicolson velocity with implicit pressure | The stored pressure lives at \(t_{n+1/2}\) but is labelled \(t_{n+1}\). The drag form mixes the two time levels |
| D7 | Snapshot times are offset (`0.01, 0.04, …`) and the final step may be skipped. No time array for the force history | Data cannot be aligned in time |
| D8 | Surface pressure is the nearest pressure DOF, not an evaluation of the FE function | Low accuracy, and it degrades with \(p\)-refinement |
| D9 | Defaults are `--final-time 0.5` and steady mode at Re=100 | No developed shedding. A steady solution at Re=100 is physically unstable and meaningless |
| D10 | No SNES convergence check | Diverged solves are written silently |
| D11 | `--mesh` combined with several radii reuses one mesh while the obstacle marker uses each radius | Facets are mis-tagged without any error |
| D12 | Under MPI, every rank writes rank-local arrays to the same file | Corrupt or partial data |
| D13 | `dolfinx.fem.petsc` is never imported explicitly. It works only because `scifem` imports it | Fragile |
| D14 | Interior collocation is uniform rejection sampling with no time coordinate | Undersamples the near-wake, and there are no space-time points |

---

### 1. Define the PINN problem

The PINN predicts fields:

\[
(\hat x,\hat y,\hat t;\ Re,\ r/H,\ x_c/L,\ y_c/H) \rightarrow
(\hat u_x,\hat u_y,\hat p)
\]

Hatted quantities are nondimensional (see §0).

Design decisions to make and record:

- **Primitive variables or stream function.** Predicting \((\psi,p)\) with
  \(u=(\partial_y\psi,-\partial_x\psi)\) satisfies continuity exactly, at the
  cost of one extra derivative order. Start with primitive variables and keep
  the stream-function variant as an ablation.
- **Hard or soft boundary conditions.** Prefer imposing Dirichlet conditions
  exactly, e.g. \(u=g(x)+\phi(x)\,N(x)\), where \(\phi\) is an approximate
  distance function to the inlet, the walls and the obstacle. This removes
  \(\lambda_b\) tuning for those boundaries. The outlet traction condition
  stays a soft loss.
- **Optional auxiliary outputs** (such as vorticity) only if they are used in
  a loss.

Drag, lift, surface pressure and wall shear are **derived quantities**,
computed from the predicted fields and their autodiff gradients by boundary
quadrature on the *exact* obstacle geometry.

---

### 2. Make the FEM reference correct and verified (gate for everything below)

Fix D1–D13, then verify before generating any dataset.

1. **Mesh.** Use Gmsh size fields: a fine size on the obstacle, a graded size
   in the wake, a coarser size far away, and optionally a boundary-layer
   field. Use second-order (curved) geometry, or at least
   \(\ge 64\)–\(128\) facets on the cylinder.
2. **Startup.** Ramp the inflow smoothly (2D-3-style
   \(\sin(\pi t/2T_r)\) ramp) so that \(u_0=0\) is compatible with the
   boundary data. Alternatively, start from a steady solution plus a small
   perturbation.
3. **Time integration.** Store \(u\) and \(p\) on consistent time levels.
   Either use a scheme with pressure at \(t_{n+1}\) (BDF2, or backward Euler
   for the first step), or interpolate or extrapolate the pressure. Compute
   forces at the matching level.
4. **Forces.** Besides the surface integral, implement the volume-integral
   (Babuška–Miller) drag and lift, using a test function equal to \(e_x\) or
   \(e_y\) on the obstacle. It converges at the optimal rate.
5. **Robustness.** Check `snes.getConvergedReason()`. Ramp \(Re\) or the
   inflow speed for steady solves. Fail loudly.
6. **Tests** (pytest, small meshes):
   - Channel without obstacle: the Poiseuille solution is reproduced to
     round-off with P2/P1, and the pressure drop matches the analytic value.
   - Boundary tagging: tag counts are nonzero, no facet carries two tags, and
     each tag's facets have the expected total length.
   - Mass conservation: inlet flux equals outlet flux.
   - The `.npz` schema matches its spec (keys, shapes, dtypes, units).
7. **Verification** against the DFG benchmarks:
   - 2D-1: show mesh convergence of \(C_D\) and \(C_L\). Target
     \(<0.5\,\%\) error on \(C_D\).
   - 2D-2: \(C_{D,\max}\), \(C_{L,\max}\) and \(St\) inside the benchmark
     ranges, with time-step convergence.
   - 2D-3: \(C_{D,\max}\), \(C_{L,\max}\) and \(\Delta p(8)\).

   Keep the results as a convergence table in the repository.

**Exit criterion:** all three benchmarks pass on the production mesh and time
step. Record that mesh and time step as the default settings.

---

### 3. Establish reference FEM data and schema

Split the work into two stages (this was previously step 9):

1. **Reference solve.** Writes the full FE solution, with checkpoints in
   `adios4dolfinx` or VTX format, plus the force history and metadata.
2. **Sample extraction.** Reads the checkpoint and evaluates the FE functions
   *exactly* at any requested points with `dolfinx.geometry` point
   evaluation. Resampling then never needs a re-solve.

Arrays to extract per case (all in nondimensional units, with the units
stored in metadata):

- **Interior field samples.** Space-time points \((x,y,t)\) with
  \(u_x,u_y,p\).
- **Boundary samples by type.** Inlet, outlet, walls and obstacle. Points lie
  on the **exact** geometry (analytic circle) and carry outward normals. Each
  type has its own target:
  - Inlet: velocity profile.
  - Walls and obstacle: \(u=0\).
  - Outlet: the traction vector (zero), not a velocity or pressure label.
- **Initial-condition samples** at \(t=0\), consistent with the ramped
  inflow.
- **Collocation points** in space-time (see §6).
- **Force history** with its own time array: \(C_D(t)\), \(C_L(t)\), split
  into pressure and viscous parts.
- **Validation-only data.** FEM velocity gradients, and the vorticity field.
- **Metadata.** Schema version, a parameter dict (raw and nondimensional), the
  mesh hash, solver settings, convergence history, the git commit, and the
  software versions.

Write a short `SCHEMA.md` and replace `mesh_cells` (a flat VTK array) with a
proper `(n_cells, nodes_per_cell)` connectivity array, or drop it if the
checkpoint is the source of truth.

---

### 4. Derived aerodynamic QoIs (one shared module for FEM and PINN)

Implement the derived quantities once, in `qoi.py`, against a small
interface: "give me \(u\), \(p\), \(\nabla u\) at points". The same code then
evaluates both FEM and PINN fields.

- \(C_D(t)\) and \(C_L(t)\): total, pressure part and viscous part.
- \(C_p(\theta,t)=(p-p_\infty)/(\tfrac12\bar U^2)\) on the obstacle,
  parameterised by angle \(\theta\).
- Wall shear stress \(\tau_w(\theta,t)\) and the separation angle (where
  \(\tau_w=0\)).
- Strouhal number from the \(C_L(t)\) spectrum, with mean, amplitude and RMS
  of \(C_D\) and \(C_L\) over whole periods only.
- Pressure difference \(\Delta p\) between the front and back stagnation
  points (DFG QoI).

Use Gauss quadrature on the exact circle. For FEM, also report the
volume-integral forces from §2 as the reference. The two FEM values must
agree, which is a cheap consistency check.

---

### 5. Steady and transient regimes

Pick the mode from \(Re\) and do not leave it as a free user choice:

- **Steady mode** is used only below the shedding onset. For a free cylinder
  the onset is \(Re\approx47\); in this confined channel it is shifted, so
  determine it empirically with a transient run. Outputs:
  - One converged field.
  - Boundary samples.
  - \(C_D\), \(C_L\), \(C_p\) and \(\tau_w\).

  Solve with Newton, using continuation in \(Re\) across the sweep.
- **Transient mode** is used at or above the onset, or for startup studies.
  It runs in three stages:
  1. Ramp the inflow.
  2. Discard the transient until the \(C_L\) amplitude is stationary (for
     2D-2, roughly \(t\gtrsim 5\)–\(10\)).
  3. Record at least 5–10 shedding periods with at least 20–40 snapshots
     per period for validation.

  The training set can be subsampled from this record.

Recommended order for PINN work:

1. Steady, Re = 20.
2. Steady, sweep over Re.
3. Transient 2D-3 (smooth, single event).
4. Periodic 2D-2.

PINNs are known to struggle to develop shedding purely from physics losses.
For the periodic regime, expect to need sparse field data or time-marching.

---

### 6. Physics losses

In nondimensional form:

\[
R_m = \partial_t u + (u\cdot\nabla)u + \nabla p - \frac{1}{Re}\nabla^2 u,
\qquad R_c = \nabla\cdot u
\]

Losses:

- **Interior:** \(\mathcal L_m\) and \(\mathcal L_c\) on the collocation
  points.
- **Boundary:**
  - Inlet velocity, and no-slip on the walls and the obstacle. These are
    preferably hard constraints (§1); if soft, use separate terms per
    boundary type.
  - Outlet: \(\big\|(-pI + \tfrac{1}{Re}\nabla u)\,n\big\|^2\), which
    matches the FEM natural boundary condition.
- **Initial condition:** \(\mathcal L_i\), for transient runs only. It must
  be consistent with the ramped inflow.
- **Data:** \(\mathcal L_\mathrm{data}\), optional sparse FEM field
  supervision.
- **Optional later:** a force-consistency penalty that compares PINN
  \(C_D\) and \(C_L\) with FEM values.

\[
\mathcal L =
\lambda_m\mathcal L_m+
\lambda_c\mathcal L_c+
\lambda_b\mathcal L_b+
\lambda_i\mathcal L_i+
\lambda_d\mathcal L_\mathrm{data}
\]

**Loss balancing** is critical. Do not hand-tune the weights. Use an adaptive
scheme (gradient-norm balancing, or NTK-based or learning-rate-annealing
weights) and log the per-term losses and weights.

**Causality** in transient training: use causal weighting, or sequential
time windows, so that the network does not fit late times before early ones.

---

### 7. PINN implementation and training (new)

- **Framework.** Choose PyTorch or JAX. JAX is attractive for cheap
  higher-order derivatives (`jax.jacfwd` over `jax.grad`). Keep the network
  code independent of DOLFINx.
- **Architecture.** Baseline: an MLP with tanh or SiLU activations, 4–8
  layers of width 128–256, Fourier-feature or random-weight-factorised input
  embedding for the wake scales, and the parameter inputs concatenated. Add a
  modified-MLP or gated variant as the second candidate.
- **Optimiser.** Adam with a decaying learning rate, followed by an L-BFGS
  refinement phase.
- **Training curriculum.**
  1. Steady case at Re = 20 without data.
  2. Add the Re sweep.
  3. Transient 2D-3.
  4. 2D-2, with sparse data supervision.
- **Experiment tracking.** Use config files (Hydra, or plain YAML with
  seeds), log every loss term and QoI error per evaluation step, and store
  checkpoints.
- **Ablations.** Compare hard and soft boundary conditions, primitive
  variables and the stream function, and runs with and without data, and
  vary the number of collocation points.

---

### 8. Sampling

Replace bounding-box rejection sampling with geometry-aware space-time
sampling:

- Interior fluid points, drawn from the exact implicit geometry (the analytic
  signed distance to the cylinder), not from mesh-cell membership.
- Boundary points per type, on the exact geometry, with normals.
- Denser sampling near the obstacle and in the near-wake. Use a density
  proportional to \(1/(d+\epsilon)\) in the distance \(d\) to the cylinder,
  plus a wake box.
- Temporal sampling biased toward the startup ramp. In periodic flow, sample
  uniformly over whole periods.
- Adaptive resampling based on the residual magnitude (RAR or RAD), applied
  every \(N\) iterations.
- Low-discrepancy sequences (Sobol) instead of uniform random draws.

Sampling for PINN training lives in the training code (§7) and is
regenerated each epoch. The generator only provides FEM-evaluated
validation and data points.

---

### 9. Parameterised datasets

Sweep over:

- \(Re\), which is the primary parameter. Vary either \(\nu\) or \(\bar U\),
  not both independently.
- Obstacle radius, as the blockage ratio \(D/H\).
- Obstacle position \((x_c, y_c)\). An off-centre \(y_c\) breaks symmetry and
  produces nonzero mean lift.
- Channel dimensions.
- Time interval: this is a property of the regime, not a sweep parameter.

Requirements:

- Use space-filling designs (Latin hypercube or Sobol) over the parameter
  box, instead of full factorial grids.
- Hold out test sets for **interpolation** (interior parameter points) and
  for **extrapolation** (outside the box, e.g. higher Re). Report both
  separately.
- Every case stores its parameters as PINN inputs, so that one conditional
  PINN covers the whole sweep.
- Generate geometry for each case, and derive boundary markers from the Gmsh
  physical groups created together with the geometry, not from tolerance
  checks on coordinates. This fixes D11 and also covers imported meshes.

---

### 10. Validate independently

Use the FEM solutions as reference data and evaluate the PINN on held-out
cases and times. Report:

- Momentum and continuity residual norms, on fresh points that were not used
  in training.
- Boundary-condition errors per boundary type.
- Relative \(L^2\) errors of velocity, pressure and vorticity, overall and in
  a near-wake region.
- Errors in \(C_D\) and \(C_L\): the mean, the amplitude and \(St\).
- \(C_p(\theta)\) and \(\tau_w(\theta)\) errors, and the separation angle.
- Mesh and time-step convergence of the FEM reference, inherited from §2.
  FEM error must be well below the PINN error being reported.

A model is not accepted on drag accuracy alone. It must have accurate fields
and low physics residuals. Produce one standard validation report (plots and
a table) for each trained model.

---

### 11. Data-generation performance

Do this after correctness (§2) is established:

- Use steady solves for cases below the shedding onset.
- Store sparse snapshots for training and checkpoints for re-extraction
  (§3).
- Use iterative solvers for large meshes, e.g. GMRES with a fieldsplit or
  Schur-complement preconditioner. Keep MUMPS LU as the default for 2-D.
- Run independent cases in parallel with `MPI.COMM_SELF`, one case per rank.
  Domain-decomposed runs are allowed only once output gathering is in place
  (D12).
- Reuse meshes and initial guesses, and use continuation in Re or inflow
  speed.
- Make the pipeline restartable: skip cases whose output already exists with
  a matching parameter hash.

---

### 12. Defer IGA evaluation

Evaluate IGA only after the DOLFINx baseline passes §2. Note that
second-order (curved) FEM geometry already removes most of the
geometric-approximation error that IGA would address. Benchmark that first.

Compare FEM (straight-sided and curved) and IGA on:

- Accuracy of the obstacle-boundary geometry.
- Mesh and DOF convergence of \(C_D\) and \(C_L\).
- Surface-pressure and wall-shear accuracy.
- Solver cost.
- How easy it is to generate parameterised geometry.

IGA is justified only if, even with curved FEM, the force and surface-pressure
errors are still dominated by geometric approximation.

---

### Milestones

| Milestone | Content | Exit criterion |
|---|---|---|
| M1 | Fix D1–D13, add tests, reach the DFG benchmarks | 2D-1, 2D-2 and 2D-3 inside their reference ranges. CI tests are green |
| M2 | Two-stage pipeline, schema, QoI module | Schema documented. FEM surface and volume forces agree to within 0.5 % |
| M3 | Single-case PINN, steady Re = 20 | Relative \(L^2\) error below 5 % on \(u\). \(C_D\) error below 2 % |
| M4 | Conditional PINN over a steady Re and geometry sweep | Interpolation and extrapolation errors reported |
| M5 | Transient PINNs (2D-3, then 2D-2) | Correct \(St\), \(C_L\) amplitude within 10 % |
| M6 | IGA comparison | Go/no-go decision documented |
