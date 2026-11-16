## Development plan

### 0. Goal, scope and current state

#### Goal

Train a physics-informed neural network that predicts **steady**,
incompressible 2-D channel flow \((u_x, u_y, p)\) around an **arbitrary
obstacle shape**. It must be accurate enough, in both its fields and its
gradients with respect to the shape, to drive aerodynamic shape and topology
optimization. Aerodynamic quantities (\(C_D\), \(C_L\), \(C_p\), wall shear)
are derived from the predicted fields.

The network is a **U-Net**, optionally with Fourier Neural Operator (FNO)
layers. It maps images on a regular grid (shape, Reynolds number) to images
(flow fields). Strictly speaking this is a physics-informed neural operator,
not a coordinate-based PINN. Two things follow from that choice:

- The shape enters as an image (a signed distance field). Topology changes
  (several bodies, gaps) need no special treatment, and the network is
  differentiable with respect to the shape, which is what optimization needs.
- Physics losses are evaluated with finite differences on the grid, not with
  automatic differentiation. FEM data is resampled onto the same grid.

The project is driven by personal interest and study. A PINN-based optimizer
does not have to beat FEM-based shape optimization in cost.

#### Scope decisions

| In scope | Out of scope (dropped or deferred) |
|---|---|
| Steady flow, \(Re\) below the shedding onset | Transient and periodic flow (2D-2, 2D-3) |
| Arbitrary shapes inside a fixed design box | Changes to channel dimensions |
| Body-fitted FEM on curved P2 meshes as ground truth | IGA (dropped) |
| U-Net / FNO surrogate with weighted Charbonnier loss | Coordinate-MLP PINN, causal training, time sampling |
| Surrogate-based shape/topology optimization with FEM checks | Unsteady objectives |

Restricting the scope to steady flow means shapes that would shed vortices at
the chosen \(Re\) are still solved as steady flow. That steady solution exists
but is physically unstable, so it is less accurate for bluff shapes. This is
accepted; §6 limits the \(Re\) range to keep the effect small.

#### Conventions

- **Pressure is kinematic** (\(p/\rho\)); there is no density parameter.
- **Outlet condition: do-nothing**, \((-pI+\nu\nabla u)\,n=0\). The FEM weak
  form uses the gradient (Laplace) viscous term, which makes this the natural
  condition, as in the DFG benchmark. The network's outlet loss must use the
  same condition.
- **Pressure gauge.** The outlet condition fixes the pressure level
  (\(p\approx0\) at the outlet). \(C_p\) uses
  \(p_\infty = p(0, H/2)\), the inlet-centreline pressure.
- **Fixed reference length.** The obstacle changes during optimization, so
  \(Re\) and the force coefficients use a fixed length \(L_\text{ref}\), not
  the obstacle diameter. \(L_\text{ref}=0.1\), the DFG cylinder diameter, so
  the DFG values stay directly comparable.
  \(Re = \bar U L_\text{ref}/\nu\) and \(C = 2F/(\bar U^2 L_\text{ref})\).
- **Nondimensional network inputs and outputs.** Lengths are scaled by
  \(L_\text{ref}\), velocity by \(\bar U\) and pressure by \(\bar U^2\), so
  all quantities are \(\mathcal O(1)\). The network is conditioned on \(Re\),
  not on \(\nu\) and \(\bar U\) separately.

#### Current state (FEM reference, milestone M1)

The FEM solver, data generator, unit tests and DFG verification are in place.
See [SIMULATION.md](SIMULATION.md) for the equations and the code structure.

- The original generator defects D1–D13 are fixed. D14 (collocation
  sampling) is no longer relevant, because the network works on a grid.
- DFG 2D-1 (steady, \(Re=20\)) passes from refinement 1. At refinement 1:
  \(C_D\) +0.01 %, \(C_L\) −0.34 %, \(\Delta p\) −0.02 %. At refinement 3 all
  three are within 0.01 %.
- The transient solver and the 2D-2 / 2D-3 runs remain in the code but are
  out of scope. Their refinement-1 results are in `verification/` for
  reference.

---

### 1. Close the FEM reference (M1)

What is left now that the scope is steady flow:

1. **Production mesh setting.** *Done:* refinement 1 meets the 2D-1 targets
   and is recorded as `geometry.PRODUCTION_MESH`, the default of all
   scripts. Confirming it on non-circular shapes (C_D change < 0.5 % from
   refinement 1 to 2) moves to §2, where those shapes are introduced.
2. **Shedding onset.** Determine the \(Re\) at which shedding starts for the
   DFG cylinder in this channel, using a few transient runs at
   \(Re = 40\)–\(90\). This sets the upper end of the \(Re\) range in §6.
   *Done* (`onset.py`): the growth rate of a small perturbation of the steady
   flow changes sign at \(Re_c = 48.32\) (refinement 1) and 48.36
   (refinement 2) for \(\Delta t = 0.05\,D/U\), and at 48.83 for
   \(\Delta t = 0.025\,D/U\). The time step matters more than the mesh;
   extrapolated to \(\Delta t\to0\), \(Re_c \approx 49.0\) for a
   second-order time error (BDF2; the order is not verified) or 49.3 for a
   first-order one.
   The training range therefore ends at about \(Re = 39\). See
   `verification/onset/ONSET.md`.
3. **Regenerate** `verification/CONVERGENCE.md` and drop the 2D-2 / 2D-3 pass
   criteria from the milestone. *Done:* the report marks 2D-1 as the
   acceptance criterion and the transient cases as reference only.

**Exit criterion:** 2D-1 passes on the production setting, the onset \(Re\)
is recorded, and the test suite is green.

---

### 2. Arbitrary shapes in the FEM pipeline (M2)

*Done* (`shapes.py`, `geometry.py`, `qa.py`): four shape families with
validity rules, meshing of any shape (splines split at corners, straight end
segments at corners, curvature-based sizing, inverted-cell guard), the fixed
reference length, per-sample QA and the production-mesh check on shapes
(`verification/shapes/`). Deviation: the surface/volume force agreement
threshold is 2 %, not 1 %, see below.

**Shape representation.**

- A **design box** inside the channel, for example
  \([0.1, 0.6]\times[0.06, 0.35]\), keeps bodies away from the inlet and
  walls. All shapes lie inside it.
- A shape is one or more closed curves. The canonical form is a **level-set
  / signed distance field (SDF)** on the network grid. The FEM mesh needs
  boundary curves, so: SDF → zero contour (marching squares) → smoothed
  closed spline curves → Gmsh OCC (`addBSpline`, `addCurveLoop`, boolean cut
  from the channel).
- Curves that are not on the channel boundary are tagged as `OBSTACLE`. The
  current classification already does this.

**Shape generators for training data** (mix the families; record the family
of each sample):

1. Ellipses and superellipses with random size, aspect ratio and rotation.
2. Random star-shaped bodies: radius as a truncated Fourier series in angle.
3. Airfoil-like shapes (NACA 4-digit) at angles of attack.
4. Unions of 2–3 of the above, giving several bodies or merged bodies
   (topology variation).
5. Later: shapes taken from optimization runs (§9), to cover the region the
   optimizer actually visits.

**Geometric validity checks** (reject the shape if any fails): inside the
design box, minimum feature size, minimum gap between bodies, no
self-intersections, and area within a set range.

**Production mesh on new shapes.** For a few shapes of every family, check
that \(C_D\) changes by less than 0.5 % from refinement 1 to 2 (moved here
from §1.1).

**Per-sample quality checks** (computed cheaply for every case, stored, and
used to reject bad samples):

- Newton converged (`SolverError` otherwise).
- Surface and volume (reaction) drag agree to within 2 % (1 % rejected good
  NACA cases at low Re: the surface integral converges slowly at a sharp
  trailing edge, while the volume drag is converged to 0.02 %).
- Inlet flux equals outlet flux.

**Normalisation.** Change \(Re\) and the force coefficients in the code from
the obstacle diameter to the fixed \(L_\text{ref}\) (§0). For the DFG
cylinder both are 0.1, so the verification results do not change. *Done:*
`ChannelGeometry.reference_length`.

**Tests:** round trip SDF → mesh → tags for each shape family; total
obstacle length close to the contour length; several-body shapes get all
their curves tagged.

---

### 3. Grid representation and data extraction (M2)

*Done* (`grid.py`, `dataset.py`, `SCHEMA.md`). Deviations: storage as
memory-mappable `.npy` shards with a JSON sidecar instead of HDF5/zarr (no new
dependency; see SCHEMA.md), fields in float32 instead of float16; the FE checkpoint for re-extraction is not kept
yet; the mask, coordinate and Re channels are derived by the loader instead of
stored.

The network works on a regular Cartesian grid covering the full channel
(the outlet condition and the wake both matter).

- **Resolution.** Start at \(1024\times192\) (\(\Delta x\approx 2.1\times
  10^{-3}\), about 46 cells per \(L_\text{ref}\)). Do a resolution study
  against \(512\times96\). Boundary layers at \(Re\le 40\) are about
  \(L_\text{ref}/\sqrt{Re}\approx 0.016\) thick, i.e. 7–8 cells.
- **Input channels per sample:**
  1. Signed distance to the obstacle (positive in the fluid).
  2. Fluid mask (smoothed indicator derived from the SDF).
  3. \(x\) and \(y\) coordinates (the flow is not translation invariant:
     inlet profile, walls).
  4. \(Re\), as a constant channel or through FiLM conditioning in the
     bottleneck.
- **Output channels:** \(\hat u_x, \hat u_y, \hat p\).
- **Extraction.** Evaluate the FE solution at the grid nodes with
  `PointEvaluator` (exact point evaluation, MPI-safe). Solid nodes get value
  0 and mask 0.
- **Storage.** One file per case during generation, merged into
  memory-mappable `.npy` shards with a JSON sidecar (originally planned:
  HDF5 or zarr). The SDF is stored in float16, the fields in float32
  (float16 is too coarse for \(p/U^2\) at low \(Re\)): about 2.4 MB per
  labelled and 0.4 MB per unlabelled sample at \(1024\times192\).
- **Metadata per case:** shape family and parameters, the SDF, \(Re\), mesh
  hash, FEM QoIs (\(C_D\), \(C_L\), surface and volume forces, \(\Delta p\)),
  QA results, git commit and software versions.
- **Keep the FE checkpoint** (adios4dolfinx) for a subset, so that the grid
  can be re-extracted at another resolution without solving again.

Write a short `SCHEMA.md` for the merged dataset.

---

### 4. Aerodynamic quantities from grid fields (`qoi.py`)

*Done* (`qoi.py`, `verification/qoi/QOI_CHECK.md`): control-volume drag
within 0.39 % of the FEM drag for 2 shapes per family at Re = 1 and 39 (also
from float16). \(C_p\) and \(C_f\) along the contour have 0.4–6 % RMS
error on the 2 mm grid, more at sharp corners and leading edges, so network
output is to be compared with FEM fields evaluated through the same
functions. Not yet implemented: the pressure / viscous split, separation
points and \(\Delta p\).

Implement the derived quantities once, for grid fields, and use the same code
for FEM-on-grid and network output. Validate it on FEM-on-grid against the
FEM values.

- **Drag and lift by a control-volume integral.** Integrate the momentum flux
  and the stress over a rectangle around the design box:
  \(F = -\oint (u\,(u\cdot n) + p\,n - \nu\nabla u\,n)\,ds\). This avoids
  integrating along a staircase boundary and suits grid data. Pressure and
  viscous parts are reported separately.
- **Surface quantities.** \(C_p\) and wall shear \(\tau_w\) along the SDF
  zero contour, by interpolating from the grid; separation points where
  \(\tau_w = 0\).
- \(\Delta p\) between the front and rear of the body (for the DFG cylinder
  case).

**Exit criterion for §3–§4:** for FEM-on-grid data, the control-volume
\(C_D\) agrees with the FEM volume-integral \(C_D\) to within 1 % at the
chosen resolution.

---

### 5. Network and loss (M4, M5)

**Architecture.**

- Baseline: a U-Net with 4–5 resolution levels, residual blocks and GELU
  activations. Coordinate channels at the input; \(Re\) through FiLM.
- Variant: FNO layers in the bottleneck (a U-NO hybrid) for global
  interactions such as the pressure field and the upstream influence of the
  body. The channel is not periodic, so FNO layers need padding (for example
  mirror or zero padding of about 10 % per side) to avoid wrap-around.
- **Hard no-slip inside the body:** multiply the predicted velocity by the
  smooth fluid mask, so that \(u = 0\) in the solid exactly. Pressure is not
  masked, and is left unsupervised inside the solid.

**Loss.** Weighted Charbonnier, \(\rho_\varepsilon(r)=\sqrt{r^2+\varepsilon^2}-\varepsilon\),
applied to nondimensional residuals and averaged over the relevant cells:

\[
\mathcal L = w_d\mathcal L_\text{data} + w_b\mathcal L_\text{BC}
+ w_m\mathcal L_\text{mass} + w_i\mathcal L_\text{div}
\;(+\,w_r\mathcal L_\text{mom}).
\]

| Term | Residual | Cells |
|---|---|---|
| Data | \(\hat u-\hat u_\text{FEM}\), \(\hat p-\hat p_\text{FEM}\), per field | fluid cells; extra weight within a few cells of the body and in the near wake |
| Boundary conditions | inlet: \(u - g\); walls: \(u=0\); body: \(u=0\) on the cells next to the zero contour; outlet: \((-pI+\tfrac1{Re}\nabla u)\,n\) | the respective boundary cells |
| Mass conservation (global) | volume flux through each vertical section \(x=\text{const}\) minus the inlet flux | every grid column |
| Incompressibility (local) | \(\nabla\cdot u\) by central differences | fluid cells whose stencil lies fully in the fluid |
| Momentum (optional) | \((u\cdot\nabla)u+\nabla p-\tfrac1{Re}\Delta u\) | as for incompressibility |

Notes:

- **Mass conservation and incompressibility** express the same physics. The
  global flux balance per column and the local divergence are separate
  terms because they catch different errors: a uniform flow deficit versus
  local sources and sinks.
- **Finite differences near the body are inaccurate**, because the
  boundary is staircased. Apply the derivative-based terms only where the
  whole stencil lies in the fluid (an eroded mask), or use SDF-aware one-sided
  stencils.
- **\(\varepsilon\)** should be small compared with the target error in
  nondimensional units, e.g. \(\varepsilon = 10^{-3}\).
- **Weights.** Start with fixed weights normalised so that every term starts
  at a similar magnitude. Then compare with an adaptive scheme
  (gradient-norm balancing or learning-rate annealing). Log every term and
  weight.
- **Physics terms without data.** The physics terms are also evaluated on
  shapes without FEM data (cheap to generate: only the SDF is needed). That
  is where they add information beyond the data term. This is a separate
  training stage, see below.

**M4 status (2026-11-15): code done, training pending.** Package
`surrogate/` (data loading with flip augmentation, Re-conditioned U-Net
with hard no-slip and optional activation checkpointing, per-sample
weighted Charbonnier loss, metrics incl. a gauge-free pressure error,
training with exact resume, evaluation against the M4 criteria, GPU
benchmark). The exit criterion is checked after training on the
workstation; see `surrogate/README.md`.

**First training run (2026-11-16).** The first M4 run diverged in epoch 12:
the residual stream of the U-Net is not normalised, so the skip gains
multiplied through the levels and the stream grew ~100x within a few steps
until fp16 overflowed (65504) and the loss became NaN. Fixed by GroupNorm on
the stream at every level transition (`normalise_transitions`) and a lower
peak learning rate (5e-4); training restarts in `runs/m4_baseline_v2`.
Both changes were made at once, so a stable v2 run will not tell which of the
two was necessary; the trace (`--trace`, `max_stream`) shows whether the
stream stays bounded.

**Training stages.**

1. **Supervised:** labelled shapes only, data + BC loss, until the
   validation error flattens.
2. **Physics-informed:** add the mass, incompressibility (and optionally
   momentum) terms on the labelled shapes.
3. **Data-free physics:** mix batches of labelled shapes (all terms) with
   batches of unlabelled shapes (BC, mass, incompressibility and momentum
   only). Keep a fixed fraction of labelled samples in every epoch so the data
   term anchors the solution. Unlabelled shapes come from the same generators
   as the labelled ones, plus shapes visited by the optimizer (§9).

**Training.**

- PyTorch (already in the image: torch 2.14.1 + CUDA 12.6).
- Optimiser: AdamW with a cosine schedule, gradient clipping. L-BFGS is not
  useful for a data-driven network of this size.
- **Mixed precision:** the Quadro RTX 4000 (Turing) has fast fp16 but no
  practical bf16. Use fp16 autocast with `GradScaler`, but compute the
  finite-difference residuals in fp32.
- **Memory:** about 5 GB of the 8 GB is free (the host uses about 2.8 GB).
  Use batch size 4–8 at \(1024\times192\), with gradient accumulation if
  needed, or train on \(512\times96\) first.
- Config files (YAML with seeds), per-term loss logging, QoI errors per
  validation step, checkpoints.

**Ablations (M5):** data only; data + BC; + mass; + incompressibility;
+ momentum; U-Net versus U-Net + FNO; two grid resolutions; dataset size
(500 / 2000 / 5000 cases).

---

### 6. Datasets and splits (M3)

**Parameters.**

- Shapes from the families in §2.
- \(Re\) from 1 up to about 80 % of the onset value found in §1
  (\(Re_c\approx49\), so \(Re \lesssim 39\)). Vary only
  \(\bar U\) (fixed \(\nu\)), and sample it log-uniformly.

**Sampling design.** *Implemented (`dataset.py`):* \(Re\) is stratified
per family with a one-dimensional Latin hypercube (balanced for any number of
cases, unlike Sobol); shape parameters come from a per-case random generator.
Original wording: draw shape parameters and \(Re\) with a Sobol sequence
per family, not a full factorial grid.

**Splits.**

- Train / validation / test with held-out shapes.
- **Out-of-distribution test sets:**
  - One whole shape family held out (for example airfoils).
  - \(Re\) above the training range.
  - Shapes from optimization runs (§9).

  Report each separately.

**Size.** Start with about 1000 cases, then scale to 5000 if the learning
curve has not flattened. In addition, generate an **unlabelled** set of
5–10× as many shapes (SDF and inputs only, no FEM solve) for training
stage 3 (§5).

---

### 7. Remote workstation workflow

Data generation and training both run on the remote workstation in the
project image (`compose.yaml`, service `train`). The repository is mounted at
`/app`, so outputs stay on the host.

- **Data generation (CPU).** One case per process (`MPI.COMM_SELF` or a
  process pool), one process per core, `OMP_NUM_THREADS=1`. A steady case at
  refinement 1 takes about 5–10 s including meshing and grid extraction, so
  1000 cases on 8 cores take about 15–20 minutes.
- **Restartable.** Skip cases whose output exists with a matching parameter
  hash. Write the QA results per case and log rejected shapes.
- **Training (GPU).** A training script with config and checkpoint resume.
  Start long runs detached (`docker compose run -d`) or inside `tmux`.
- **Checks before the first long run:** `torch.cuda.is_available()`, a
  throughput benchmark of one epoch at both resolutions, and peak GPU memory.

---

### 8. Validation (M4–M6)

Evaluate on the test sets of §6. Report:

- Relative \(L^2\) errors of \(u\), \(p\) and vorticity: overall, near the
  body (within \(0.5\,L_\text{ref}\)) and in the near wake.
- Physics residuals (divergence, momentum, BC) of the network output,
  compared with the same residuals of FEM-on-grid data. FEM-on-grid is the
  floor for these residuals.
- Errors in \(C_D\) and \(C_L\), and in the \(C_p\) and \(\tau_w\)
  distributions.
- **Ranking:** Spearman correlation between network and FEM \(C_D\) over the
  test set.
- **Gradient accuracy** (needed for optimization). For a set of shapes,
  compare \(dC_D/d(\text{shape})\) from the network (autograd with respect to
  the SDF input) with FEM finite differences along random smooth shape
  perturbations. Report the cosine similarity and the relative magnitude
  error.

Produce one standard validation report (plots and a table) per trained model.

---

### 9. Surrogate-based shape and topology optimization (M6)

- **Design variable:** a level-set field \(\phi\) on the grid, or on a
  coarser grid that is upsampled smoothly. The network input is the SDF
  obtained from \(\phi\) (reinitialised, or a smoothed Heaviside for the
  mask).
- **Objective and constraints:** minimise \(C_D\) at a given \(Re\) with an
  area (volume) constraint, a minimum feature size, and the shape confined to
  the design box. Variants: maximise \(C_L/C_D\); prescribed lift.
- **Optimiser:** gradient descent on \(\phi\) through the network (autograd),
  with smoothing or filtering of the update for regularity.
- **Guarding against surrogate exploitation:**
  - Every \(N\) iterations, solve the current design with FEM.
  - If the network error exceeds a threshold, stop, or add the design to the
    training set and fine-tune (active learning).
  - Optionally, use an ensemble of networks and penalise their disagreement.
- **Final verification:** solve the final design with FEM, including a short
  transient run to confirm that it is steady at that \(Re\).
- **Reference results:**
  - Minimum-drag body in Stokes / low-\(Re\) flow (Pironneau; Borrvall &
    Petersson), qualitatively: rugby-ball shape with pointed ends.
  - Optionally, a simple FEM-based shape optimization (Fourier radius
    parameters, finite-difference gradients) as a baseline.

**Acceptance:** the FEM-evaluated \(C_D\) of the network-optimised design is
within a few percent of the reference optimum, and lower than that of the
starting shape.

---

### Milestones

| Milestone | Content | Exit criterion |
|---|---|---|
| M1 | Steady FEM reference (§1) | 2D-1 passes on the production setting; shedding onset \(Re\) recorded; tests green. *Mostly done* |
| M2 | Arbitrary shapes, grid extraction, QoI module (§2–§4) | All shape families mesh and solve; per-sample QA in place; control-volume \(C_D\) on grid within 1 % of FEM |
| M3 | Dataset v1 on the workstation (§6, §7) | About 1000 cases with QA; documented schema; splits fixed |
| M4 | Baseline U-Net, data loss only (§5) | Relative \(L^2\) error < 5 % on \(u\) and < 10 % on \(p\) on the in-distribution test set; \(C_D\) error < 3 % |
| M5 | Physics loss terms, data-free training stage and ablations (§5) | Effect of each term and of the data-free stage on accuracy, residuals and OOD error reported; chosen loss configuration recorded |
| M6 | Gradient validation and surrogate-based optimization (§8, §9) | Gradient cosine similarity > 0.9 on test shapes; FEM-verified optimum within a few percent of the reference |
