# Aerodynamic PINN data

FEM reference solutions for 2-D incompressible flow past obstacles of
arbitrary shape in a channel, used to train and validate a physics-informed
network. See `dev_plan.md` for the overall
plan and [SIMULATION.md](SIMULATION.md) for the equations, boundary conditions,
discretisation and code structure. Run everything from the repository root.

| Module | Purpose |
|---|---|
| `shapes.py` | Obstacle shape families (superellipse, Fourier, NACA, union), validity rules, signed distance |
| `geometry.py` | Channel geometry, Gmsh mesh with refinement fields, curved (P2) obstacle of any shape, boundary tags from physical groups, inverted-cell guard |
| `solver.py` | Taylor–Hood Navier–Stokes solver: steady Newton with continuation, BDF2 time stepping, surface and volume forces, MPI-safe point evaluation |
| `benchmarks.py` | DFG 2D-1 / 2D-2 / 2D-3 verification runs and convergence report |
| `onset.py` | Shedding onset (critical Re) from perturbation growth rates |
| `qa.py` | Per-sample quality checks; production-mesh check on new shapes |
| `grid.py` | Network grid, signed distance on the grid, FEM-to-grid extraction |
| `qoi.py` | Drag, lift, C_p and C_f from grid fields (same code for FEM and network output) |
| `dataset.py` | Dataset generation (init, MPI-parallel generate, merge to `.npy` shards); layout in [SCHEMA.md](SCHEMA.md) |
| `generate_pinn_data.py` | Earlier point-cloud archive per cylinder case (superseded by `dataset.py` for training data) |
| `verification/` | Benchmark, onset and shape mesh-check results |

## Conventions

- Pressure is kinematic (`p/rho`); there is no density parameter.
- Viscous term in gradient form, so the outlet condition is do-nothing,
  `(-p I + nu grad u) n = 0`, as in the DFG benchmark. A PINN outlet loss must
  use the same condition.
- Force coefficients `C = 2 F / (U_mean^2 L_ref)` and `Re = U_mean L_ref / nu`
  with the fixed reference length `L_ref = 0.1` (the DFG cylinder diameter),
  so they stay comparable when the obstacle changes. Totals are volume-integral
  (reaction) forces, which converge faster than the surface integral; the
  surface integral supplies the pressure / viscous split.
- `C_p` uses the pressure at the inlet centreline `(0, H/2)` as `p_inf`.
- Transient runs start from rest with a `sin(pi t / 2 T_r)` inflow ramp, so
  the initial and boundary data are compatible. Velocity and pressure are both
  at `t_{n+1}`.
- The regime follows from `Re`: steady below `--critical-re`,
  transient otherwise. The default 49.0 is the measured shedding onset of the
  DFG cylinder in this channel (`verification/onset/ONSET.md`).

## Tests and verification

```bash
python -m pytest aerodynamics/tests
python -m aerodynamics.benchmarks 2d1 --refinement 1 2 3
python -m aerodynamics.benchmarks 2d3 --refinement 1 --dt 0.0025 0.00125
python -m aerodynamics.benchmarks 2d2 --refinement 1 --dt 0.0025 --final-time 15
python -m aerodynamics.benchmarks --report   # writes verification/CONVERGENCE.md
python -m aerodynamics.onset 40 45 50 55 60   # growth rates near the shedding onset
python -m aerodynamics.onset --report         # writes verification/onset/ONSET.md
```

## Generating data

```bash
# Steady, Re = 20 (DFG 2D-1)
python -m aerodynamics.generate_pinn_data --inflow-speed 0.2 --output data/steady

# Sweep; each (radius, speed) pair is one case, regime chosen per case
python -m aerodynamics.generate_pinn_data \
  --obstacle-radius 0.04 0.05 0.06 --inflow-speed 0.2 0.5 1.0 \
  --output data/sweep

# In parallel (one mesh distributed over ranks; rank 0 writes)
mpirun -n 4 python -m aerodynamics.generate_pinn_data --inflow-speed 1.0
```

Transient cases store snapshots from `--record-start` on, every
`--save-every` steps, plus the `t = 0` initial condition and the final step.
The force history is stored for every step, with its own time array.

The archive layout is defined in `generate_pinn_data.SCHEMA` (key, shape,
dtype, units, description), and `tests/test_generate_pinn_data.py` checks it.
Main points:

- All fields (`velocity`, `pressure`, `velocity_gradient`, `vorticity`) are
  evaluated at the same points, `coordinates`, for every `snapshot_times`.
- Boundary samples lie on the exact geometry and carry outward normals and
  labels (`1` inlet, `2` outlet, `3` walls, `4` obstacle). `boundary_velocity`
  is the Dirichlet target and is NaN on the outlet, whose target is the zero
  `boundary_traction`. `boundary_pressure` is the FEM pressure.
- `metadata` is a JSON string with the parameters, Reynolds number,
  nondimensional scales, mesh settings and hash, git commit and versions.
- Arrays are in the dimensional DFG units. Nondimensionalisation happens in
  the extraction stage (plan §3).

The `--mesh` option of the previous version has been removed. Boundary tags
now come from Gmsh physical groups created together with the geometry (defect
D11).

## Generating the training dataset on the remote workstation

The workstation runs the same image as the dev container (`compose.yaml`,
service `train`), with the repository mounted at `/app`; the dataset is
written to `data/` in the repository (ignored by git).

1. **Get the code** (on the workstation, e.g. over SSH):

   ```bash
   git clone https://github.com/Tim0828/fenics_workspace.git
   cd fenics_workspace        # later: git pull
   ```

2. **Build the image** (first time, and after changes to the Dockerfile or
   `requirements.txt`):

   ```bash
   docker compose build
   ```

3. **Open a shell in the container** (optional, for interactive work):

   ```bash
   docker compose run --rm train bash
   # inside: python -m pytest aerodynamics/tests   (~1 min)
   ```

   Alternatively connect VS Code with *Remote-SSH* and use *Dev Containers:
   Reopen in Container* (CPU build of the same image).

4. **Smoke test** (about a minute):

   ```bash
   docker compose run --rm train python -m aerodynamics.dataset init \
       --output data/smoke --labelled 8 --unlabelled 8 --ood-reynolds-cases 2
   docker compose run --rm -e OMP_NUM_THREADS=1 train \
       mpirun -n 4 python -m aerodynamics.dataset generate --output data/smoke
   docker compose run --rm train python -m aerodynamics.dataset merge --output data/smoke
   ```

   `merge` prints the number of usable cases per split; failed or rejected
   cases are listed in `data/smoke/merge_summary.json`.

5. **Full dataset.** Choose the number of processes from `nproc` (one core
   and ~0.5 GB memory each), and start the generation detached so it survives
   a dropped connection:

   ```bash
   docker compose run --rm train python -m aerodynamics.dataset init --output data/v1
   docker compose run -d --name datagen -e OMP_NUM_THREADS=1 train \
       mpirun -n 8 python -m aerodynamics.dataset generate --output data/v1
   docker logs -f datagen                      # progress (Ctrl-C stops following only)
   ls data/v1/cases/*.json | wc -l             # finished cases
   ```

   The defaults are 1000 labelled + 50 high-Re + 5000 unlabelled cases on a
   1024 × 192 grid. Rough estimate from laptop timings: ~8 s per labelled and
   ~2 s per unlabelled case per core, i.e. ~40 min on 8 cores, and ~9 GB of
   disk for `cases/` plus `shards/` (fields in float32, SDF in float16).

6. **Restart after an interruption:** the run skips finished cases (those
   with a `cases/<id>.json`; cases that failed or were rejected count as
   finished and are not retried). Remove the stopped container and start the
   same command again. If one process dies, the whole MPI job stops, so check
   the end of `docker logs datagen` for the cause first:

   ```bash
   docker rm datagen
   docker compose run -d --name datagen -e OMP_NUM_THREADS=1 train \
       mpirun -n 8 python -m aerodynamics.dataset generate --output data/v1
   ```

7. **Merge** into memory-mappable shards when all cases are done:

   ```bash
   docker compose run --rm train python -m aerodynamics.dataset merge --output data/v1
   ```

`data/` must be writable by the container user (uid 1000): on the
workstation, `mkdir -p data` before the first run as a user with uid 1000,
or `sudo chown 1000 data`. Files are written as uid 1000; see
`.devcontainer/README.md` if the workstation account has a different uid.
