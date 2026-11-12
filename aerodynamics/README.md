# Aerodynamic PINN data

FEM reference solutions for 2-D incompressible flow past a cylinder in a
channel, used to train and validate a PINN. See `dev_plan.md` for the overall
plan and [SIMULATION.md](SIMULATION.md) for the equations, boundary conditions,
discretisation and code structure. Run everything from the repository root.

| Module | Purpose |
|---|---|
| `geometry.py` | Channel geometry, Gmsh mesh with refinement fields, curved (P2) obstacle, boundary tags from physical groups |
| `solver.py` | Taylor–Hood Navier–Stokes solver: steady Newton with continuation, BDF2 time stepping, surface and volume forces, MPI-safe point evaluation |
| `benchmarks.py` | DFG 2D-1 / 2D-2 / 2D-3 verification runs and convergence report |
| `onset.py` | Shedding onset (critical Re) from perturbation growth rates |
| `generate_pinn_data.py` | Writes one `.npz` archive per case |
| `verification/` | Benchmark results and `CONVERGENCE.md` |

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
