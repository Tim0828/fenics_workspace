# Aerodynamic PINN data

`generate_pinn_data.py` runs a steady or transient incompressible Navier–Stokes case
based on `fenics_tutorial_04.py` and writes one compressed `.npz` archive per
parameter combination. The archive contains velocity, pressure, velocity
gradients, boundary samples, initial-condition samples, snapshot times, mesh
coordinates, uniformly sampled interior collocation points, and derived
drag, lift, and obstacle-surface pressure coefficients. These aerodynamic
quantities are postprocessed from the FEM fields; they are not PINN targets.

Generate a parameter sweep:

```bash
python tutorials/aerodynamics/generate_pinn_data.py \
  --obstacle-radius 0.04 0.05 0.06 \
  --inflow-speed 0.8 1.0 1.2 \
  --final-time 2.5 \
  --output tutorials/aerodynamics/data
```

For a steady reference case:

```bash
python aerodynamics/generate_pinn_data.py \
  --mode steady --inflow-speed 0.8 1.0 1.2 \
  --output aerodynamics/steady_data
```

Use an existing Gmsh mesh instead:

```bash
python tutorials/aerodynamics/generate_pinn_data.py \
  --mesh path/to/mesh.msh --output tutorials/aerodynamics/data
```

The imported mesh must use boundary geometry compatible with the default
channel convention: inlet at `x=0`, outlet at `x=2.2`, walls at `y=0` and
`y=0.41`, and a circular obstacle centered at `(0.2, 0.2)`. For other
geometries, adapt `mark_boundaries`.

The main arrays have shapes `velocity: (time, points, 2)`,
`pressure: (time, pressure_points)`, and
`velocity_gradient: (time, gradient_points, 2, 2)`. The corresponding
`coordinates` and `gradient_coordinates` arrays identify those points.
`boundary_coordinates` and `boundary_labels` identify boundary samples
(`1=inlet`, `2=outlet`, `3=walls`, `4=obstacle`). `collocation_points` are
rejected-sample points guaranteed to lie inside the fluid mesh. `drag` and
`lift` and `surface_pressure_coefficient` are derived validation quantities.
`boundary_velocity` and `boundary_pressure` provide field boundary targets.
For transient cases, `initial_velocity` and `initial_pressure` provide the
initial-condition targets. The PINN should take field variables as outputs
and derive drag, lift, and pressure integrals from those fields.
