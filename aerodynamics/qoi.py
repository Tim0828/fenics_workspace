"""Aerodynamic quantities from grid fields (plan §4).

The same functions evaluate FEM fields extracted to the grid and network
predictions, so their errors are measured the same way. Inputs are the
nondimensional grid arrays of ``grid.py``: ``fields = (u_x/U, u_y/U, p/U^2)``
with shape ``(3, ny, nx)``, the signed distance ``sdf`` (positive in the
fluid) and the Reynolds number ``Re = U L_ref / nu``.

* ``control_volume_forces``: drag and lift from the momentum balance over a
  rectangle of grid nodes around the obstacle,
  F = -oint (u (u.n) + p n - nu grad(u) n) ds  (n outward from the box).
  It avoids the staircase boundary of the obstacle on the grid.
* ``surface_quantities``: pressure coefficient and skin friction along the
  exact obstacle contour, from samples at 1.5 and 3 grid spacings along the
  normal (one-sided extrapolation; grid values inside the obstacle are never
  used). On the 2 mm production grid these carry a few percent of error
  (RMS, relative to the maximum), more at sharp corners and leading edges,
  so network predictions should be compared with FEM fields evaluated
  through the same functions, not with the FEM surface values directly.

``python -m aerodynamics.qoi`` validates both against the FEM values and
writes ``verification/qoi/QOI_CHECK.md``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from aerodynamics.grid import Grid

DEFAULT_OUTPUT = Path(__file__).parent / "verification" / "qoi"


def obstacle_box(sdf: np.ndarray, grid: Grid, margin: float = 0.05):
    """Node indices ``(i0, i1, j0, j1)`` of a rectangle around the obstacle.

    The obstacle's grid bounding box grown by ``margin`` (m), kept at least
    two nodes away from the channel boundary so central differences fit.
    """
    j, i = np.nonzero(sdf < 0)
    if not len(i):
        raise ValueError("No obstacle nodes on the grid")
    dx, dy = grid.spacing
    i0 = max(i.min() - int(np.ceil(margin / dx)), 2)
    i1 = min(i.max() + int(np.ceil(margin / dx)), grid.nx - 3)
    j0 = max(j.min() - int(np.ceil(margin / dy)), 2)
    j1 = min(j.max() + int(np.ceil(margin / dy)), grid.ny - 3)
    if not (i0 < i.min() and i1 > i.max() and j0 < j.min() and j1 > j.max()):
        raise ValueError("The obstacle is too close to the channel boundary")
    return i0, i1, j0, j1


def _trapezoid(values: np.ndarray, spacing: float) -> float:
    return float(spacing * (values.sum() - 0.5 * (values[0] + values[-1])))


def control_volume_forces(fields: np.ndarray, grid: Grid, reynolds: float,
                          box=None, sdf: np.ndarray | None = None,
                          reference_length: float = 0.1) -> dict:
    """Drag and lift coefficients ``C = 2 F / (U^2 L_ref)`` from grid fields.

    The rectangle ``box = (i0, i1, j0, j1)`` (node indices) must enclose the
    obstacle and lie in the fluid; by default it is ``obstacle_box(sdf)``.
    Derivatives are second-order central differences, line integrals use the
    trapezoidal rule. Steady flow is assumed.
    """
    fields = np.asarray(fields, dtype=float)
    if box is None:
        box = obstacle_box(sdf, grid)
    i0, i1, j0, j1 = box
    u, v, p = fields
    dx, dy = grid.spacing
    nu_hat = reference_length / reynolds  # nu / U, in m
    # Per side: integral of u (u.n) + p n - nu grad(u) n, outward normal.
    sides = []
    # Right (x = x_i1, n = +x) and left (x = x_i0, n = -x): integrate over y.
    for i, sign in ((i1, 1.0), (i0, -1.0)):
        rows = slice(j0, j1 + 1)
        du_dx = (u[rows, i + 1] - u[rows, i - 1]) / (2 * dx)
        dv_dx = (v[rows, i + 1] - v[rows, i - 1]) / (2 * dx)
        un = sign * u[rows, i]
        fx = sign * p[rows, i] + u[rows, i] * un - nu_hat * sign * du_dx
        fy = v[rows, i] * un - nu_hat * sign * dv_dx
        sides.append((_trapezoid(fx, dy), _trapezoid(fy, dy)))
    # Top (y = y_j1, n = +y) and bottom (y = y_j0, n = -y): integrate over x.
    for j, sign in ((j1, 1.0), (j0, -1.0)):
        cols = slice(i0, i1 + 1)
        du_dy = (u[j + 1, cols] - u[j - 1, cols]) / (2 * dy)
        dv_dy = (v[j + 1, cols] - v[j - 1, cols]) / (2 * dy)
        vn = sign * v[j, cols]
        fx = u[j, cols] * vn - nu_hat * sign * du_dy
        fy = sign * p[j, cols] + v[j, cols] * vn - nu_hat * sign * dv_dy
        sides.append((_trapezoid(fx, dx), _trapezoid(fy, dx)))
    fx = -sum(s[0] for s in sides)
    fy = -sum(s[1] for s in sides)
    scale = 2.0 / reference_length
    return {"drag": scale * fx, "lift": scale * fy, "box": [int(b) for b in box]}


def _interpolator(array: np.ndarray, grid: Grid):
    return RegularGridInterpolator((grid.y, grid.x), np.asarray(array, dtype=float))


def surface_quantities(fields: np.ndarray, sdf: np.ndarray, grid: Grid,
                       curve: np.ndarray, reynolds: float,
                       reference_pressure: float | None = None,
                       reference_length: float = 0.1,
                       offsets: tuple[float, float] = (1.5, 3.0)) -> dict:
    """Pressure coefficient and skin friction along one closed obstacle curve.

    ``curve`` is a counter-clockwise polyline (``Shape.curves[k]``). At every
    vertex the fields are interpolated (bilinear) at ``offsets`` grid spacings
    along the outward normal and extrapolated to the wall:
    ``p_w = 2 p(d1) - p(d2)`` and, with no slip, ``du_t/dn = (4 u_t(d1) -
    u_t(d2)) / (2 d1)`` for ``d2 = 2 d1``. Vertices whose interpolation
    stencil touches the obstacle (``sdf < 0``) get NaN.

    Returns arclength ``s`` (m), ``cp = (p_w - p_inf) / (U^2 / 2)`` and
    ``cf = tau_w / (rho U^2 / 2)``, with ``p_inf`` the pressure at the inlet
    centreline unless ``reference_pressure`` is given (nondimensional).
    """
    d1, d2 = (k * max(grid.spacing) for k in offsets)
    if not np.isclose(d2, 2 * d1):
        raise ValueError("The extrapolation assumes offsets (d, 2 d)")
    tangent = np.roll(curve, -1, axis=0) - np.roll(curve, 1, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    normal = np.column_stack((tangent[:, 1], -tangent[:, 0]))  # outward (CCW)
    u_i, v_i, p_i = (_interpolator(f, grid) for f in fields)
    solid = _interpolator((np.asarray(sdf) < 0).astype(float), grid)

    def sample(distance):
        points = (curve + distance * normal)[:, ::-1]  # (y, x) order
        touched = solid(points) > 0  # any stencil node in the obstacle
        values = [f(points) for f in (u_i, v_i, p_i)]
        return values, touched

    (u1, v1, p1), bad1 = sample(d1)
    (u2, v2, p2), bad2 = sample(d2)
    if reference_pressure is None:
        reference_pressure = float(p_i([[grid.height / 2, 0.0]])[0])
    pressure = 2 * p1 - p2
    t1 = u1 * tangent[:, 0] + v1 * tangent[:, 1]
    t2 = u2 * tangent[:, 0] + v2 * tangent[:, 1]
    gradient = (4 * t1 - t2) / (2 * d1)  # d(u_t / U)/dn, in 1/m
    cp = 2 * (pressure - reference_pressure)
    cf = 2 * (reference_length / reynolds) * gradient
    bad = bad1 | bad2
    cp[bad] = np.nan
    cf[bad] = np.nan
    s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(curve, axis=0),
                                                        axis=1))))
    return {"s": s, "cp": cp, "cf": cf, "normal": normal, "tangent": tangent}


# ----------------------------------------------------------- validation
def _fem_surface(flow, curve, tangent, normal, reference_pressure, reynolds,
                 reference_length=0.1):
    """FEM C_p and C_f at the curve vertices (exact point evaluation)."""
    import ufl
    from basix.ufl import element
    from dolfinx import fem

    from aerodynamics.solver import PointEvaluator
    mesh = flow.mesh
    space = fem.functionspace(mesh, element("Discontinuous Lagrange",
                                            mesh.basix_cell(), 1, shape=(2, 2)))
    gradient = fem.Function(space)
    gradient.interpolate(fem.Expression(ufl.grad(flow.velocity),
                                        space.element.interpolation_points))
    evaluate = PointEvaluator(mesh, curve)
    speed = flow.reference_speed
    p = evaluate(flow.pressure)[:, 0] / speed ** 2
    g = evaluate(gradient).reshape(-1, 2, 2) / speed
    dut_dn = np.einsum("ni,nij,nj->n", tangent, g, normal)
    return {"cp": 2 * (p - reference_pressure),
            "cf": 2 * (reference_length / reynolds) * dut_dn}


def validate(shapes_per_family: int, reynolds_values, seed: int, grid: Grid,
             viscosity: float = 1e-3) -> list[dict]:
    from aerodynamics.geometry import PRODUCTION_MESH, ChannelGeometry, build_mesh
    from aerodynamics.grid import extract_fields, obstacle_distance
    from aerodynamics.shapes import FAMILIES, random_shape
    from aerodynamics.solver import ChannelFlow, PointEvaluator

    rng = np.random.default_rng(seed)
    rows = []
    for family in FAMILIES:
        for k in range(shapes_per_family):
            shape = random_shape(rng, family=family)
            geometry = ChannelGeometry(shape=shape)
            mesh, _, facet_tags = build_mesh(geometry, PRODUCTION_MESH)
            sdf = obstacle_distance(geometry, grid)
            for reynolds in reynolds_values:
                speed = reynolds * viscosity / geometry.reference_length
                flow = ChannelFlow(mesh, facet_tags, geometry, viscosity, speed)
                flow.solve_steady(speed)
                fem_forces = flow.forces()
                extracted = extract_fields(flow, grid, sdf)
                fields = np.concatenate((extracted["velocity"],
                                         extracted["pressure"][None]))
                row = {"family": family, "index": k, "reynolds": reynolds,
                       "drag_fem": fem_forces.drag_volume,
                       "lift_fem": fem_forces.lift_volume}
                for label, data in (("float64", fields),
                                    ("float16", fields.astype(np.float16))):
                    cv = control_volume_forces(data, grid, reynolds, sdf=sdf)
                    row[f"drag_{label}"] = cv["drag"]
                    row[f"lift_{label}"] = cv["lift"]
                row["drag_error"] = abs(row["drag_float64"] / row["drag_fem"] - 1)
                row["drag_error_float16"] = abs(row["drag_float16"] / row["drag_fem"] - 1)
                row["lift_error"] = abs(row["lift_float64"] - row["lift_fem"]) / abs(row["drag_fem"])
                # Surface quantities on the largest curve.
                curve = max(shape.curves, key=len)
                p_inf = PointEvaluator(mesh, [[0.0, geometry.height / 2]])(
                    flow.pressure)[0, 0] / speed ** 2
                surface = surface_quantities(fields, sdf, grid, curve, reynolds,
                                             reference_pressure=p_inf)
                exact = _fem_surface(flow, curve, surface["tangent"],
                                     surface["normal"], p_inf, reynolds)
                ok = np.isfinite(surface["cp"])
                row["surface_coverage"] = float(ok.mean())
                for name in ("cp", "cf"):
                    error = (np.abs(surface[name] - exact[name])[ok]
                             / np.abs(exact[name]).max())
                    row[f"{name}_rms"] = float(np.sqrt(np.mean(error ** 2)))
                    row[f"{name}_p95"] = float(np.percentile(error, 95))
                rows.append(row)
    return rows


def report(rows: list[dict], grid: Grid, tolerance: float) -> str:
    lines = ["# Aerodynamic quantities on the grid", "",
             "Generated by `python -m aerodynamics.qoi`. FEM solution on the "
             f"production mesh, extracted to the {grid.nx} x {grid.ny} grid. "
             "Drag and lift from the control-volume integral on the grid, "
             "compared with the FEM volume-integral values (drag error "
             "relative; lift error relative to the drag). `float16` uses "
             "the storage precision of the dataset. C_p and C_f: RMS and "
             "95th-percentile error relative to the maximum FEM value, on the "
             "contour vertices whose stencil lies in the fluid (coverage); the "
             "largest errors occur at sharp corners and leading edges. Plan §4 "
             f"requires drag errors below {tolerance:.0%}.", "",
             "| family | # | Re | C_D FEM | C_D grid | drag error | drag error float16 "
             "| lift error | C_p RMS / p95 | C_f RMS / p95 | coverage |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['family']} | {r['index']} | {r['reynolds']:g} | {r['drag_fem']:.4f} "
            f"| {r['drag_float64']:.4f} | {r['drag_error']:.3%} "
            f"| {r['drag_error_float16']:.3%} | {r['lift_error']:.3%} "
            f"| {r['cp_rms']:.1%} / {r['cp_p95']:.1%} | {r['cf_rms']:.1%} / {r['cf_p95']:.1%} "
            f"| {r['surface_coverage']:.0%} |")
    worst = max(r["drag_error"] for r in rows)
    worst16 = max(r["drag_error_float16"] for r in rows)
    lines += ["", f"Largest drag error: {worst:.3%} (float64), {worst16:.3%} "
              f"(float16); {'pass' if max(worst, worst16) < tolerance else 'FAIL'}.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shapes-per-family", type=int, default=2)
    parser.add_argument("--reynolds", type=float, nargs="+", default=[1.0, 39.0])
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--nx", type=int, default=Grid.nx)
    parser.add_argument("--ny", type=int, default=Grid.ny)
    parser.add_argument("--tolerance", type=float, default=0.01)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    grid = Grid(nx=args.nx, ny=args.ny)
    rows = validate(args.shapes_per_family, args.reynolds, args.seed, grid)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "qoi_check.json").write_text(json.dumps(
        {"grid": grid.as_dict(), "seed": args.seed, "rows": rows}, indent=2))
    text = report(rows, grid, args.tolerance)
    (args.output / "QOI_CHECK.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
