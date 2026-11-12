"""Vortex-shedding onset for the DFG cylinder in the channel (plan §1.2).

Near the onset the steady flow loses stability through a Hopf bifurcation:
a small perturbation of the steady solution grows or decays as
``exp(sigma t)``, with ``sigma`` changing sign linearly in ``Re``. For each
``Re`` this module solves the steady flow, adds a small antisymmetric
perturbation, marches in time with constant inflow, and fits ``sigma`` to the
envelope of the lift deviation. ``--report`` fits ``sigma(Re)`` linearly and
reports the critical ``Re`` where ``sigma = 0``.

Times are given in convective units ``D / U``. Examples::

    python -m aerodynamics.onset 50 60 70 80
    python -m aerodynamics.onset --report
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from dolfinx import fem
from mpi4py import MPI

from aerodynamics.geometry import (PRODUCTION_MESH, ChannelGeometry,
                                   MeshSettings, build_mesh)
from aerodynamics.solver import ChannelFlow, constant_inflow

VISCOSITY = 1e-3
DEFAULT_OUTPUT = Path(__file__).parent / "verification" / "onset"
# Fit the growth only while the lift deviation is in the linear regime and
# well above round-off.
LINEAR_AMPLITUDE = 0.02
NOISE_AMPLITUDE = 1e-9


def perturbation(geometry: ChannelGeometry, amplitude: float):
    """Cross-flow bump just behind the obstacle; tiny at all boundaries."""
    r = geometry.obstacle_radius
    x0, y0 = geometry.obstacle_x + 3 * r, geometry.obstacle_y

    def values(x):
        v = np.zeros((2, x.shape[1]))
        v[1] = amplitude * np.exp(-((x[0] - x0) ** 2 + (x[1] - y0) ** 2) / r ** 2)
        return v
    return values


def envelope_peaks(t, signal):
    """Times and values of the local maxima of ``|signal|``."""
    a = np.abs(signal)
    i = np.flatnonzero((a[1:-1] > a[:-2]) & (a[1:-1] >= a[2:])) + 1
    return t[i], a[i]


def fit_growth(t, deviation, skip: float, linear_amplitude: float = LINEAR_AMPLITUDE):
    """Growth rate and frequency from the lift-deviation envelope.

    Peaks before ``skip`` (initial adjustment of the perturbation) and peaks
    above ``linear_amplitude`` (nonlinear saturation) are ignored.
    """
    tp, ap = envelope_peaks(t, deviation)
    keep = (tp >= skip) & (ap <= linear_amplitude) & (ap >= NOISE_AMPLITUDE)
    if keep.sum() < 4:
        raise RuntimeError(f"Only {keep.sum()} envelope peaks in the linear regime")
    sigma, log_a0 = np.polyfit(tp[keep], np.log(ap[keep]), 1)
    # |signal| peaks twice per period.
    frequency = 0.5 / np.mean(np.diff(tp[keep]))
    return {"sigma": float(sigma), "frequency": float(frequency),
            "peaks_used": int(keep.sum()),
            "fit_window": [float(tp[keep][0]), float(tp[keep][-1])]}


def run(reynolds: float, refinement: float, dt_hat: float, final_time_hat: float,
        amplitude: float = 1e-4) -> tuple[dict, dict]:
    geometry = ChannelGeometry()
    mesh, _, facet_tags = build_mesh(geometry, MeshSettings(refinement=refinement))
    speed = reynolds * VISCOSITY / geometry.diameter
    scale = geometry.diameter / speed  # convective time unit
    flow = ChannelFlow(mesh, facet_tags, geometry, VISCOSITY, speed)
    solve = flow.solve_steady(speed)
    lift_steady = flow.forces().lift_volume

    initial = fem.Function(flow.V)
    initial.interpolate(perturbation(geometry, amplitude * speed))
    initial.x.array[:] += flow.velocity.x.array
    flow.start_transient(initial)

    dt = dt_hat * scale
    steps = int(round(final_time_hat / dt_hat))
    t_hat, lift = np.zeros(steps), np.zeros(steps)
    for k in range(steps):
        flow.step(dt, constant_inflow)
        t_hat[k] = flow.time / scale
        lift[k] = flow.forces().lift_volume
    deviation = lift - lift_steady
    fit = fit_growth(t_hat, deviation, skip=5.0)
    record = {
        "reynolds": reynolds, "refinement": refinement, "dt_hat": dt_hat,
        "final_time_hat": final_time_hat, "perturbation_amplitude": amplitude,
        "steady_solve": solve, "lift_steady": lift_steady,
        "sigma_hat": fit["sigma"], "strouhal": fit["frequency"],
        "fit": fit, "final_lift_amplitude": float(np.abs(deviation[-steps // 10:]).max()),
    }
    return record, {"time_hat": t_hat, "lift": lift}


def critical_reynolds(records: list[dict]) -> dict:
    """Linear fit of the growth rate against Re; the root is the onset."""
    re = np.array([r["reynolds"] for r in records])
    sigma = np.array([r["sigma_hat"] for r in records])
    if not (sigma.min() < 0 < sigma.max()):
        raise RuntimeError("The Re values do not bracket sigma = 0")
    # Use the points closest to the sign change, where sigma is linear in Re.
    order = np.argsort(np.abs(sigma))[:4]
    slope, intercept = np.polyfit(re[order], sigma[order], 1)
    return {"critical_reynolds": float(-intercept / slope),
            "slope": float(slope), "fit_points": sorted(re[order].tolist()),
            "bracket": [float(re[sigma < 0].max()), float(re[sigma > 0].min())]}


def report(output: Path) -> str:
    records = sorted((json.loads(p.read_text()) for p in output.glob("re*.json")),
                     key=lambda r: (r["refinement"], r["reynolds"]))
    lines = ["# Shedding onset, DFG cylinder in the channel", "",
             "Generated by `python -m aerodynamics.onset --report`. Growth rate "
             "`sigma` of a small perturbation of the steady flow, in units of "
             "U/D; `St` is the frequency of the perturbation in units of U/D.", "",
             "| Re | refinement | dt (D/U) | sigma | St | peaks used |",
             "|---|---|---|---|---|---|"]
    for r in records:
        lines.append(f"| {r['reynolds']:g} | {r['refinement']:g} | {r['dt_hat']:g} "
                     f"| {r['sigma_hat']:+.4f} | {r['strouhal']:.4f} "
                     f"| {r['fit']['peaks_used']} |")
    summary = {}
    lines.append("")
    for refinement in sorted({r["refinement"] for r in records}):
        subset = [r for r in records if r["refinement"] == refinement]
        try:
            fit = critical_reynolds(subset)
        except RuntimeError as error:
            lines.append(f"- Refinement {refinement:g}: no estimate ({error}).")
            continue
        summary[f"refinement_{refinement:g}"] = fit
        lines.append(
            f"- Refinement {refinement:g}: **Re_c = {fit['critical_reynolds']:.1f}** "
            f"(sigma changes sign between Re = {fit['bracket'][0]:g} and "
            f"{fit['bracket'][1]:g}; linear fit through Re = "
            f"{', '.join(f'{x:g}' for x in fit['fit_points'])}).")
    lines.append("")
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    text = "\n".join(lines)
    (output / "ONSET.md").write_text(text)
    return text


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reynolds", type=float, nargs="*")
    parser.add_argument("--refinement", type=float,
                        default=PRODUCTION_MESH.refinement)
    parser.add_argument("--dt", type=float, default=0.05,
                        help="time step in units of D/U")
    parser.add_argument("--final-time", type=float, default=150.0,
                        help="final time in units of D/U")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    for reynolds in args.reynolds:
        started = time.perf_counter()
        record, history = run(reynolds, args.refinement, args.dt, args.final_time)
        record["wall_time"] = time.perf_counter() - started
        if MPI.COMM_WORLD.rank == 0:
            args.output.mkdir(parents=True, exist_ok=True)
            name = f"re{reynolds:g}_ref{args.refinement:g}"
            (args.output / f"{name}.json").write_text(json.dumps(record, indent=2))
            np.savez_compressed(args.output / f"{name}_history.npz", **history)
            print(f"Re = {reynolds:g}: sigma = {record['sigma_hat']:+.4f} U/D, "
                  f"St = {record['strouhal']:.4f}", flush=True)
    if args.report and MPI.COMM_WORLD.rank == 0:
        print(report(args.output))


if __name__ == "__main__":
    main()
