"""Vortex-shedding onset for the DFG cylinder in the channel (plan §1.2).

Near the onset the steady flow loses stability through a Hopf bifurcation:
a small perturbation of the steady solution grows or decays as
``exp(sigma t)``, with ``sigma`` changing sign linearly in ``Re``. For each
``Re`` this module solves the steady flow, adds a small antisymmetric
perturbation, marches in time with constant inflow, and fits ``sigma`` to the
envelope of the lift deviation. ``--report`` locates the critical ``Re`` where
``sigma = 0`` by interpolating between the two runs that bracket it.

The DFG cylinder sits slightly below the channel centre (y = 0.2 against
H/2 = 0.205), so the steady flow is not exactly symmetric and the steady lift
is small but nonzero. The bifurcation is therefore slightly imperfect; the
growth rate is still well defined because the perturbation is measured
relative to the steady lift.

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
DEFAULT_DT = 0.05  # in units of D/U
DEFAULT_AMPLITUDE = 1e-4  # perturbation amplitude relative to U
FIT_SKIP = 5.0  # ignore the initial adjustment of the perturbation (D/U)
# Fit the growth only while the lift deviation is in the linear regime and
# well above round-off.
LINEAR_AMPLITUDE = 0.02
NOISE_AMPLITUDE = 1e-8  # the steady solve converges to 1e-10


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
    # |signal| peaks twice per period. Use consecutive kept peaks only, so a
    # peak dropped from the window does not bias the period.
    index = np.flatnonzero(keep)
    consecutive = np.diff(index) == 1
    if consecutive.sum() < 3:
        raise RuntimeError("Too few consecutive envelope peaks for the frequency")
    frequency = 0.5 / np.mean(np.diff(tp[index])[consecutive])
    return {"sigma": float(sigma), "frequency": float(frequency),
            "peaks_used": int(keep.sum()),
            "fit_window": [float(tp[keep][0]), float(tp[keep][-1])]}


def run(reynolds: float, refinement: float, dt_hat: float, final_time_hat: float,
        amplitude: float = DEFAULT_AMPLITUDE) -> tuple[dict, dict]:
    geometry = ChannelGeometry()
    mesh, _, facet_tags = build_mesh(geometry, MeshSettings(refinement=refinement))
    speed = reynolds * VISCOSITY / geometry.reference_length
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
    fit = fit_growth(t_hat, deviation, skip=FIT_SKIP)
    record = {
        "reynolds": reynolds, "refinement": refinement, "dt_hat": dt_hat,
        "final_time_hat": final_time_hat, "perturbation_amplitude": amplitude,
        "steady_solve": solve, "lift_steady": lift_steady,
        "sigma_hat": fit["sigma"], "strouhal": fit["frequency"],
        "fit": fit,
        "final_lift_amplitude": float(np.abs(deviation[-(steps // 10):]).max()),
    }
    return record, {"time_hat": t_hat, "lift": lift}


def critical_reynolds(records: list[dict]) -> dict:
    """Re where the growth rate changes sign.

    The estimate interpolates linearly between the two runs that bracket
    ``sigma = 0``. ``sigma(Re)`` is slightly concave, so when a third run
    exists, a quadratic through the bracket and one neighbour (the lower one
    if available) is reported as a cross-check; the difference is an estimate
    of the interpolation error.
    """
    order = np.argsort([r["reynolds"] for r in records])
    re = np.array([records[i]["reynolds"] for i in order])
    sigma = np.array([records[i]["sigma_hat"] for i in order])
    crossing = np.flatnonzero((sigma[:-1] < 0) & (sigma[1:] >= 0))
    if len(crossing) != 1:
        raise RuntimeError("The Re values must bracket sigma = 0 exactly once")
    i = int(crossing[0])
    estimate = re[i] - sigma[i] * (re[i + 1] - re[i]) / (sigma[i + 1] - sigma[i])
    result = {"critical_reynolds": float(estimate),
              "bracket": [float(re[i]), float(re[i + 1])],
              "slope": float((sigma[i + 1] - sigma[i]) / (re[i + 1] - re[i]))}
    # Quadratic through exactly three runs: the bracket and one neighbour.
    near = (np.array([i - 1, i, i + 1]) if i > 0
            else np.array([i, i + 1, i + 2]) if i + 2 < len(re) else None)
    if near is not None:
        roots = np.roots(np.polyfit(re[near], sigma[near], 2))
        real = roots[np.abs(roots.imag) < 1e-9 * np.abs(roots.real).max()].real
        inside = real[(real >= re[i]) & (real <= re[i + 1])]
        if len(inside):
            result["critical_reynolds_quadratic"] = float(inside[0])
            result["quadratic_points"] = re[near].tolist()
    return result


def refit(path: Path) -> dict:
    """A stored run, re-fitted from its history with the current settings.

    Does not modify the file. Raises ``RuntimeError`` if the run or its
    history cannot be read or fitted.
    """
    try:
        record = json.loads(path.read_text())
        with np.load(path.with_name(path.stem + "_history.npz")) as data:
            time_hat, lift = data["time_hat"], data["lift"]
        deviation = lift - record["lift_steady"]
    except (OSError, KeyError, ValueError) as error:
        raise RuntimeError(f"unreadable run: {error!r}") from error
    fit = fit_growth(time_hat, deviation, skip=FIT_SKIP)
    record.update(sigma_hat=fit["sigma"], strouhal=fit["frequency"], fit=fit)
    return record


def load_runs(output: Path, write: bool = False) -> tuple[list[dict], list[str]]:
    """All stored runs, re-fitted; with ``write`` the JSON files are updated.

    Runs that cannot be re-fitted are skipped and reported as warnings.
    """
    records, warnings = [], []
    for path in sorted(output.glob("re*.json")):
        try:
            record = refit(path)
        except RuntimeError as error:
            warnings.append(f"{path.name}: skipped ({error})")
            continue
        if write:
            path.write_text(json.dumps(record, indent=2))
        records.append(record)
    return records, warnings


def report(output: Path, write: bool = False) -> str:
    """Markdown summary of all runs in ``output`` (re-fitted in memory)."""
    records, warnings = load_runs(output, write)
    records.sort(key=lambda r: (r["refinement"], r["dt_hat"],
                                r.get("perturbation_amplitude", DEFAULT_AMPLITUDE), r["reynolds"]))
    lines = ["# Shedding onset, DFG cylinder in the channel", "",
             "Generated by `python -m aerodynamics.onset --report`. `sigma` is "
             "the growth rate of a small perturbation of the steady flow, in "
             "units of U/D. `St = f D / U` is the Strouhal number of the "
             "perturbation at constant inflow (amplitude relative to U). Fit "
             f"after t = {FIT_SKIP:g} D/U on envelope peaks between "
             f"{NOISE_AMPLITUDE:g} and {LINEAR_AMPLITUDE:g}.", "",
             "| Re | refinement | dt (D/U) | amplitude | sigma | St | peaks used "
             "| fit window (D/U) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in records:
        window = r["fit"]["fit_window"]
        amplitude = r.get("perturbation_amplitude", DEFAULT_AMPLITUDE)
        lines.append(f"| {r['reynolds']:g} | {r['refinement']:g} | {r['dt_hat']:g} "
                     f"| {amplitude:g} "
                     f"| {r['sigma_hat']:+.4f} | {r['strouhal']:.4f} "
                     f"| {r['fit']['peaks_used']} | {window[0]:.0f}–{window[1]:.0f} |")
    summary, estimates = {}, {}
    lines.append("")
    def group(r):
        return r["refinement"], r["dt_hat"], r.get("perturbation_amplitude", DEFAULT_AMPLITUDE)
    for key in sorted({group(r) for r in records}):
        subset = [r for r in records if group(r) == key]
        label = f"Refinement {key[0]:g}, dt = {key[1]:g} D/U"
        if key[2] != DEFAULT_AMPLITUDE:
            label += f", amplitude {key[2]:g}"
        try:
            fit = critical_reynolds(subset)
        except RuntimeError as error:
            lines.append(f"- {label}: no estimate ({error}).")
            continue
        name = f"refinement_{key[0]:g}_dt_{key[1]:g}"
        summary[name if key[2] == DEFAULT_AMPLITUDE else f"{name}_amplitude_{key[2]:g}"] = fit
        if key[2] == DEFAULT_AMPLITUDE:
            estimates[key[:2]] = fit["critical_reynolds"]
        check = (f"; quadratic through Re = "
                 f"{', '.join(f'{x:g}' for x in fit['quadratic_points'])}: "
                 f"{fit['critical_reynolds_quadratic']:.2f}"
                 if "critical_reynolds_quadratic" in fit else "")
        lines.append(
            f"- {label}: **Re_c = {fit['critical_reynolds']:.2f}** (linear "
            f"interpolation between Re = {fit['bracket'][0]:g} and "
            f"{fit['bracket'][1]:g}{check}).")
    # Richardson extrapolation in the time step (BDF2: second order), per
    # refinement, from the two smallest time steps.
    for refinement in sorted({r["refinement"] for r in records}):
        fits = sorted((dt, value) for (ref, dt), value in estimates.items()
                      if ref == refinement)
        if len(fits) >= 2:
            (dt1, re1), (dt2, re2) = fits[0], fits[1]
            extrapolated = re1 + (re1 - re2) / ((dt2 / dt1) ** 2 - 1)
            summary[f"refinement_{refinement:g}_dt_0"] = {
                "critical_reynolds": extrapolated, "from_dt": [dt1, dt2],
                "assumed_order": 2}
            first_order = re1 + (re1 - re2) / (dt2 / dt1 - 1)
            summary[f"refinement_{refinement:g}_dt_0"]["first_order"] = first_order
            lines.append(
                f"- Refinement {refinement:g}, extrapolated to dt -> 0 "
                f"(from dt = {dt1:g} and {dt2:g}): **Re_c = {extrapolated:.2f}** "
                f"assuming second order (BDF2); the order is not verified, a "
                f"first-order error would give {first_order:.2f}.")
    lines += [""] + [f"- Warning: {w}" for w in warnings] + ([""] if warnings else [])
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
    parser.add_argument("--dt", type=float, default=DEFAULT_DT,
                        help="time step in units of D/U")
    parser.add_argument("--final-time", type=float, default=150.0,
                        help="final time in units of D/U")
    parser.add_argument("--amplitude", type=float, default=DEFAULT_AMPLITUDE,
                        help="perturbation amplitude relative to U")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--refit", action="store_true",
                        help="with --report: also write the re-fitted JSON files")
    args = parser.parse_args()
    if args.refit and not args.report:
        parser.error("--refit requires --report")
    for reynolds in args.reynolds:
        started = time.perf_counter()
        record, history = run(reynolds, args.refinement, args.dt,
                              args.final_time, args.amplitude)
        record["wall_time"] = time.perf_counter() - started
        if MPI.COMM_WORLD.rank == 0:
            args.output.mkdir(parents=True, exist_ok=True)
            name = f"re{reynolds:g}_ref{args.refinement:g}"
            if args.dt != DEFAULT_DT:
                name += f"_dt{args.dt:g}"
            if args.amplitude != DEFAULT_AMPLITUDE:
                name += f"_amp{args.amplitude:g}"
            (args.output / f"{name}.json").write_text(json.dumps(record, indent=2))
            np.savez_compressed(args.output / f"{name}_history.npz", **history)
            print(f"Re = {reynolds:g}: sigma = {record['sigma_hat']:+.4f} U/D, "
                  f"St = {record['strouhal']:.4f}", flush=True)
    if args.report and MPI.COMM_WORLD.rank == 0:
        print(report(args.output, write=args.refit))


if __name__ == "__main__":
    main()
