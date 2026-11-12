"""DFG / Schaefer-Turek (1996) benchmarks 2D-1, 2D-2 and 2D-3.

Each run writes ``<output>/<case>_ref<r>_dt<dt>.json`` (QoIs, pass/fail,
settings) and, for transient cases, an ``.npz`` with the force history.
``--report`` collects all results into a Markdown convergence table.

Examples::

    python -m aerodynamics.benchmarks 2d1 --refinement 1 2 3
    python -m aerodynamics.benchmarks 2d3 --refinement 1 --dt 0.005 0.0025
    python -m aerodynamics.benchmarks --report
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from mpi4py import MPI

from aerodynamics.geometry import (PRODUCTION_MESH, ChannelGeometry,
                                   MeshSettings, build_mesh)
from aerodynamics.solver import (ChannelFlow, PointEvaluator, dfg_2d3,
                                 sine_ramp)

VISCOSITY = 1e-3
DEFAULT_OUTPUT = Path(__file__).parent / "verification"

# Reference values and the acceptance ranges of Schaefer & Turek (1996).
REFERENCES = {
    "2d1": {
        "drag": (5.57953523384, (5.57, 5.59)),
        "lift": (0.010618948146, (0.0104, 0.0110)),
        "pressure_difference": (0.11752016697, (0.1172, 0.1176)),
    },
    # 2D-2 has no single reference value: use the midpoints of the ranges.
    "2d2": {
        "drag_max": (3.23, (3.22, 3.24)),
        "lift_max": (1.00, (0.99, 1.01)),
        "strouhal": (0.300, (0.295, 0.305)),
        "pressure_difference": (2.48, (2.46, 2.50)),
    },
    "2d3": {
        "drag_max": (2.950921575, (2.93, 2.97)),
        "lift_max": (0.47795, (0.47, 0.49)),
        "pressure_difference_t8": (-0.1116, (-0.115, -0.105)),
    },
}
# Stricter target for the 2D-1 drag.
DRAG_2D1_TOLERANCE = 0.005
# Cases that are part of the M1 exit criterion. The project is restricted to
# steady flow (dev_plan.md §0), so the transient cases are reference only.
REQUIRED_CASES = ("2d1",)


def _setup(refinement: float, reference_speed: float):
    geometry = ChannelGeometry()
    settings = MeshSettings(refinement=refinement)
    mesh, _, facet_tags = build_mesh(geometry, settings)
    flow = ChannelFlow(mesh, facet_tags, geometry, VISCOSITY, reference_speed)
    r, (x, y) = geometry.obstacle_radius, (geometry.obstacle_x, geometry.obstacle_y)
    # Front and back stagnation points, on the exact circle.
    stagnation = PointEvaluator(mesh, [[x - r, y], [x + r, y]])
    info = {
        "refinement": refinement,
        "mesh": settings.as_dict(),
        "cells": mesh.topology.index_map(2).size_global,
        "dofs": flow.W.dofmap.index_map.size_global * flow.W.dofmap.index_map_bs,
        "mpi_ranks": mesh.comm.size,
    }
    return flow, stagnation, info


def _pressure_difference(flow, stagnation) -> float:
    p = stagnation(flow.pressure)[:, 0]
    return float(p[0] - p[1])


def run_2d1(refinement: float) -> dict:
    flow, stagnation, info = _setup(refinement, reference_speed=0.2)
    solve = flow.solve_steady(0.2)
    forces = flow.forces()
    return {**info, "solve": solve, "qoi": {
        "drag": forces.drag_volume, "lift": forces.lift_volume,
        "pressure_difference": _pressure_difference(flow, stagnation),
        "drag_surface": forces.drag, "lift_surface": forces.lift,
        "drag_pressure": forces.drag_pressure,
        "drag_viscous": forces.drag_viscous,
    }}


def _march(flow, stagnation, dt: float, final_time: float, factor) -> dict:
    flow.start_transient()
    steps = int(round(final_time / dt))
    history = np.zeros((steps, 6))
    for k in range(steps):
        flow.step(dt, factor)
        f = flow.forces()
        history[k] = (flow.time, f.drag_volume, f.lift_volume, f.drag, f.lift,
                      _pressure_difference(flow, stagnation))
    return {name: history[:, i] for i, name in enumerate(
        ("time", "drag", "lift", "drag_surface", "lift_surface",
         "pressure_difference"))}


def _upward_crossings(t, signal):
    """Times where ``signal - mean`` crosses zero upwards (interpolated)."""
    s = signal - signal.mean()
    i = np.flatnonzero((s[:-1] < 0) & (s[1:] >= 0))
    return t[i] - s[i] * (t[i + 1] - t[i]) / (s[i + 1] - s[i])


def periodic_statistics(t, drag, lift, pressure_difference, diameter, speed,
                        periods: int) -> dict:
    """Shedding statistics over the last ``periods`` whole lift periods."""
    crossings = _upward_crossings(t, lift)
    if len(crossings) < periods + 1:
        raise RuntimeError(f"Only {len(crossings) - 1} shedding periods found")
    start, end = crossings[-periods - 1], crossings[-1]
    window = (t >= start) & (t <= end)
    period = (end - start) / periods
    # Amplitude stationarity: compare lift maxima of the two window halves.
    middle = crossings[-periods // 2 - 1]
    first = lift[(t >= start) & (t < middle)].max()
    second = lift[(t >= middle) & (t <= end)].max()
    # DFG: pressure difference at t0 + 1/(2f), t0 = time of the last lift max.
    i_max = np.flatnonzero(window)[np.argmax(lift[window])]
    t_half = t[i_max] + 0.5 * period
    dp = (np.interp(t_half, t, pressure_difference) if t_half <= t[-1]
          else np.interp(t[i_max] - 0.5 * period, t, pressure_difference))
    return {
        "drag_max": float(drag[window].max()),
        "drag_mean": float(drag[window].mean()),
        "lift_max": float(lift[window].max()),
        "lift_min": float(lift[window].min()),
        "lift_rms": float(np.sqrt(np.mean(lift[window] ** 2))),
        "strouhal": float(diameter / (period * speed)),
        "pressure_difference": float(dp),
        "periods": periods,
        "window": [float(start), float(end)],
        "lift_amplitude_drift": float(abs(second - first) / abs(second)),
    }


def run_2d2(refinement: float, dt: float, final_time: float = 12.0,
            ramp_time: float = 1.0, periods: int = 10) -> tuple[dict, dict]:
    flow, stagnation, info = _setup(refinement, reference_speed=1.0)
    h = _march(flow, stagnation, dt, final_time, sine_ramp(ramp_time))
    qoi = periodic_statistics(h["time"], h["drag"], h["lift"],
                              h["pressure_difference"],
                              flow.geometry.diameter, 1.0, periods)
    return {**info, "dt": dt, "final_time": final_time,
            "ramp_time": ramp_time, "qoi": qoi}, h


def run_2d3(refinement: float, dt: float) -> tuple[dict, dict]:
    flow, stagnation, info = _setup(refinement, reference_speed=1.0)
    h = _march(flow, stagnation, dt, 8.0, dfg_2d3)
    i_d, i_l = np.argmax(h["drag"]), np.argmax(h["lift"])
    qoi = {
        "drag_max": float(h["drag"][i_d]), "time_drag_max": float(h["time"][i_d]),
        "lift_max": float(h["lift"][i_l]), "time_lift_max": float(h["time"][i_l]),
        "pressure_difference_t8": float(h["pressure_difference"][-1]),
        "lift_max_surface": float(h["lift_surface"].max()),
    }
    return {**info, "dt": dt, "qoi": qoi}, h


def assess(case: str, qoi: dict) -> dict:
    """Compare QoIs with the references. Returns per-QoI error and pass flag."""
    result = {}
    for name, (reference, (low, high)) in REFERENCES[case].items():
        value = qoi[name]
        ok = low <= value <= high
        if case == "2d1" and name == "drag":
            ok = ok and abs(value - reference) <= DRAG_2D1_TOLERANCE * reference
        result[name] = {"value": value, "reference": reference,
                        "range": [low, high],
                        "relative_error": (value - reference) / abs(reference),
                        "pass": bool(ok)}
    return result


def _name(case, refinement, dt=None):
    return f"{case}_ref{refinement:g}" + ("" if dt is None else f"_dt{dt:g}")


def run(case: str, refinement: float, dt: float | None, output: Path,
        **kwargs):
    started = time.perf_counter()
    if case == "2d1":
        record, history = run_2d1(refinement), None
    elif case == "2d2":
        record, history = run_2d2(refinement, dt, **kwargs)
    else:
        record, history = run_2d3(refinement, dt)
    record.update(case=case, wall_time=time.perf_counter() - started,
                  assessment=assess(case, record["qoi"]))
    record["pass"] = all(v["pass"] for v in record["assessment"].values())
    if MPI.COMM_WORLD.rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        name = _name(case, refinement, dt if case != "2d1" else None)
        (output / f"{name}.json").write_text(json.dumps(record, indent=2))
        if history is not None:
            np.savez_compressed(output / f"{name}_history.npz", **history)
        summary = ", ".join(f"{k}={v['value']:.6g} ({v['relative_error']:+.2%})"
                            for k, v in record["assessment"].items())
        print(f"{name}: {'PASS' if record['pass'] else 'FAIL'}  {summary}",
              flush=True)
    return record


def report(output: Path) -> str:
    """Markdown convergence tables from all JSON results in ``output``."""
    records = [json.loads(p.read_text()) for p in sorted(output.glob("*.json"))]
    lines = ["# DFG benchmark verification", "",
             "Generated by `python -m aerodynamics.benchmarks --report`. "
             "Forces are volume-integral (reaction) values; ranges are the "
             "acceptance intervals of Schaefer & Turek (1996). 2D-1 drag "
             f"additionally needs < {DRAG_2D1_TOLERANCE:.1%} error.", "",
             f"Production mesh: refinement {PRODUCTION_MESH.refinement:g}. "
             "Only steady flow is in scope (dev_plan.md §0), so only 2D-1 is "
             "an acceptance criterion; the transient cases 2D-2 and 2D-3 are "
             "kept for reference.", ""]
    for case in REFERENCES:
        rows = sorted((r for r in records if r["case"] == case),
                      key=lambda r: (r["refinement"], -r.get("dt", 0)))
        if not rows:
            continue
        names = list(REFERENCES[case])
        status = ("acceptance criterion" if case in REQUIRED_CASES
                  else "reference only, transient flow is out of scope")
        lines += [f"## {case.upper()} ({status})", "",
                  "| refinement | cells | dofs | dt | "
                  + " | ".join(names) + " | pass |",
                  "|" + "---|" * (len(names) + 5)]
        lines.append("| reference | | | | " + " | ".join(
            f"{REFERENCES[case][n][0]:.6g} [{REFERENCES[case][n][1][0]:g}, "
            f"{REFERENCES[case][n][1][1]:g}]" for n in names) + " | |")
        for r in rows:
            cells = [f"{r['assessment'][n]['value']:.6g} "
                     f"({r['assessment'][n]['relative_error']:+.2%})"
                     + ("" if r["assessment"][n]["pass"] else " ✗")
                     for n in names]
            lines.append(
                f"| {r['refinement']:g} | {r['cells']} | {r['dofs']} | "
                f"{r.get('dt', '–')} | " + " | ".join(cells)
                + f" | {'yes' if r['pass'] else 'no'} |")
        lines.append("")
    text = "\n".join(lines)
    (output / "CONVERGENCE.md").write_text(text)
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("case", nargs="?", choices=tuple(REFERENCES))
    parser.add_argument("--refinement", type=float, nargs="+",
                        default=[PRODUCTION_MESH.refinement])
    parser.add_argument("--dt", type=float, nargs="+", default=[0.005])
    parser.add_argument("--final-time", type=float, default=12.0,
                        help="2D-2 only")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.case:
        for refinement in args.refinement:
            for dt in ([None] if args.case == "2d1" else args.dt):
                kwargs = {"final_time": args.final_time} if args.case == "2d2" else {}
                run(args.case, refinement, dt, args.output, **kwargs)
    if args.report and MPI.COMM_WORLD.rank == 0:
        print(report(args.output))


if __name__ == "__main__":
    main()
