"""Dataset of grid samples for the network (plan §3, §6, §7).

Three stages, all working on one output directory:

``init``
    Writes ``dataset.json`` (all settings) and ``manifest.json`` (one entry
    per case: family, seed, Re, labelled or not, split). Re is drawn
    log-uniformly and stratified (a one-dimensional Latin hypercube, which,
    unlike a Sobol sequence, is balanced for any number of cases) per family;
    the shape comes from a per-case random generator, so every case can be
    regenerated from its manifest entry alone.

``generate``
    Processes the manifest; run it under ``mpirun -n N`` to use N cores, one
    case per rank at a time (``MPI.COMM_SELF``). Labelled cases are meshed,
    solved, checked (``qa.check_solution``) and extracted to the grid;
    unlabelled cases only get their signed distance. Each case writes
    ``cases/<id>.npz`` and then ``cases/<id>.json``; a case whose JSON exists
    is skipped, so an interrupted run can be restarted.

``merge``
    Collects the cases into memory-mappable ``.npy`` arrays per split plus a
    ``cases.json`` sidecar (see SCHEMA.md).

Example (small)::

    python -m aerodynamics.dataset init --output data/test --labelled 8 --unlabelled 8
    mpirun -n 4 python -m aerodynamics.dataset generate --output data/test
    python -m aerodynamics.dataset merge --output data/test
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from mpi4py import MPI
from scipy.stats import qmc

from aerodynamics.geometry import (PRODUCTION_MESH, ChannelGeometry,
                                   MeshSettings, build_mesh, mesh_hash)
from aerodynamics.grid import Grid, extract_fields, obstacle_distance
from aerodynamics.qa import Thresholds, check_solution
from aerodynamics.shapes import (FAMILIES, DesignBox, ShapeRules,
                                 random_shape)
from aerodynamics.solver import ChannelFlow, SolverError

SCHEMA_VERSION = 1
SPLITS = ("train", "validation", "test", "ood_family", "ood_reynolds")


def default_config(**overrides) -> dict:
    config = {
        "schema_version": SCHEMA_VERSION,
        "seed": 1234,
        "labelled": 1000,
        "unlabelled": 5000,
        "families": list(FAMILIES),
        "holdout_family": "naca",      # all its labelled cases -> ood_family
        "holdout_fraction": 0.1,       # its share of the labelled cases
        "reynolds": [1.0, 39.0],       # plan §6: up to ~0.8 Re_c
        "ood_reynolds": [39.0, 45.0],  # extrapolation test set
        "ood_reynolds_cases": 50,
        "fractions": {"train": 0.8, "validation": 0.1, "test": 0.1},
        "viscosity": 1e-3,
        "grid": Grid().as_dict(),
        "mesh": PRODUCTION_MESH.as_dict(),
        "design_box": DesignBox().as_dict(),
        "shape_rules": ShapeRules().as_dict(),
        "qa": Thresholds().as_dict(),
        # The SDF is fine in float16; the fields are not: at Re ~ 1, p / U^2
        # is O(10-100) and float16 steps there are as large as the pressure
        # change over one grid cell.
        "sdf_dtype": "float16",
        "field_dtype": "float32",
    }
    config.update(overrides)
    return config


# ------------------------------------------------------------------- init
def _stratified_log_uniform(count: int, low: float, high: float,
                            seed: int) -> np.ndarray:
    """One value in each of ``count`` equal log-intervals, in random order."""
    if count == 0:
        return np.empty(0)
    u = qmc.LatinHypercube(d=1, seed=seed).random(count)[:, 0]
    return np.exp(np.log(low) + u * (np.log(high) - np.log(low)))


def make_manifest(config: dict) -> list[dict]:
    """Case specs: family, seed, Re, labelled, split."""
    rng = np.random.default_rng(config["seed"])
    families = config["families"]
    holdout = config["holdout_family"]
    cases = []

    def add(family, labelled, reynolds, split):
        cases.append({"id": f"case_{len(cases):06d}", "family": family,
                      "seed": [config["seed"], len(cases)],
                      "labelled": labelled, "reynolds": float(reynolds),
                      "split": split})

    # Labelled, in range: the held-out family gets a fixed share.
    n = config["labelled"]
    n_holdout = int(round(config["holdout_fraction"] * n)) if holdout else 0
    regular = [f for f in families if f != holdout]
    per_family = {f: (n - n_holdout) // len(regular) for f in regular}
    for f in regular[:(n - n_holdout) % len(regular)]:
        per_family[f] += 1
    if holdout:
        per_family[holdout] = n_holdout
    low, high = config["reynolds"]
    for k, (family, count) in enumerate(per_family.items()):
        reynolds = _stratified_log_uniform(count, low, high, config["seed"] + k)
        labels = (["ood_family"] * count if family == holdout
                  else _split_labels(count, config["fractions"], rng))
        for re, split in zip(reynolds, labels):
            add(family, True, re, split)
    # Labelled, Re above the training range (regular families only).
    low, high = config["ood_reynolds"]
    count = config["ood_reynolds_cases"]
    for re, family in zip(_stratified_log_uniform(count, low, high, config["seed"] + 99),
                          rng.choice(regular, count) if count else []):
        add(str(family), True, re, "ood_reynolds")
    # Unlabelled shapes for the data-free physics stage (training only).
    count = config["unlabelled"]
    low, high = config["reynolds"]
    for re, family in zip(_stratified_log_uniform(count, low, high, config["seed"] + 77),
                          rng.choice(regular, count) if count else []):
        add(str(family), False, re, "unlabelled")
    return cases


def _split_labels(count: int, fractions: dict, rng) -> list[str]:
    sizes = {k: int(round(v * count)) for k, v in fractions.items()}
    sizes["train"] = count - sizes["validation"] - sizes["test"]
    labels = [k for k, size in sizes.items() for _ in range(size)]
    rng.shuffle(labels)
    return labels


def init(output: Path, config: dict):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "dataset.json").exists():
        raise FileExistsError(f"{output} already holds a dataset")
    _write_json(output / "dataset.json", config)
    _write_json(output / "manifest.json", make_manifest(config))


# --------------------------------------------------------------- generate
def _write_json(path: Path, data):
    """Atomic write: a partially written file is never left behind."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)


def case_shape(spec: dict, config: dict):
    rng = np.random.default_rng(spec["seed"])
    return random_shape(rng, DesignBox(**config["design_box"]),
                        ShapeRules(**config["shape_rules"]), family=spec["family"])


def run_case(spec: dict, config: dict, cases_dir: Path) -> dict:
    """Generate one case and write its files. Returns the case record."""
    started = time.perf_counter()
    shape = case_shape(spec, config)
    geometry = ChannelGeometry(shape=shape)
    grid = Grid(**config["grid"])
    speed = spec["reynolds"] * config["viscosity"] / geometry.reference_length
    distance = obstacle_distance(geometry, grid)
    record = {**spec, "speed": speed, "shape": shape.to_dict()}
    arrays = {"sdf": distance.astype(config["sdf_dtype"])}
    if spec["labelled"]:
        settings = MeshSettings(**config["mesh"])
        try:
            mesh, _, facet_tags = build_mesh(geometry, settings, comm=MPI.COMM_SELF)
            flow = ChannelFlow(mesh, facet_tags, geometry, config["viscosity"], speed)
            record["solver"] = flow.solve_steady(speed)
        except (SolverError, RuntimeError) as error:
            record.update(status="failed", error=repr(error))
            return record
        qa = check_solution(flow, Thresholds(**config["qa"]))
        record.update(qa=qa, mesh_hash=mesh_hash(geometry, settings),
                      cells=mesh.topology.index_map(2).size_global)
        if not qa["passed"]:
            record.update(status="rejected")
            return record
        fields = extract_fields(flow, grid, distance)
        arrays["fields"] = np.concatenate(
            (fields["velocity"], fields["pressure"][None])).astype(config["field_dtype"])
        if not np.isfinite(arrays["fields"]).all():
            record.update(status="failed", error="non-finite grid field values")
            return record
    np.savez_compressed(cases_dir / f"{spec['id']}.npz", **arrays)
    record.update(status="ok", wall_time=time.perf_counter() - started)
    return record


def generate(output: Path, log=print):
    """Process all manifest cases not done yet; rank r takes every size-th."""
    comm = MPI.COMM_WORLD
    config = json.loads((output / "dataset.json").read_text())
    manifest = json.loads((output / "manifest.json").read_text())
    cases_dir = output / "cases"
    if comm.rank == 0:
        cases_dir.mkdir(exist_ok=True)
    comm.Barrier()
    try:
        for spec in manifest[comm.rank::comm.size]:
            done = cases_dir / f"{spec['id']}.json"
            if done.exists():
                continue
            try:
                record = run_case(spec, config, cases_dir)
            except Exception as error:  # a bad case must not stop the run
                record = {**spec, "status": "error", "error": repr(error),
                          "traceback": traceback.format_exc()}
            _write_json(done, record)
            log(f"[rank {comm.rank}] {spec['id']} {spec['family']} "
                f"Re={spec['reynolds']:.2f} {record['status']}")
    except BaseException:
        # Anything else (disk full, interrupt) would leave the other ranks
        # waiting in the barrier forever: stop the whole job instead. The
        # finished cases are kept, so the run can be restarted.
        if comm.size == 1:
            raise
        traceback.print_exc()
        sys.stderr.flush()
        comm.Abort(1)
    comm.Barrier()


# ------------------------------------------------------------------ merge
def merge(output: Path) -> dict:
    """Write ``shards/<split>/{sdf,fields}.npy`` and ``cases.json``."""
    config = json.loads((output / "dataset.json").read_text())
    manifest = json.loads((output / "manifest.json").read_text())
    grid = Grid(**config["grid"])
    # Build into shards.tmp and swap it in at the end, so shards of an earlier
    # merge never survive and a failed merge leaves the previous ones intact
    # (in shards/, or in shards.old/ if it fails during the swap itself).
    building = output / "shards.tmp"
    shutil.rmtree(building, ignore_errors=True)
    records = []
    for spec in manifest:
        path = output / "cases" / f"{spec['id']}.json"
        records.append(json.loads(path.read_text()) if path.exists()
                       else {**spec, "status": "missing"})
    summary = {}
    for split in (*SPLITS, "unlabelled"):
        selected = [r for r in records if r["split"] == split and r["status"] == "ok"]
        summary[split] = {"ok": len(selected), "not ok": sum(
            r["split"] == split and r["status"] != "ok" for r in records)}
        if not selected:
            continue
        directory = building / split
        directory.mkdir(parents=True, exist_ok=True)
        # The memory maps are released in ``finally``, also when an error
        # interrupts the loop: on Windows-backed mounts a directory that holds
        # an open mapping cannot be renamed or removed, which would break the
        # swap below and the clean-up of shards.tmp by a later merge.
        sdf = fields = None
        try:
            sdf = np.lib.format.open_memmap(
                directory / "sdf.npy", mode="w+", dtype=config["sdf_dtype"],
                shape=(len(selected), *grid.shape))
            if split != "unlabelled":
                fields = np.lib.format.open_memmap(
                    directory / "fields.npy", mode="w+", dtype=config["field_dtype"],
                    shape=(len(selected), 3, *grid.shape))
            for k, record in enumerate(selected):
                with np.load(output / "cases" / f"{record['id']}.npz") as data:
                    sdf[k] = data["sdf"]
                    if fields is not None:
                        fields[k] = data["fields"]
            sdf.flush()
            if fields is not None:
                fields.flush()
        finally:
            del sdf, fields
        _write_json(directory / "cases.json", selected)
    building.mkdir(exist_ok=True)
    # Swap with a copy of the old shards kept until the new ones are in place.
    old = output / "shards.old"
    shutil.rmtree(old, ignore_errors=True)
    if (output / "shards").exists():
        os.replace(output / "shards", old)
    os.replace(building, output / "shards")
    shutil.rmtree(old, ignore_errors=True)
    failures = [{k: r.get(k) for k in ("id", "split", "status", "error")}
                for r in records if r["status"] != "ok"]
    _write_json(output / "merge_summary.json",
                {"splits": summary, "not_ok": failures})
    return summary


def open_split(output: Path, split: str) -> dict:
    """Memory-mapped arrays and case records of one merged split.

    On Windows-backed mounts, release the returned arrays and any slices of
    them before running ``merge`` again: an open memory map blocks renaming
    ``shards/``.
    """
    directory = Path(output) / "shards" / split
    data = {"sdf": np.load(directory / "sdf.npy", mmap_mode="r"),
            "cases": json.loads((directory / "cases.json").read_text())}
    if (directory / "fields.npy").exists():
        data["fields"] = np.load(directory / "fields.npy", mmap_mode="r")
    return data


# -------------------------------------------------------------------- CLI
def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p_init = sub.add_parser("init", help="write settings and manifest")
    p_init.add_argument("--labelled", type=int, default=1000)
    p_init.add_argument("--unlabelled", type=int, default=5000)
    p_init.add_argument("--ood-reynolds-cases", type=int, default=50)
    p_init.add_argument("--seed", type=int, default=1234)
    p_init.add_argument("--nx", type=int, default=Grid.nx)
    p_init.add_argument("--ny", type=int, default=Grid.ny)
    p_init.add_argument("--refinement", type=float, default=PRODUCTION_MESH.refinement)
    for p in (p_init, sub.add_parser("generate", help="solve the cases (MPI)"),
              sub.add_parser("merge", help="write the .npy shards")):
        p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    rank0 = MPI.COMM_WORLD.rank == 0
    if args.command == "init" and rank0:
        mesh = dataclasses.replace(PRODUCTION_MESH, refinement=args.refinement)
        init(args.output, default_config(
            labelled=args.labelled, unlabelled=args.unlabelled,
            ood_reynolds_cases=args.ood_reynolds_cases, seed=args.seed,
            grid=Grid(nx=args.nx, ny=args.ny).as_dict(), mesh=mesh.as_dict()))
        print(f"Initialised {args.output}")
    elif args.command == "generate":
        generate(args.output, log=lambda m: print(m, flush=True))
    elif args.command == "merge" and rank0:
        print(json.dumps(merge(args.output), indent=2))


if __name__ == "__main__":
    main()
