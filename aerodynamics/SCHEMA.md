# Dataset layout (schema version 1)

Written by `python -m aerodynamics.dataset` (see `dataset.py`). One dataset is
one directory:

```
<output>/
├── dataset.json          all settings (grid, Re range, mesh, shape rules, QA thresholds, seeds, dtypes)
├── manifest.json         one entry per case: id, family, seed, labelled, reynolds, split
├── cases/                generation output, one pair per case
│   ├── case_000000.npz   arrays of the case (written first)
│   └── case_000000.json  case record (written last: marks the case as done)
├── shards/               written by `merge`
│   └── <split>/
│       ├── sdf.npy       (N, ny, nx)
│       ├── fields.npy    (N, 3, ny, nx)   labelled splits only
│       └── cases.json    case records, in the order of the arrays
└── merge_summary.json    counts per split and the cases that are not ok
```

Splits: `train`, `validation`, `test` (in-distribution), `ood_family` (all
cases of the held-out shape family), `ood_reynolds` (Re above the training
range) and `unlabelled` (shapes without FEM solution, for the data-free
physics stage).

## Grid arrays

All arrays use the node-centred grid of `dataset.json["grid"]`: `nx` × `ny`
nodes on `[0, length] × [0, height]`, including the boundary nodes. Index
`[j, i]` is the node at `x_i = i · length / (nx − 1)`, `y_j = j · height / (ny − 1)`.
The SDF is stored as `dataset.json["sdf_dtype"]` (default `float16`) and the
fields as `dataset.json["field_dtype"]` (default `float32`: at Re ≈ 1,
`p / U²` is O(10–100), where float16 steps are as large as the pressure
change over one grid cell).

| Array | Shape | Units | Content |
|---|---|---|---|
| `sdf` | `(ny, nx)` | m | signed distance to the obstacle, positive in the fluid, exact from the shape polylines |
| `fields[0]`, `fields[1]` | `(ny, nx)` | – | velocity `u_x / U`, `u_y / U` |
| `fields[2]` | `(ny, nx)` | – | kinematic pressure `p / U²`; the outlet condition fixes `p ≈ 0` at `x = length` |

`U` is the mean inflow speed of the case (`speed` in the record), and
`Re = U · L_ref / ν` with `L_ref = 0.1` and `ν = dataset.json["viscosity"]`.
Nodes inside the obstacle (`sdf < 0`) have all fields 0. Fluid nodes are
exact point evaluations of the FEM solution (Taylor–Hood P2/P1 on the
production mesh).

Not stored, built by the loader: the fluid mask (from `sdf`), the coordinate
channels (from the grid) and the Re channel (from the record).

## Case record (`cases/<id>.json`, `shards/<split>/cases.json`)

| Key | Content |
|---|---|
| `id`, `family`, `seed`, `labelled`, `reynolds`, `split` | the manifest entry |
| `speed` | mean inflow speed `U` (m/s) |
| `shape` | `Shape.to_dict()`: family, parameters, curves (polylines), corner indices |
| `status` | `ok`, `rejected` (QA failed), `failed` (meshing or solver failed) or `error` (unexpected exception, with traceback) |
| `solver` | Newton continuation steps and iterations (labelled) |
| `qa` | `qa.check_solution` result: metrics (volume and surface drag and lift coefficients, force agreement, mass balance), failed checks, thresholds |
| `mesh_hash`, `cells` | mesh identification |
| `wall_time` | seconds for the case |

Force coefficients are `C = 2F / (U² L_ref)`; `drag` and `lift` are the
volume-integral values.

## Reading

```python
from aerodynamics.dataset import open_split
train = open_split("data/v1", "train")   # memory-mapped, nothing loaded yet
sdf, fields, cases = train["sdf"], train["fields"], train["cases"]
```

The arrays are memory maps. On a Windows drive mounted into Docker, a
directory with an open memory-mapped file cannot be renamed, so release them
and any slices taken from them (`del train, sdf, fields`) before running
`merge` again on the same dataset.
