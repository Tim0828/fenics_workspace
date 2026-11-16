# Surrogate network

U-Net surrogate for steady channel flow around arbitrary obstacles, trained
on the dataset of `aerodynamics/dataset.py` (layout in
[aerodynamics/SCHEMA.md](../aerodynamics/SCHEMA.md)). The plan is in
[aerodynamics/dev_plan.md](../aerodynamics/dev_plan.md) §5; this is milestone
M4: the baseline with the data loss only.

| Module | Purpose |
|---|---|
| `data.py` | `ShardDataset`: inputs (SDF, fluid mask, coordinates), Re feature, normalised targets, loss weights; vertical-flip augmentation |
| `model.py` | U-Net with Re conditioning (FiLM) and hard no-slip in the obstacle; optional activation checkpointing |
| `losses.py` | Weighted Charbonnier data loss, averaged per sample |
| `metrics.py` | Relative L2 errors, drag and lift errors (same grid operator for prediction and FEM) |
| `train.py` | Training with resume; writes a run directory |
| `evaluate.py` | Metrics per split and the M4 exit criteria |
| `benchmark.py` | Step time and peak GPU memory per batch size |
| `configs/m4_baseline.yaml` | Baseline settings |

## Run directory

`train.py` writes into the `run` directory of the config:

- `config.yaml`: the settings used;
- `normalisation.json`: target and Re statistics of the train split;
- `log.jsonl`: one line per epoch (train and validation loss per field,
  learning rate, time, peak GPU memory) and `loss.png`;
- `checkpoints/last.pt` (resume) and `checkpoints/best.pt` (lowest
  validation loss);
- after `evaluate.py`: `EVALUATION.md` and `evaluation.json`.

## Training on the workstation

Run from the repository root on the workstation, with the merged dataset in
`data/v1` (see `aerodynamics/README.md`). The image must be up to date
(`git pull`, then `docker compose build` if the Dockerfile or
`requirements.txt` changed).

1. **Check the GPU and measure memory** (a minute or two):

   ```bash
   docker compose run --rm train python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   docker compose run --rm train python -m surrogate.benchmark \
       --config surrogate/configs/m4_baseline.yaml --batch-sizes 2 4 6 --checkpoint-levels 0 1 2
   ```

   About 5 GB of the 8 GB are free on the workstation. Choose the fastest
   combination (samples/s) whose peak *reserved* memory stays below about
   4.5 GB, and
   set `batch_size` and `model.checkpoint_levels` in the config. If only
   batch 2 fits, use `accumulation_steps: 2` to keep an effective batch of 4.

2. **Train** detached, so it survives a dropped connection:

   ```bash
   docker compose run -d --name train-m4 train python -m surrogate.train \
       --config surrogate/configs/m4_baseline.yaml
   docker logs -f train-m4          # one line per epoch
   ```

   Progress is also in `runs/m4_baseline_v2/log.jsonl` and `loss.png`.

   Add `--trace` to record every optimizer step in `trace.jsonl` (gradient
   norm, GradScaler scale, learning rate, largest weight and weight change,
   peak residual-stream activation) and to save the state before and after
   the first non-finite loss. It costs a few percent of speed and ~0.2 GB of
   GPU memory. A non-finite batch is skipped and logged; more than 10 in a
   row, or more than 5 % of an epoch, stops the run. Inspect a saved state
   with `python -m surrogate.diagnose_nonfinite --run <run> --checkpoint
   nonfinite` (or `before_nonfinite`).

3. **Resume** after an interruption (continues from `last.pt` with the same
   learning-rate schedule and shuffling):

   ```bash
   docker rm train-m4
   docker compose run -d --name train-m4 train python -m surrogate.train \
       --config surrogate/configs/m4_baseline.yaml --resume
   ```

   The config must be unchanged: the learning-rate schedule depends on the
   epochs, batch size and accumulation, and a mismatch is refused.

4. **Evaluate** the best checkpoint on the test and out-of-distribution
   splits:

   ```bash
   docker compose run --rm train python -m surrogate.evaluate --run runs/m4_baseline_v2
   ```

   This prints `runs/m4_baseline_v2/EVALUATION.md`, including the M4 exit
   criteria (mean over the test split): velocity L2 < 5 %, pressure L2
   < 10 %, drag error < 3 %.

`runs/` is not tracked by git; copy `EVALUATION.md`, `loss.png` and
`config.yaml` of a run you want to keep into the repository if needed
(`*.png` is ignored, so add the plot with `git add -f`). The mixed-precision
path (autocast, gradient scaling) only runs on the GPU; the tests run on CPU.

## Tests

```bash
python -m pytest surrogate/tests   # CPU, synthetic data, ~10 s
```
