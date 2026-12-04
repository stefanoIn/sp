# SP2 experiments

This directory is independent of the exploratory notebook. It preserves the
reflected Euler Langevin simulator and the single-layer tanh RNN with scalar
inputs/outputs. It uses NumPy, SciPy, PyTorch and Matplotlib, already available
in the notebook's Python environment. SciencePlots is not required.

## Files

- `dynamics.py`: original repeated reflection, simulation and reflection diagnostics.
- `model.py`: RNN and linear head; unbatched sequences shaped `(T, 1)`.
- `training.py`: chronological pairs/splits, Adam, early stopping and evaluation.
- `experiment.py`: single-run CLI, shared data cache and per-run artifacts.
- `batch_run.py`: sequential grid, resume and failure recording.
- `plotting.py`: individual-run plots from saved artifacts.
- `aggregate_results.py`: tables of mean MSE and sample SD across seeds.

## Run from the terminal

From `D:\SPRL`:

```powershell
cd PROJECT/SP2

# Small smoke test, in a separate output directory
python experiment.py --T 100 --m 2 --max-epochs 4 --val-every 1 --device cpu --results results_smoke

# One experiment with the provisional training settings
python experiment.py --m 1 --T 80000 --beta 1 --seed 12

# Inspect the default 189-run grid without executing it
python batch_run.py --dry-run

# A reduced campaign; the same trajectory is reused across hidden dimensions
python batch_run.py --m-values 1 5 20 --T-values 1000 10000 --beta-values 0.1 1 10 --seeds 12 42 123

# Full provisional campaign (may take much longer than overnight)
python batch_run.py
```

All simulation and training parameters are configurable; use `--help`.
`--model-seed` defaults to the data seed. `--device auto` selects CUDA when
available. Fixed seeds make data and initialization reproducible; GPU kernels
may still vary across runs/platforms. Versions and resolved device are recorded.

## Methodology and differences from the notebook

Pairs are built after subsampling: `X=trajectory[:-1]`, `Y=trajectory[1:]`.
The split is 80/10/10 by pair count, without shuffling. With `sub_idx > 1`,
the target is one *observed* step ahead, or `sub_idx` simulation steps ahead.
If T is not divisible by sub_idx, the unsampled tail is excluded from learning.

The original notebook has fixed-budget training and records training loss before
the update but validation loss after it. This workflow uses early stopping
and evaluates **both recorded losses after the same update**.
Losses are saved at validation checkpoints, not every epoch. Global gradient
norms are saved every epoch, after backward and before the update.

Defaults: Adam learning rate 0.01, at most 10,000 epochs, validation every 25
epochs, `--patience 100` validation checks and `--min-delta 0.0001` relative improvement.
One hundred checks without meaningful improvement correspond to approximately 2,500 epochs.
The final epoch is also evaluated when it is not a multiple of the interval.
The absolute lowest validation MSE determines the saved checkpoint, restored
when training ends. A separate reference resets patience only when
`val < reference * (1-min_delta)`, allowing small improvements to accumulate.
Epoch numbers start at 1. Older fixed-budget runs remain readable but do not
count as completed runs of the new early-stopping configuration.

The model processes chunks of at most 32,000 observations by default to avoid
long-sequence cuDNN restrictions. Hidden states are **not detached** between
chunks: this remains full BPTT with one optimizer update per full training
sequence. Chunking does not remove full-BPTT memory costs. `--chunk-size 0`
disables chunking; smaller positive values are configurable.

The best checkpoint is restored before evaluation. Hidden states are recomputed
through training, validation and testing using those restored weights. Each test
prediction uses the real observed input. Test data never selects the model.

The injected variance is a diagnostic, not an exact reflected-process MSE bound.
Reflection diagnostics report fractions (multiply by 100 for percentages) over
original simulation transitions. Each split records its start and exclusive stop
indices. When subsampling, all original transitions between the split endpoints
are included, rather than treating a sampled transition as a single Euler step.
The full diagnostic also includes any unsampled final tail.

## Results and resuming

```text
results/
  data/<data-id>/
    config.json
    trajectory.npz       # full trajectory and original reflection flags, once
  runs/T80000_beta1_m20_seed12_lr0.01__<run-id>__2026-12-03_14-30-00/
    run_info.json        # start timestamp, timezone and timestamp source
    config.json          # parameters, seeds, versions, implementation hash
    metrics.json         # MSE, persistence, stopping, timing, reflection diagnostics
    arrays.npz           # losses/epoch indices, gradients, predictions for all splits
    model.pt             # best checkpoint state dictionary
    completed.json       # written last, then artifacts are reload-checked
    failure.json         # present if an attempt failed; may remain after a successful retry
```

IDs depend on the complete configuration and implementation hash. A completed
matching run is loaded and skipped. Partial/failed runs are restarted from epoch
one; there is no mid-training resume. Completed runs remain available. Batch
failures are recorded and the runner continues, then reports a nonzero exit code
if any run failed. Run one batch process per results directory.

Run folders and progress messages include T, beta, m, the data seed and learning
rate, for example `T80000_beta1_m20_seed12_lr0.01__<run-id>`. A different initialization seed is
shown as `_modelseed42`. The suffix distinguishes other settings such as the
epoch budget. Existing folders without learning rates are still readable and matching runs
from the previous implementation are renamed and reused when resuming.

Names end with `YYYY-MM-DD_HH-MM-SS` in Europe/Rome time. New runs record their
creation time; past runs use the modification time of their saved `config.json`
as an estimated start time. `run_info.json` labels that estimate explicitly.
Timestamps are kept outside the experimental configuration: resuming a run
preserves its original timestamp and does not create a duplicate experiment.
On Python installations without timezone data, install `tzdata` for ZoneInfo.

## Generate figures without retraining

Replace `<run-folder>` with the complete folder name printed by the experiment command:

```powershell
python plotting.py --run results/runs/<run-folder> --kind loss predictions gradient
python plotting.py --run results/runs/<run-folder> --kind dynamics distribution --format pdf
python plotting.py --run results/runs/<run-folder> --kind predictions --persistence
```

Each completed run automatically saves five PNG figures in its `figures/` folder:
dynamics, loss, predictions, distribution and gradient. Resuming a completed run
generates any missing figures without retraining. A plotting failure is recorded
in `plot_failure.json` and does not invalidate saved training results.
Loss plots include a dashed line at `2*eta/beta`, labelled as injected noise
variance. This equals the irreducible expected one-step MSE for the unreflected
system, but is only a reference for reflected or subsampled observations.
Persistence appears only with `--persistence` when plotting manually.
`--output` changes the figure directory; `--points` controls the
displayed trajectory length. The dynamics plot compares empirical states with
the **continuous-time** Gibbs density, not an exact discrete invariant density.
The prediction histogram is a distribution of conditional-mean estimates, not
the stationary distribution of a new simulated process.

## Aggregate results as a table

```powershell
python aggregate_results.py --results results_final
```

This writes `results_summary.html` (readable table), `results_summary.csv`
(numeric summary for Excel), `results_by_run.csv` (individual runs), and
`results_summary_settings.json` (full configuration per group) in the selected
results directory. No plots or training are performed. Rerun to refresh the table.

Rows summarize T, beta, m and learning rate over seed repetitions, with train,
validation and test MSE, persistence test MSE, sample SD, repetition counts,
epochs and stopping details. All MSE values come from the best validation
checkpoint. Different patience values are pooled explicitly to include corrected
runs; the table lists them. Other configuration differences remain separate.
Duplicate seed pairs in a group raise an error instead of averaging two attempts.
For a single repetition, SD is left blank rather than reported as zero.
