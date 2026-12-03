"""Regenerate selected figures from saved results, without training."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from .experiment import DEFAULT_RESULTS, identifier, load_run
else:
    from experiment import DEFAULT_RESULTS, identifier, load_run


def _finish(fig, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)
    print(f"Saved {destination}")


def plot_run(run_dir, kinds=("loss", "predictions"), output=None,
             extension="png", persistence=False, points=500):
    config, metrics, arrays, full, _, _ = load_run(run_dir)
    output = Path(output) if output else Path(run_dir) / "figures"
    sampled = full[::config["sub_idx"]]
    test_start = metrics["split_pair_boundaries"][2]
    X_test, Y_test = sampled[test_start:-1, 0], sampled[test_start + 1:, 0]
    prediction = arrays["test_prediction"][:, 0]
    if points < 1:
        raise ValueError("points must be positive.")
    title = f"m={config['m']}, T={config['T']}, beta={config['beta']}"

    for kind in kinds:
        if kind == "dynamics":
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            n = min(points, len(full))
            axes[0].plot(np.arange(n), full[:n, 0], lw=0.8)
            axes[0].set(xlabel="Simulation index", ylabel="State", title="Langevin trajectory")
            axes[1].hist(full[:, 0], bins=80, density=True, alpha=0.6, label="Observed states")
            x = np.linspace(config["a"], config["b"], 500)
            log_density = -config["beta"] * 0.25 * (x*x - 1)**2
            density = np.exp(log_density - log_density.max())
            integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
            density /= integrate(density, x)
            axes[1].plot(x, density, label="Continuous-time Gibbs density")
            axes[1].set(xlabel="State", ylabel="Density", title="Empirical distribution")
            axes[1].legend()
        elif kind == "loss":
            fig, ax = plt.subplots(figsize=(9, 4))
            for split in ("train", "val"):
                ax.plot(arrays["loss_epochs"], arrays[f"{split}_mse"], label=split)
            noise_variance = 2 * config["eta"] / config["beta"]
            ax.axhline(noise_variance, color="black", ls="--", alpha=0.7,
                       label=f"Injected noise variance = {noise_variance:.4g} (reference)")
            # Exact irreducible expected MSE only without reflection and for
            # a single simulation step, not generally for this reflected chain.
            if persistence:
                ax.axhline(metrics["persistence_val_mse"], ls="--", label="Validation persistence")
            ax.axvline(metrics["best_epoch"], color="gray", ls=":", label="Best checkpoint")
            ax.set(xlabel="Epoch (after update)", ylabel="MSE", title=title)
            ax.legend()
        elif kind == "predictions":
            fig, ax = plt.subplots(figsize=(12, 4))
            ax.plot(Y_test[:points], label="Ground truth")
            ax.plot(prediction[:points], label="RNN prediction")
            if persistence:
                ax.plot(X_test[:points], ls="--", alpha=0.7, label="Persistence")
            ax.set(xlabel="Test observation index", ylabel="State", title=title)
            ax.legend()
        elif kind == "distribution":
            fig, ax = plt.subplots(figsize=(8, 4))
            lo = min(config["a"], float(prediction.min()))
            hi = max(config["b"], float(prediction.max()))
            bins = np.linspace(lo, hi, 81)
            ax.hist(Y_test, bins=bins, density=True, alpha=0.5, label="Actual test states")
            ax.hist(prediction, bins=bins, density=True, alpha=0.5, label="One-step predictions")
            ax.set(xlabel="State", ylabel="Density", title=title)
            ax.legend()
        elif kind == "gradient":
            fig, ax = plt.subplots(figsize=(9, 4))
            ax.plot(arrays["gradient_epochs"], arrays["gradient_norm"])
            ax.set(xlabel="Epoch (before update)", ylabel="Global gradient norm", title=title)
            ax.set_yscale("symlog", linthresh=1e-10)
        else:
            raise ValueError(f"Unknown plot kind: {kind}")
        for ax in fig.axes:
            ax.grid(alpha=0.25)
        _finish(fig, output / f"{kind}.{extension}")


def plot_aggregate(results=DEFAULT_RESULTS, output=None, extension="png",
                   persistence=False, metric="test_mse"):
    """Mean +/- sample SD across seed pairs; separate incompatible settings."""
    results = Path(results)
    output = Path(output) if output else results / "figures"
    groups, settings = defaultdict(list), {}
    # Distinct optimisation budgets, dynamics, software versions and devices
    # are not pooled together. T, m and seeds are the intended varying axes.
    excluded = {"T", "m", "seed", "model_seed"}
    for marker in sorted((results / "runs").glob("*/completed.json")):
        try:
            config, metrics, *_ = load_run(marker.parent)
        except Exception as error:
            print(f"Skipping unreadable run {marker.parent.name}: {error}")
            continue
        common = {k: v for k, v in config.items() if k not in excluded}
        group_id = identifier(common)
        settings[group_id] = common
        groups[group_id].append((config, metrics))
    if not groups:
        raise ValueError("No completed runs found.")

    for group_id, runs in groups.items():
        buckets = defaultdict(list)
        for config, metrics in runs:
            buckets[(config["T"], config["m"])].append((config, metrics))
        rows = []
        for (T, m), bucket in sorted(buckets.items()):
            values = np.asarray([v[metric] for _, v in bucket])
            rows.append({"T": T, "m": m, "n": len(values), "mean": values.mean(),
                         "std": values.std(ddof=1) if len(values) > 1 else 0.0,
                         "persistence_mean": np.mean([v["persistence_test_mse"] for _, v in bucket])})
        fig, ax = plt.subplots(figsize=(9, 5))
        for T in sorted({row["T"] for row in rows}):
            selected = [row for row in rows if row["T"] == T]
            line = ax.errorbar([r["m"] for r in selected], [r["mean"] for r in selected],
                               yerr=[r["std"] for r in selected], marker="o", capsize=3,
                               label=f"T={T}")
            if persistence and metric == "test_mse":
                ax.plot([r["m"] for r in selected], [r["persistence_mean"] for r in selected],
                        ls="--", color=line[0].get_color(), label=f"Persistence T={T}")
        ylabel = {"test_mse": "Test MSE", "training_seconds": "Training time (seconds)",
                  "epochs_executed": "Epochs executed"}[metric]
        ax.set(xlabel="Hidden-state dimension m", ylabel=ylabel,
               title=f"beta={settings[group_id]['beta']}; mean +/- sample SD")
        ax.set_xscale("log")
        dimensions = sorted({row["m"] for row in rows})
        ax.set_xticks(dimensions)
        ax.set_xticklabels([str(m) for m in dimensions])
        ax.minorticks_off()
        ax.legend()
        ax.grid(alpha=0.25)
        stem = f"aggregate_{metric}_{group_id}"
        _finish(fig, output / f"{stem}.{extension}")
        with (output / f"{stem}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        metadata = {"settings": settings[group_id], "metric": metric,
                    "sd_note": "Sample SD (ddof=1); zero drawn for n=1, uncertainty not estimable.",
                    "runs": [{"seed": c["seed"], "model_seed": c["model_seed"],
                              "T": c["T"], "m": c["m"], "stopping_reason": v["stopping_reason"]}
                             for c, v in runs]}
        (output / f"{stem}.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Completed run directory for individual plots.")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--kind", nargs="+", default=["loss", "predictions"],
                        choices=["dynamics", "loss", "predictions", "distribution", "gradient"])
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--metric", default="test_mse",
                        choices=["test_mse", "training_seconds", "epochs_executed"])
    parser.add_argument("--format", choices=["png", "pdf"], default="png")
    parser.add_argument("--persistence", action="store_true")
    parser.add_argument("--points", type=int, default=500)
    args = parser.parse_args()
    if not args.run and not args.aggregate:
        parser.error("Specify --run or --aggregate (or both).")
    if args.run:
        plot_run(args.run, args.kind, args.output, args.format, args.persistence, args.points)
    if args.aggregate:
        plot_aggregate(args.results, args.output, args.format, args.persistence, args.metric)


if __name__ == "__main__":
    main()
