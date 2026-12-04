"""Summarize completed experiments as tables, without plotting or retraining."""

import argparse
import csv
import hashlib
import html
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


def identifier(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()[:20]


def write_csv(path, rows):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def aggregate_results(results, output=None):
    results = Path(results).resolve()
    output = Path(output).resolve() if output else results
    groups, group_settings, run_rows = defaultdict(list), {}, []
    for marker in sorted((results / "runs").glob("*/completed.json")):
        directory = marker.parent
        manifest = json.loads(marker.read_text(encoding="utf-8"))
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        if manifest.get("status") != "completed" or manifest["run_id"] != identifier(config):
            raise ValueError(f"Invalid completion/configuration: {directory}")
        # Pool seed repetitions and the explicitly corrected patience setting.
        # All other differences (including learning rate, budget and code version)
        # remain separate groups. Never choose a repeated attempt by test error.
        settings = {k: v for k, v in config.items()
                    if k not in ("seed", "model_seed", "patience")}
        group_id = identifier(settings)
        group_settings[group_id] = settings
        seed_pair = (config["seed"], config["model_seed"])
        if any((c["seed"], c["model_seed"]) == seed_pair for c, _ in groups[group_id]):
            raise ValueError(f"Duplicate seed pair {seed_pair} in group {group_id}. "
                             "Select one attempt per configuration before aggregating.")
        for key in ("train_mse", "val_mse", "test_mse", "persistence_test_mse",
                    "epochs_executed", "best_epoch", "training_seconds"):
            if not math.isfinite(metrics[key]):
                raise ValueError(f"Non-finite {key} in {directory}")
        groups[group_id].append((config, metrics))
        run_rows.append({"group_id": group_id, "run_id": manifest["run_id"],
                         "run_folder": directory.name, **config,
                         **{key: metrics[key] for key in (
                             "train_mse", "val_mse", "test_mse", "persistence_test_mse",
                             "epochs_executed", "best_epoch", "stopping_reason", "training_seconds")}})
    if not groups:
        raise ValueError(f"No completed experiments found in {results / 'runs'}")

    summaries = []
    for group_id, runs in groups.items():
        config = group_settings[group_id]
        row = {"T": config["T"], "beta": config["beta"], "m": config["m"],
               "lr": config["lr"], "n_runs": len(runs),
               "data_seeds": ";".join(str(c["seed"]) for c, _ in sorted(runs, key=lambda x: (x[0]["seed"], x[0]["model_seed"]))),
               "patience_values": ";".join(map(str, sorted({c.get("patience", 0) for c, _ in runs}))),
               "max_epochs": config["max_epochs"]}
        for key in ("train_mse", "val_mse", "test_mse", "persistence_test_mse"):
            values = [m[key] for _, m in runs]
            row[key + "_mean"] = mean(values)
            row[key + "_std"] = stdev(values) if len(values) > 1 else ""
        epochs = [m["epochs_executed"] for _, m in runs]
        row.update(epochs_mean=mean(epochs), epochs_min=min(epochs), epochs_max=max(epochs),
                   early_stopped_runs=sum(m["stopping_reason"] == "early_stopping" for _, m in runs),
                   group_id=group_id)
        summaries.append(row)
    summaries.sort(key=lambda r: (r["beta"], r["T"], r["m"], r["lr"], r["group_id"]))
    run_rows.sort(key=lambda r: (r["beta"], r["T"], r["m"], r["lr"], r["seed"], r["model_seed"]))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "results_summary.csv", summaries)
    write_csv(output / "results_by_run.csv", run_rows)
    (output / "results_summary_settings.json").write_text(
        json.dumps({"source": str(results), "groups": group_settings,
                    "notes": ["SD is sample SD across seed pairs (ddof=1), not a confidence interval.",
                              "SD is blank for one repetition; it cannot be estimated.",
                              "Patience differences are pooled and disclosed; all other configuration differences stay separate.",
                              "Train/validation/test MSE are evaluated at the best validation checkpoint."]}, indent=2),
        encoding="utf-8")
    headers = ["T", "β", "m", "Learning rate", "Runs", "Train MSE", "Validation MSE",
               "Test MSE", "Persistence test MSE", "Mean epochs", "Early stops", "Patience"]
    body = []
    for r in summaries:
        cells = [f"{r['T']:,}", f"{r['beta']:g}", str(r["m"]), f"{r['lr']:g}", str(r["n_runs"])]
        for key in ("train_mse", "val_mse", "test_mse", "persistence_test_mse"):
            sd = r[key + "_std"]
            cells.append(f"{r[key + '_mean']:.6g}" + (f" ± {sd:.3g}" if sd != "" else " (SD unavailable)"))
        cells += [f"{r['epochs_mean']:,.0f}", f"{r['early_stopped_runs']}/{r['n_runs']}", r["patience_values"]]
        body.append("<tr title='Group " + r["group_id"] + "'>" +
                    "".join("<td>" + html.escape(c) + "</td>" for c in cells) + "</tr>")
    document = """<!doctype html><html lang="en"><meta charset="utf-8">
<title>SP2 results summary</title><style>
body{font:14px system-ui,sans-serif;margin:32px;color:#243442;background:#fff}
h1{font-size:24px}p{line-height:1.6}table{border-collapse:collapse;white-space:nowrap}
th,td{padding:10px 12px;text-align:right;border-bottom:1px solid #e1e6eb}
th{background:#edf2f6;position:sticky;top:0}tbody tr:nth-child(even){background:#f8fafc}
.table{overflow:auto}a{color:#2463a0}
</style><h1>SP2 results summary</h1>"""
    document += f"<p>{len(run_rows)} completed runs · {len(summaries)} groups. "
    document += "MSE values show mean ± sample SD across seeds, evaluated at the best validation checkpoint.<br>"
    document += "Different patience settings are included together and listed explicitly. Other training settings remain separate.<br>"
    document += '<a href="results_summary.csv">Summary CSV</a> · <a href="results_by_run.csv">Individual runs CSV</a> · '
    document += '<a href="results_summary_settings.json">Full group settings</a></p><div class="table"><table><thead><tr>'
    document += "".join("<th>" + h + "</th>" for h in headers)
    document += "</tr></thead><tbody>" + "".join(body) + "</tbody></table></div></html>"
    (output / "results_summary.html").write_text(document, encoding="utf-8")
    print(f"Summarized {len(run_rows)} completed runs into {len(summaries)} groups.")
    print(f"Table: {output / 'results_summary.html'}")
    print(f"CSV:   {output / 'results_summary.csv'}")
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="Results directory containing runs/.")
    parser.add_argument("--output", type=Path, help="Defaults to the selected results directory.")
    args = parser.parse_args()
    aggregate_results(args.results, args.output)


if __name__ == "__main__":
    main()
