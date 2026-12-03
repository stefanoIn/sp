"""Run and save one experiment; completed matching configurations are skipped."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import traceback
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import torch

if __package__:
    from .dynamics import simulate_langevin, reflection_diagnostics
    from .model import RNN
    from .training import prepare_data, train_model, evaluate_model
else:
    from dynamics import simulate_langevin, reflection_diagnostics
    from model import RNN
    from training import prepare_data, train_model, evaluate_model


DEFAULTS = dict(T=80000, beta=1.0, eta=0.01, seed=12, model_seed=None,
                x0=0.0, a=-2.0, b=2.0, sub_idx=1, m=1, lr=1e-2,
                max_epochs=10000, val_every=25, patience=100, min_delta=1e-4,
                chunk_size=32000, device="auto")
DEFAULT_RESULTS = Path(__file__).resolve().parent / "results"
# This revision differs only in run naming, not in the experiment methodology.
PRE_NAMING_IMPLEMENTATION = "7639808ba824b79bb5d3414938783bf68342711efd8d5cb1a5da01d4392446e8"
PRE_LR_NAMING_IMPLEMENTATION = "b3123377f29c028131a221b2ff49500a736620560a562efb68f825126e5e3208"
PRE_TIMESTAMP_IMPLEMENTATION = "8407f1810c624c89bcd8a8e6e4707e4c78b5154a65ced4c58153bdff3e4ffcb6"
PRE_TIMESTAMP_SUFFIX_IMPLEMENTATION = "e022892d4c11e696e4d623fe853fc2ba879baba45492752140bc781c7cb8552e"
PRE_AUTO_PLOT_IMPLEMENTATION = "8fbdda5129f132e1c177895544f6633c9469508f7b406004d41db7c19c02a43e"


def identifier(config):
    encoded = json.dumps(config, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()[:20]


def run_name(config, include_lr=True, started_at=None, legacy_timestamp_prefix=False):
    """Readable experimental settings plus the unique configuration identifier."""
    name = f"T{config['T']}_beta{config['beta']:g}_m{config['m']}_seed{config['seed']}"
    if include_lr:
        name += f"_lr{config['lr']:g}"
    if config.get("model_seed", config["seed"]) != config["seed"]:
        name += f"_modelseed{config['model_seed']}"
    name = f"{name}__{identifier(config)}"
    if started_at is not None:
        stamp = datetime.fromisoformat(started_at).astimezone(ZoneInfo("Europe/Rome"))
        timestamp = stamp.strftime("%Y-%m-%d_%H-%M-%S")
        name = timestamp + "_" + name if legacy_timestamp_prefix else name + "__" + timestamp
    return name


def run_metadata(existing=None):
    """Keep timestamps outside the configuration so resume ignores wall time."""
    if existing is not None:
        path = existing / "run_info.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        started = datetime.fromtimestamp((existing / "config.json").stat().st_mtime,
                                         tz=ZoneInfo("Europe/Rome"))
        source = "estimated_from_config_file_mtime"
    else:
        started = datetime.now(ZoneInfo("Europe/Rome"))
        source = "recorded_at_run_creation"
    return {"started_at": started.isoformat(timespec="seconds"),
            "timezone": "Europe/Rome", "timestamp_source": source}


def find_existing_run(runs_dir, config):
    """Recognize the previous hash-only format without rerunning its results."""
    for candidate in (runs_dir / run_name(config), runs_dir / run_name(config, include_lr=False),
                      runs_dir / identifier(config)):
        if candidate.exists():
            return candidate, config
    for path in sorted(runs_dir.glob("*/config.json")):
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if old.get("implementation_sha256") not in (
                PRE_NAMING_IMPLEMENTATION, PRE_LR_NAMING_IMPLEMENTATION,
                PRE_TIMESTAMP_IMPLEMENTATION,
                PRE_TIMESTAMP_SUFFIX_IMPLEMENTATION,
                PRE_AUTO_PLOT_IMPLEMENTATION,
                config["implementation_sha256"]):
            continue
        comparable = {**old, "implementation_sha256": config["implementation_sha256"]}
        if comparable == config:
            return path.parent, old
    return None, config


def source_hash(names):
    digest = hashlib.sha256()
    for name in names:
        digest.update((Path(__file__).parent / name).read_bytes())
    return digest.hexdigest()


def save_json(path, value):
    """Replace a JSON file atomically, so a partial write is never completion."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def _save_npz(path, **arrays):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)


def ensure_run_plots(run_dir):
    """Create missing standard figures without invalidating completed training."""
    run_dir = Path(run_dir)
    kinds = ("dynamics", "loss", "predictions", "distribution", "gradient")
    missing = [kind for kind in kinds
               if not (run_dir / "figures" / f"{kind}.png").is_file()
               or (run_dir / "figures" / f"{kind}.png").stat().st_size == 0]
    if not missing:
        return True
    try:
        if __package__:
            from .plotting import plot_run
        else:
            from plotting import plot_run
        plot_run(run_dir, kinds=missing)
        return True
    except Exception:
        save_json(run_dir / "plot_failure.json", {"status": "plotting_failed",
                  "traceback": traceback.format_exc()})
        print(f"Plotting failed for {run_dir.name}; training results are saved. "
              "See plot_failure.json; missing figures will be retried on resume.", flush=True)
        return False


def load_run(run_dir):
    """Load a completed run and its shared data; also used to verify resume."""
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "completed.json").read_text())
    if manifest["status"] != "completed":
        raise ValueError("Run is not complete.")
    config = json.loads((run_dir / "config.json").read_text())
    info_path = run_dir / "run_info.json"
    started_at = (json.loads(info_path.read_text())["started_at"]
                  if info_path.exists() else None)
    if (identifier(config) != manifest["run_id"]
            or run_dir.name not in (manifest["run_id"], run_name(config),
                                   run_name(config, include_lr=False),
                                   run_name(config, started_at=started_at),
                                   run_name(config, started_at=started_at, legacy_timestamp_prefix=True))):
        raise ValueError("Run configuration does not match its identifier.")
    metrics = json.loads((run_dir / "metrics.json").read_text())
    with np.load(run_dir / "arrays.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    data_dir = run_dir.parent.parent / "data" / manifest["data_id"]
    with np.load(data_dir / "trajectory.npz", allow_pickle=False) as archive:
        full = archive["trajectory"]
        reflected = archive["reflected"]
    checkpoint = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True)
    model = RNN(m=config["m"])
    model.load_state_dict(checkpoint)
    if not np.isfinite(metrics["test_mse"]) or len(arrays["test_prediction"]) == 0:
        raise ValueError("Invalid saved results.")
    return config, metrics, arrays, full, reflected, model


def run_experiment(config=None, results=DEFAULT_RESULTS, verbose=True):
    config = {**DEFAULTS, **(config or {})}
    unknown = set(config) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown configuration keys: {unknown}")
    config["model_seed"] = config["seed"] if config["model_seed"] is None else config["model_seed"]
    if config["device"] == "auto":
        config["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    config.update(format_version=1,
                  implementation_sha256=source_hash(["dynamics.py", "model.py", "training.py", "experiment.py"]),
                  torch_version=str(torch.__version__), numpy_version=np.__version__,
                  python_version=platform.python_version())
    root = Path(results).resolve()
    runs_dir = root / "runs"
    existing, config = find_existing_run(runs_dir, config)
    run_id = identifier(config)
    info = run_metadata(existing)
    name = run_name(config, started_at=info["started_at"])
    run_dir = runs_dir / name
    if existing is not None and existing != run_dir:
        # Both resolved paths must remain immediately inside this results/runs.
        if existing.resolve().parent != runs_dir.resolve() or run_dir.resolve().parent != runs_dir.resolve():
            raise ValueError("Run rename would leave the results directory.")
        existing.rename(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json(run_dir / "run_info.json", info)
    marker = run_dir / "completed.json"
    if marker.exists():
        try:
            load_run(run_dir)
            print(f"SKIP completed {name}", flush=True)
            ensure_run_plots(run_dir)
            return run_dir
        except Exception as error:
            print(f"Incomplete/unreadable artifacts: retrying {name}: {error}", flush=True)
            marker.unlink()
    save_json(run_dir / "config.json", config)
    print(f"RUN {name}: T={config['T']} beta={config['beta']} m={config['m']} "
          f"seed={config['seed']} device={config['device']}", flush=True)
    try:
        if config["m"] < 1:
            raise ValueError("m must be positive.")
        # sub_idx is excluded: all sampling intervals can share the original path.
        simulation = {key: config[key] for key in ("T", "eta", "beta", "seed", "x0", "a", "b")}
        data_config = {**simulation, "numpy_version": np.__version__,
                       "dynamics_sha256": source_hash(["dynamics.py"])}
        data_id = identifier(data_config)
        data_dir = root / "data" / data_id
        data_dir.mkdir(parents=True, exist_ok=True)
        data_file = data_dir / "trajectory.npz"
        if data_file.exists():
            with np.load(data_file, allow_pickle=False) as archive:
                full, reflected = archive["trajectory"], archive["reflected"]
            if full.shape != (config["T"] + 1, 1) or reflected.shape != (config["T"],):
                raise ValueError("Cached trajectory has an invalid shape.")
        else:
            full, _, reflected = simulate_langevin(**simulation)
            _save_npz(data_file, trajectory=full, reflected=reflected)
        save_json(data_dir / "config.json", data_config)
        if not isinstance(config["sub_idx"], int) or config["sub_idx"] < 1:
            raise ValueError("sub_idx must be a positive integer.")
        sampled = full[::config["sub_idx"]]
        data, boundaries = prepare_data(sampled, config["device"])
        diagnostics = {}
        diagnostic_args = {key: config[key] for key in ("eta", "beta", "a", "b")}
        diagnostics["full"] = reflection_diagnostics(full, reflected, **diagnostic_args)
        for split, start, stop in zip(("train", "val", "test"), boundaries, boundaries[1:]):
            diagnostics[split] = reflection_diagnostics(
                full, reflected, **diagnostic_args,
                start=start * config["sub_idx"], stop=stop * config["sub_idx"])

        torch.manual_seed(config["model_seed"])
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config["model_seed"])
        model = RNN(m=config["m"]).to(config["device"])
        train_args = {key: config[key] for key in (
            "lr", "max_epochs", "val_every", "patience", "min_delta", "chunk_size")}
        metrics, histories = train_model(model, data, **train_args, verbose=verbose)
        evaluation, predictions = evaluate_model(model, data, config["chunk_size"])
        metrics.update(evaluation)
        metrics.update(data_id=data_id, split_pair_boundaries=list(boundaries),
                       reflection_diagnostics=diagnostics,
                       parameter_count=sum(p.numel() for p in model.parameters()),
                       device_name=(torch.cuda.get_device_name(torch.device(config["device"]))
                                    if torch.device(config["device"]).type == "cuda" else "cpu"))
        _save_npz(run_dir / "arrays.npz", **histories, **predictions)
        temporary = run_dir / "model.pt.tmp"
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, temporary)
        os.replace(temporary, run_dir / "model.pt")
        save_json(run_dir / "metrics.json", metrics)
        save_json(marker, {"status": "completed", "run_id": run_id, "data_id": data_id})
        try:
            load_run(run_dir)
        except Exception:
            marker.unlink()
            raise
        print(f"DONE {name}: test MSE={metrics['test_mse']:.7g}, "
              f"epochs={metrics['epochs_executed']}, {metrics['stopping_reason']}", flush=True)
        ensure_run_plots(run_dir)
        return run_dir
    except Exception:
        save_json(run_dir / "failure.json", {"status": "failed", "traceback": traceback.format_exc()})
        raise


def add_arguments(parser, include_grid=True):
    for key, default in DEFAULTS.items():
        if not include_grid and key in ("m", "T", "beta", "seed"):
            continue
        kind = str if key == "device" else int if key == "model_seed" or isinstance(default, int) else float
        parser.add_argument("--" + key.replace("_", "-"), dest=key, type=kind, default=default)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--quiet", action="store_true", help="Suppress epoch progress.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    args = vars(parser.parse_args())
    results, quiet = args.pop("results"), args.pop("quiet")
    run_experiment(args, results, verbose=not quiet)


if __name__ == "__main__":
    main()
