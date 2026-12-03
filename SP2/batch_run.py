"""Run a configurable grid sequentially, resuming completed experiments."""

import argparse
import gc
from itertools import product

import torch

if __package__:
    from .experiment import add_arguments, run_experiment
else:
    from experiment import add_arguments, run_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser, include_grid=False)
    parser.add_argument("--m-values", nargs="+", type=int, default=[1, 2, 5, 10, 20, 50, 100])
    parser.add_argument("--T-values", nargs="+", type=int, default=[1000, 10000, 80000])
    parser.add_argument("--beta-values", nargs="+", type=float, default=[0.1, 1, 10])
    parser.add_argument("--seeds", nargs="+", type=int, default=[12, 42, 123])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, help="Run only the first N grid configurations.")
    args = vars(parser.parse_args())
    dimensions = [args.pop(key) for key in ("T_values", "beta_values", "seeds", "m_values")]
    results, quiet = args.pop("results"), args.pop("quiet")
    dry_run, limit = args.pop("dry_run"), args.pop("limit")
    if limit is not None and limit < 1:
        parser.error("--limit must be positive")
    grid = list(dict.fromkeys(product(*dimensions)))
    if limit is not None:
        grid = grid[:limit]
    print(f"Configurations: {len(grid)}. Results: {results}", flush=True)
    failed = 0
    for index, (T, beta, seed, m) in enumerate(grid, 1):
        print(f"[{index}/{len(grid)}] T={T} beta={beta} seed={seed} m={m}", flush=True)
        if dry_run:
            continue
        try:
            run_experiment({**args, "T": T, "beta": beta, "seed": seed, "m": m},
                           results, verbose=not quiet)
        except Exception as error:
            failed += 1
            print(f"FAILED: {type(error).__name__}: {error}", flush=True)
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if failed:
        raise SystemExit(f"Finished with {failed} failed run(s); see failure.json files.")


if __name__ == "__main__":
    main()
