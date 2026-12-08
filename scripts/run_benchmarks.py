"""Stage 5: run every method on every benchmark problem over many seeds.

Writes (never overwrites an existing run directory):
  data/processed/benchmarks/<run_id>/evals.csv     one row per evaluation
  data/processed/benchmarks/<run_id>/metadata.json config, versions, timing

Usage: uv run python scripts/run_benchmarks.py [--seeds N] [--budget B]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one BLAS thread per worker process

import numpy as np
import pandas as pd
import scipy
import sklearn
import yaml

from cs164opt.bayes_opt import bayesian_optimization
from cs164opt.differential_evolution import differential_evolution
from cs164opt.evaluator import Evaluator
from cs164opt.nelder_mead import nelder_mead
from cs164opt.problems import KKT_SWITCH_TAU, RASTRIGIN, ROSENBROCK, make_kkt_problem
from cs164opt.random_search import random_search

ROOT = Path(__file__).resolve().parents[1]


def get_problem(name: str):
    """Benchmark problem object from its name."""
    if name == "rosenbrock":
        return ROSENBROCK
    if name == "rastrigin":
        return RASTRIGIN
    tau = KKT_SWITCH_TAU if name == "kkt_switch" else float(name.split("_")[1])
    return make_kkt_problem(tau)


def run_one(job: tuple) -> list[dict]:
    """Run one (problem, method, seed) job and return its evaluation trace."""
    problem_name, method, params, seed, budget = job
    problem = get_problem(problem_name)
    # Same seed stream for every method on a given (problem, seed): common random numbers.
    rng = np.random.default_rng([seed, zlib.crc32(problem_name.encode())])
    ev = Evaluator(problem, budget=budget)
    t0 = time.perf_counter()
    if method.startswith("nm"):
        x0 = rng.uniform(problem.bounds[:, 0], problem.bounds[:, 1])
        nelder_mead(ev, x0=x0, rng=rng, restart=params["restart"], step_fraction=params["step_fraction"])
    elif method == "de":
        differential_evolution(ev, rng=rng, pop_size=params["pop_size"], F=params["F"], CR=params["CR"])
    elif method == "cbo":
        transform = np.log1p if problem_name in params["log_transform_for"] else None
        bayesian_optimization(ev, rng=rng, n_initial=params["n_initial"], objective_transform=transform)
    elif method == "random":
        random_search(ev, rng=rng)
    seconds = time.perf_counter() - t0

    rows, best = [], np.inf
    for e in ev.history:
        if e.feasible and e.f < best:
            best = e.f
        rows.append({
            "problem": problem_name, "method": method, "seed": seed, "eval": e.index,
            "x1": e.x[0], "x2": e.x[1], "f": e.f, "violation": e.violation, "feasible": e.feasible,
            "best_feasible_f": best if np.isfinite(best) else np.nan,
            "gap": (best - problem.f_opt) if np.isfinite(best) else np.nan,
            "run_seconds": seconds,
        })
    return rows


def main() -> None:
    """Run every benchmark job in parallel and save the traces."""
    cfg = yaml.safe_load((ROOT / "configs" / "benchmarks.yaml").read_text())
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=cfg["n_seeds"])
    ap.add_argument("--budget", type=int, default=cfg["max_budget"])
    args = ap.parse_args()

    jobs = [(p, m, params, s, args.budget)
            for p in cfg["problems"] for m, params in cfg["methods"].items() for s in range(args.seeds)]
    jobs.sort(key=lambda j: j[1] != "cbo")  # start the slow BO jobs first

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "data" / "processed" / "benchmarks" / run_id
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor() as pool:
        for i, r in enumerate(pool.map(run_one, jobs, chunksize=1), 1):
            rows.extend(r)
            if i % 100 == 0:
                print(f"{i}/{len(jobs)} runs done ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(out / "evals.csv", index=False)
    (out / "metadata.json").write_text(json.dumps({
        "run_id": run_id, "config": cfg, "seeds": args.seeds, "budget": args.budget,
        "n_runs": len(jobs), "wall_seconds": round(time.time() - t0, 1),
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "sklearn": sklearn.__version__, "machine": platform.machine(),
    }, indent=2))
    print(f"saved {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
