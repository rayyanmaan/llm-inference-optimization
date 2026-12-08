"""Stage 5b: can the constraint price lambda2 be recovered from black-box solutions?

For P(tau) the envelope theorem gives d f*/d tau = -lambda2(tau). Here we solve
P(tau) with each black-box method over a sweep of tau values (same seeds at
every tau = paired comparisons), then estimate lambda2 by central finite
differences of the numerically found optimal values:

    lambda2_hat(tau_k) = -( f_hat(tau_{k+1}) - f_hat(tau_{k-1}) ) / (tau_{k+1} - tau_{k-1})

Two separate error sources are reported:
  * finite-difference bias: exact f* differenced at the same tau spacing vs. the
    exact lambda2 (purely analytic; independent of the optimizer);
  * optimizer error: the numerical estimate vs. the exact finite difference.

Writes a NEW directory data/processed/kkt_sweep/<run_id>/ (never overwrites):
  runs.csv   one row per (method, tau, seed, budget checkpoint): best feasible point
  metadata.json
"""

from __future__ import annotations

import json
import os
import platform
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import scipy
import sklearn

from cs164opt.bayes_opt import bayesian_optimization
from cs164opt.constraints import deb_key
from cs164opt.differential_evolution import differential_evolution
from cs164opt.evaluator import Evaluator
from cs164opt.nelder_mead import nelder_mead
from cs164opt.problems import KKT_SWITCH_TAU, make_kkt_problem
from cs164opt.random_search import random_search

ROOT = Path(__file__).resolve().parents[1]
TAUS = [round(t, 2) for t in np.arange(0.40, 0.851, 0.05)] + [KKT_SWITCH_TAU, 0.90, 0.95, 1.00]
METHODS = ["cbo", "nm", "de", "random"]  # NM: same settings as Stage 5 (restarts never triggered there)
N_SEEDS = 30
BUDGET = 100
CHECKPOINTS = [20, 50, 100]


def run_one(job):
    """Solve P(tau) once with one method and seed; return the best value found."""
    method, tau, seed = job
    problem = make_kkt_problem(tau)
    # Seed depends on (seed, method) but NOT on tau: paired runs across the sweep.
    rng = np.random.default_rng([seed, zlib.crc32(method.encode())])
    ev = Evaluator(problem, budget=BUDGET)
    if method == "nm":
        nelder_mead(ev, x0=rng.uniform(problem.bounds[:, 0], problem.bounds[:, 1]), rng=rng)
    elif method == "cbo":
        bayesian_optimization(ev, rng=rng, n_initial=5)
    elif method == "de":
        differential_evolution(ev, rng=rng, pop_size=10, F=0.8, CR=0.9)
    else:
        random_search(ev, rng=rng)
    rows = []
    for b in CHECKPOINTS:
        feasible = [e for e in ev.history[:b] if e.feasible]
        best = min(feasible, key=deb_key) if feasible else None
        rows.append({
            "method": method, "tau": tau, "seed": seed, "budget": b,
            "f_hat": best.f if best else np.nan,
            "x1": best.x[0] if best else np.nan, "x2": best.x[1] if best else np.nan,
            "source": "numerical_black_box",  # value of f at a point the method actually evaluated
        })
    return rows


def main() -> None:
    """Re-solve P(tau) over the tau grid for every method and seed, saving results."""
    jobs = [(m, t, s) for m in METHODS for t in TAUS for s in range(N_SEEDS)]
    jobs.sort(key=lambda j: j[0] != "cbo")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "data" / "processed" / "kkt_sweep" / run_id
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor() as pool:
        for r in pool.map(run_one, jobs, chunksize=1):
            rows.extend(r)
    pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
    (out / "metadata.json").write_text(json.dumps({
        "run_id": run_id, "taus": TAUS, "methods": METHODS, "n_seeds": N_SEEDS, "budget": BUDGET,
        "checkpoints": CHECKPOINTS, "seeding": "rng([seed, crc32(method)]), identical across tau (paired)",
        "settings": {"nm": "step_fraction 0.1, restart on, xtol 1e-8", "cbo": "n_initial 5",
                     "de": "NP 10, F 0.8, CR 0.9", "random": "uniform in box"},
        "wall_seconds": round(time.time() - t0, 1), "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
    }, indent=2))
    print(f"saved {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
