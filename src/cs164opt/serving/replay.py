"""Run one optimizer on a ServingOracle and score it against ground truth.

Optimizer settings for the serving problem are fixed here BEFORE any hardware
data exists (they mirror the Stage 5 settings, adapted to the grid):
  * NM: initial step = 0.25 of each box side (about one grid level); restart when
    the simplex is smaller than 0.05 of the box (well below one grid cell).
  * DE: NP = 6 (smallest sensible population for a ~15-evaluation budget), F 0.8, CR 0.9.
  * cBO: 4-point Sobol design snapped to distinct grid points; GP noise term on;
    acquisition maximized exactly over unmeasured grid configurations.
  * Random: sampling without replacement from the grid.
The DE population and NM step are the only grid-specific choices; both are
disclosed in the report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..bayes_opt import bayesian_optimization
from ..differential_evolution import differential_evolution
from ..evaluator import Evaluator
from ..nelder_mead import nelder_mead
from ..random_search import random_search
from .oracle import ServingOracle

METHODS = ("cbo", "nm", "de", "random")


def run_method(method: str, oracle: ServingOracle, budget: int, seed: int) -> pd.DataFrame:
    """Run one method once (one seed) on the replayed serving problem and score every step."""
    rng = np.random.default_rng(seed)
    problem = oracle.problem()
    # snap = proposals are moved to the nearest measured configuration; repeats are free
    ev = Evaluator(problem, budget=budget, snap=oracle.snap)
    if method == "nm":
        x0 = rng.uniform(problem.bounds[:, 0], problem.bounds[:, 1])
        nelder_mead(ev, x0=x0, rng=rng, step_fraction=0.25, xtol=0.05, ftol=0.0)
    elif method == "de":
        differential_evolution(ev, rng=rng, pop_size=6, F=0.8, CR=0.9)
    elif method == "cbo":
        bayesian_optimization(ev, rng=rng, n_initial=4, candidates=oracle.points, noisy=True)
    elif method == "random":
        random_search(ev, rng=rng, candidates=oracle.points)
    else:
        raise ValueError(method)
    return score_history(ev, oracle, method, seed)


def score_history(ev: Evaluator, oracle: ServingOracle, method: str, seed: int) -> pd.DataFrame:
    """After each evaluation: the best OBSERVED feasible config so far, scored by its TRUE mean."""
    truth = oracle.truth().set_index(["max_num_seqs", "max_num_batched_tokens"])
    opt = oracle.optimum()
    t_star = float(opt.T_mean) if opt is not None else np.nan
    rows, best = [], None
    for e in ev.history:
        # the method's recommendation = best configuration that LOOKED feasible so far
        if e.feasible and (best is None or e.f < best.f):
            best = e
        s, b = oracle.config_of(e.x)
        rec = {"method": method, "seed": seed, "eval": e.index, "s": s, "b": b,
               "observed_T": -e.f * oracle.t_scale, "observed_feasible": e.feasible,
               "slo": oracle.slo.name, "data_source": oracle.source}
        # score the recommendation with the replicate MEANS (ground truth), not the noisy draw
        if best is not None:
            bs, bb = oracle.config_of(best.x)
            t = truth.loc[(bs, bb)]
            rec.update({"rec_s": bs, "rec_b": bb, "rec_true_T": t.T_mean, "rec_truly_feasible": bool(t.feasible),
                        "regret": t_star - t.T_mean if t.feasible else np.nan,
                        "rel_regret": (t_star - t.T_mean) / t_star if t.feasible else np.nan})
        rows.append(rec)
    return pd.DataFrame(rows)
