"""Nelder-Mead simplex method, implemented from scratch.

Idea: keep a simplex of d+1 points (a triangle in 2D). Each iteration tries to
replace the WORST vertex by moving it through the centroid of the others:

    reflect   x_r  = c + alpha (c - x_worst)          try the mirror image
    expand    x_e  = c + gamma (x_r - c)              reflection was great: go further
    contract  x_oc = c + rho (x_r - c)  (outside)     reflection was mediocre
              x_ic = c - rho (c - x_worst) (inside)   reflection was worse than everything
    shrink    x_i  = x_best + sigma (x_i - x_best)    nothing worked: shrink toward best

Standard coefficients alpha=1, gamma=2, rho=0.5, sigma=0.5 (Nelder & Mead, 1965;
the decision logic follows Lagarias et al., 1998, which is also what SciPy uses,
so our iterates can be checked against SciPy step by step).

Key property used in this project: every decision is a COMPARISON between
vertices. Nelder-Mead never uses the size of an improvement, so it is invariant
to monotone transformations of f, and it can handle constraints by swapping
the comparison for Deb's feasibility rules (see constraints.py).

Restarts: plain NM is a local method that stops once its simplex collapses.
To use the whole evaluation budget fairly, we restart from a uniformly random
point in the box until the budget is spent, and return the best point seen.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .constraints import deb_key
from .evaluator import BudgetExhausted, Evaluation, Evaluator

Array = np.ndarray

ALPHA, GAMMA, RHO, SIGMA = 1.0, 2.0, 0.5, 0.5


@dataclass
class NelderMeadResult:
    """Result of a Nelder-Mead run with restarts."""
    best: Optional[Evaluation]  # best point under Deb's rules over all restarts
    n_evals: int
    n_restarts: int
    step_counts: dict = field(default_factory=dict)  # how often each operation was used


def nelder_mead(
    evaluator: Evaluator,
    x0: Optional[Array] = None,
    rng: Optional[np.random.Generator] = None,
    step_fraction: float = 0.1,
    xtol: float = 1e-8,
    ftol: float = 1e-10,
    restart: bool = True,
) -> NelderMeadResult:
    """Minimize evaluator.problem under Deb's rules until the budget is used up.

    x0:            first starting point (random in the box if None).
    step_fraction: initial simplex edge as a fraction of each box side. For
                   discrete problems choose it >= one grid cell.
    xtol, ftol:    convergence tests that trigger a restart: simplex diameter
                   (relative to the box) and spread of vertex keys.
    """
    rng = rng if rng is not None else np.random.default_rng()
    lower, upper = evaluator.problem.bounds[:, 0], evaluator.problem.bounds[:, 1]
    width = upper - lower  # side lengths of the search box
    # counts of each simplex operation, used to explain behaviour in the report
    counts = {"reflect": 0, "expand": 0, "contract_outside": 0, "contract_inside": 0, "shrink": 0}
    n_restarts = 0

    def evaluate(x: Array) -> tuple[Array, Evaluation]:
        # Keep the simplex inside the box; the evaluator may additionally snap
        # to a grid, but the simplex keeps the continuous coordinates.
        """Clip x into the box, evaluate it, and return both."""
        x = np.clip(x, lower, upper)
        return x, evaluator(x)

    start = x0 if x0 is not None else rng.uniform(lower, upper)
    try:
        while True:  # one pass of this loop = one Nelder-Mead run (restarts repeat it)
            # --- initial simplex: x0 plus one step along each coordinate axis ---
            points, evals = [], []
            for i in range(-1, evaluator.problem.dim):
                x = np.array(start, dtype=float)
                if i >= 0:
                    step = step_fraction * width[i]
                    x[i] = x[i] + step if x[i] + step <= upper[i] else x[i] - step
                x, e = evaluate(x)
                points.append(x)
                evals.append(e)

            while True:  # one pass = one Nelder-Mead iteration
                # sort vertices from best to worst under Deb's rules
                order = sorted(range(len(points)), key=lambda k: deb_key(evals[k]))
                points = [points[k] for k in order]
                evals = [evals[k] for k in order]
                best, second_worst, worst = evals[0], evals[-2], evals[-1]

                if _converged(points, evals, width, xtol, ftol):
                    break

                # centroid of every vertex except the worst one
                centroid = np.mean(points[:-1], axis=0)
                # reflection: mirror the worst vertex through the centroid
                x_r, e_r = evaluate(centroid + ALPHA * (centroid - points[-1]))

                # case 1: reflected point beats the best vertex -> also try expanding
                if deb_key(e_r) < deb_key(best):
                    x_e, e_e = evaluate(centroid + GAMMA * (x_r - centroid))
                    if deb_key(e_e) < deb_key(e_r):
                        points[-1], evals[-1] = x_e, e_e
                        counts["expand"] += 1
                    else:
                        points[-1], evals[-1] = x_r, e_r
                        counts["reflect"] += 1
                    continue

                # case 2: reflected point is better than the second-worst -> accept it
                if deb_key(e_r) < deb_key(second_worst):
                    points[-1], evals[-1] = x_r, e_r
                    counts["reflect"] += 1
                    continue

                # case 3: reflected point only beats the worst -> contract outside,
                # i.e. halfway between the centroid and the reflected point
                if deb_key(e_r) < deb_key(worst):
                    x_c, e_c = evaluate(centroid + RHO * (x_r - centroid))
                    if not deb_key(e_r) < deb_key(e_c):  # e_c at least as good as e_r
                        points[-1], evals[-1] = x_c, e_c
                        counts["contract_outside"] += 1
                        continue
                # case 4: reflected point is no better than the worst -> contract inside,
                # i.e. halfway between the centroid and the worst vertex
                else:
                    x_c, e_c = evaluate(centroid - RHO * (centroid - points[-1]))
                    if deb_key(e_c) < deb_key(worst):
                        points[-1], evals[-1] = x_c, e_c
                        counts["contract_inside"] += 1
                        continue

                # Shrink every vertex halfway toward the best one.
                counts["shrink"] += 1
                for k in range(1, len(points)):
                    points[k], evals[k] = evaluate(points[0] + SIGMA * (points[k] - points[0]))

            # the simplex has collapsed: restart from a random point if allowed
            if not restart:
                break
            n_restarts += 1
            start = rng.uniform(lower, upper)
    except BudgetExhausted:
        pass  # normal way to stop: the evaluator refuses evaluations beyond the budget

    return NelderMeadResult(
        best=_best_overall(evaluator), n_evals=evaluator.n_evals,
        n_restarts=n_restarts, step_counts=counts,
    )


def _converged(points, evals, width, xtol, ftol) -> bool:
    """Stop when the simplex is tiny relative to the box AND vertex keys agree."""
    pts = np.array(points)
    diameter = np.max(np.abs(pts[1:] - pts[0]) / width)
    keys = [deb_key(e) for e in evals]
    if len({k[0] for k in keys}) > 1:  # mix of feasible and infeasible: keep going
        return False
    spread = max(k[1] for k in keys) - min(k[1] for k in keys)
    return diameter <= xtol and spread <= ftol


def _best_overall(evaluator: Evaluator) -> Optional[Evaluation]:
    """Best point over the whole run (all restarts) under Deb's rules."""
    if not evaluator.history:
        return None
    return min(evaluator.history, key=deb_key)
