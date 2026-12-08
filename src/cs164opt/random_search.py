"""Random search: the baseline every method must beat at the same budget.

Continuous problems: points drawn uniformly from the box.
Discrete problems: candidates drawn uniformly WITHOUT replacement, so no budget
is wasted on repeats (on a grid of N points with budget B, the chance of
measuring the single best point is exactly B / N).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .constraints import deb_key
from .evaluator import BudgetExhausted, Evaluation, Evaluator

Array = np.ndarray


@dataclass
class RandomSearchResult:
    """Result of random search: best point under Deb's rules and evaluations used."""
    best: Optional[Evaluation]
    n_evals: int


def random_search(
    evaluator: Evaluator,
    rng: Optional[np.random.Generator] = None,
    candidates: Optional[Array] = None,
) -> RandomSearchResult:
    """Evaluate random points until the budget is used up; return the best under Deb's rules."""
    rng = rng if rng is not None else np.random.default_rng()
    lower, upper = evaluator.problem.bounds[:, 0], evaluator.problem.bounds[:, 1]
    try:
        if candidates is not None:
            # discrete: visit the grid points in a random order (no repeats)
            for k in rng.permutation(len(candidates)):
                evaluator(candidates[k])
        else:
            # continuous: draw uniformly from the box
            while True:
                evaluator(rng.uniform(lower, upper))
    except BudgetExhausted:
        pass  # budget used up
    best = min(evaluator.history, key=deb_key) if evaluator.history else None
    return RandomSearchResult(best=best, n_evals=evaluator.n_evals)
