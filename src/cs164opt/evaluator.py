"""The single gateway through which every optimizer touches a problem.

Equal-budget comparison depends on every method being charged the same way, so
counting happens here rather than inside each algorithm:

* every evaluation (objective + constraints at one point) costs 1 unit of budget,
  including initial designs and infeasible points;
* points are clipped into the box before evaluation;
* when `snap` is given (discrete problems such as the serving grid), the point is
  first snapped to the grid and repeat queries are memoized and free, as a
  sensible tuner would not re-measure a configuration it already has. A cap on
  total proposals prevents an optimizer from looping forever on cached points.
* every evaluation is recorded so convergence curves can be rebuilt afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from .problems import Problem

Array = np.ndarray


class BudgetExhausted(Exception):
    """Raised when an optimizer asks for an evaluation beyond its budget."""


@dataclass
class Evaluation:
    """One charged evaluation: where it was taken and what was measured."""
    index: int          # 1-based evaluation count at which this point was charged
    x: Array            # point actually evaluated (after clipping / snapping)
    f: float
    g: Array            # constraint values (empty for unconstrained problems)
    violation: float    # sum of positive constraint parts; 0 means feasible

    @property
    def feasible(self) -> bool:
        """Feasible means every constraint g_i(x) <= 0, i.e. zero total violation."""
        return self.violation <= 0.0


@dataclass
class Evaluator:
    """Wraps a Problem: charges the budget, clips/snaps points, memoizes grid repeats, logs history."""
    problem: Problem
    budget: int
    snap: Optional[Callable[[Array], Array]] = None
    max_proposals: Optional[int] = None  # only relevant when snap is used
    history: list = field(default_factory=list)
    n_proposals: int = 0
    _cache: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Default proposal cap: 20 proposals per unit of budget."""
        if self.max_proposals is None:
            self.max_proposals = 20 * self.budget

    @property
    def n_evals(self) -> int:
        """Number of evaluations charged so far."""
        return len(self.history)

    @property
    def remaining(self) -> int:
        """Evaluations still available in the budget."""
        return self.budget - self.n_evals

    def __call__(self, x: Array) -> Evaluation:
        # every proposal is counted, even a free cached one, so no optimizer can loop forever
        """Evaluate the problem at x and charge one unit of budget (repeats on a grid are free)."""
        self.n_proposals += 1
        if self.n_proposals > self.max_proposals:
            raise BudgetExhausted("proposal cap reached")
        # keep the point inside the box
        x = np.clip(np.asarray(x, dtype=float), self.problem.bounds[:, 0], self.problem.bounds[:, 1])
        # discrete problems: move to the nearest grid point; a repeat costs nothing
        if self.snap is not None:
            x = np.asarray(self.snap(x), dtype=float)
            key = tuple(np.round(x, 12))
            if key in self._cache:
                return self._cache[key]
        if self.n_evals >= self.budget:
            raise BudgetExhausted("evaluation budget used up")

        # the actual (possibly expensive) black-box call
        f = float(self.problem.objective(x))
        if self.problem.constraints is not None:
            g = np.asarray(self.problem.constraints(x), dtype=float)
        else:
            g = np.zeros(0)
        # total violation = sum of the positive parts of the constraint values
        violation = float(np.sum(np.maximum(g, 0.0)))
        record = Evaluation(index=self.n_evals + 1, x=x.copy(), f=f, g=g, violation=violation)
        self.history.append(record)
        if self.snap is not None:
            self._cache[key] = record
        return record

    def best_feasible(self) -> Optional[Evaluation]:
        """Lowest objective among feasible evaluations, or None if none is feasible."""
        feasible = [e for e in self.history if e.feasible]
        return min(feasible, key=lambda e: e.f) if feasible else None

    def best_so_far_curve(self) -> Array:
        """Best feasible objective after each evaluation (NaN until a feasible point is found)."""
        curve = np.full(self.n_evals, np.nan)
        best = np.inf
        for i, e in enumerate(self.history):
            if e.feasible and e.f < best:
                best = e.f
            curve[i] = best if np.isfinite(best) else np.nan
        return curve
