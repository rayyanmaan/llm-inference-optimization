"""Tests for random search: budget use, staying in the box, sampling without repeats."""

import numpy as np

from cs164opt.evaluator import Evaluator
from cs164opt.problems import ROSENBROCK, make_kkt_problem
from cs164opt.random_search import random_search


def test_continuous_uses_budget_and_stays_in_box():
    ev = Evaluator(ROSENBROCK, budget=50)
    random_search(ev, rng=np.random.default_rng(0))
    pts = np.array([e.x for e in ev.history])
    assert len(pts) == 50
    assert np.all(pts >= ROSENBROCK.bounds[:, 0]) and np.all(pts <= ROSENBROCK.bounds[:, 1])


def test_discrete_samples_without_replacement():
    grid = np.array([[a, b] for a in range(6) for b in range(6)], dtype=float) / 5
    ev = Evaluator(make_kkt_problem(0.8), budget=20)
    random_search(ev, rng=np.random.default_rng(1), candidates=grid)
    assert len({tuple(e.x) for e in ev.history}) == 20


def test_discrete_hit_rate_matches_budget_over_grid_size():
    """P(best grid point is measured) = B / N: an exact analytic baseline."""
    grid = np.arange(12, dtype=float)[:, None] * np.ones((1, 2)) / 11  # 12 points on a diagonal
    target = grid[7]
    hits = 0
    for seed in range(3000):
        ev = Evaluator(make_kkt_problem(0.8), budget=3)
        random_search(ev, rng=np.random.default_rng(seed), candidates=grid)
        hits += any(np.allclose(e.x, target) for e in ev.history)
    assert abs(hits / 3000 - 3 / 12) < 0.03
