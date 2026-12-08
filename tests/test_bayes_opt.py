"""Tests for constrained Bayesian optimization: acquisition formulas and end-to-end behaviour."""

import numpy as np
import pytest
from scipy.stats import norm

from cs164opt.bayes_opt import bayesian_optimization, expected_improvement, probability_of_feasibility
from cs164opt.evaluator import Evaluator
from cs164opt.problems import Problem, make_kkt_problem


# --- acquisition formulas ----------------------------------------------------------

def test_expected_improvement_matches_monte_carlo():
    rng = np.random.default_rng(0)
    for mu, sigma, f_best in [(0.0, 1.0, 0.5), (2.0, 0.5, 1.0), (-1.0, 2.0, 0.0)]:
        samples = rng.normal(mu, sigma, 400_000)
        mc = np.mean(np.maximum(f_best - samples, 0.0))
        assert expected_improvement(np.array([mu]), np.array([sigma]), f_best)[0] == pytest.approx(mc, rel=1e-2)


def test_expected_improvement_without_uncertainty_is_plain_improvement():
    ei = expected_improvement(np.array([0.3, 2.0]), np.array([0.0, 0.0]), f_best=1.0)
    assert np.allclose(ei, [0.7, 0.0], atol=1e-9)


def test_probability_of_feasibility_is_product_of_normal_cdfs():
    pof = probability_of_feasibility([np.array([0.0]), np.array([-1.0])], [np.array([1.0]), np.array([0.5])])
    assert pof[0] == pytest.approx(0.5 * norm.cdf(2.0))


# --- the loop --------------------------------------------------------------------

def test_converges_on_convex_quadratic_with_few_evaluations():
    target = np.array([0.3, -0.7])
    quad = Problem("quad", lambda x: float(np.sum((x - target) ** 2)), np.array([[-2.0, 2.0], [-2.0, 2.0]]))
    res = bayesian_optimization(Evaluator(quad, budget=20), rng=np.random.default_rng(0))
    assert res.best.f < 1e-3


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_constrained_kkt_problem(seed):
    problem = make_kkt_problem(0.8)
    res = bayesian_optimization(Evaluator(problem, budget=30), rng=np.random.default_rng(seed))
    assert res.best.feasible
    assert res.best.f - problem.f_opt < 0.02


def test_searches_for_feasible_region_first():
    """Tiny feasible disk: the Sobol design is almost surely infeasible, so BO must
    first maximize probability of feasibility, then switch to cEI."""
    small_disk = Problem(
        "small_disk", objective=lambda x: float(x[0] + x[1]),
        constraints=lambda x: np.array([(x[0] - 2) ** 2 + (x[1] - 2) ** 2 - 0.05]),
        bounds=np.array([[-3.0, 3.0], [-3.0, 3.0]]),
    )
    res = bayesian_optimization(Evaluator(small_disk, budget=30), rng=np.random.default_rng(0))
    phases = [s.phase for s in res.steps]
    assert "find_feasible" in phases and "cEI" in phases
    assert phases.index("find_feasible") < phases.index("cEI")
    assert res.best.feasible


def test_discrete_candidates_are_respected_and_never_repeated():
    grid = np.array([[a, b] for a in np.linspace(-1.5, 2.5, 7) for b in np.linspace(-1.5, 2.5, 7)])
    ev = Evaluator(make_kkt_problem(0.8), budget=20)
    bayesian_optimization(ev, rng=np.random.default_rng(0), candidates=grid)
    pts = np.array([e.x for e in ev.history])
    assert len(pts) == 20
    assert len({tuple(p) for p in pts}) == 20
    assert all(any(np.allclose(p, g) for g in grid) for p in pts)


def test_stops_cleanly_when_every_candidate_is_measured():
    grid = np.array([[a, b] for a in (-1.0, 0.0, 1.0) for b in (-1.0, 0.0, 1.0)])
    ev = Evaluator(make_kkt_problem(0.8), budget=50)
    res = bayesian_optimization(ev, rng=np.random.default_rng(0), candidates=grid)
    assert res.n_evals == 9


def test_deterministic_and_records_one_step_per_evaluation():
    a = bayesian_optimization(Evaluator(make_kkt_problem(0.6), budget=12), rng=np.random.default_rng(7))
    b = bayesian_optimization(Evaluator(make_kkt_problem(0.6), budget=12), rng=np.random.default_rng(7))
    assert np.array_equal(a.best.x, b.best.x)
    assert len(a.steps) == a.n_evals == 12
    assert all(np.isfinite(s.pred_f_std) for s in a.steps if s.phase == "cEI")
