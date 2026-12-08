"""Tests for Nelder-Mead: Deb's rules, agreement with SciPy's iterates, constrained runs."""

import numpy as np
import pytest
from scipy.optimize import minimize

from cs164opt.constraints import deb_better, deb_key
from cs164opt.evaluator import Evaluation, Evaluator
from cs164opt.nelder_mead import nelder_mead
from cs164opt.problems import Problem, ROSENBROCK, make_kkt_problem, rosenbrock


# --- Deb's rules --------------------------------------------------------------

def _e(f, violation):
    """Minimal Evaluation with a given objective and violation, for testing Deb's rules."""
    return Evaluation(index=1, x=np.zeros(2), f=f, g=np.zeros(0), violation=violation)


def test_deb_rules():
    assert deb_better(_e(100.0, 0.0), _e(-100.0, 0.1))  # feasible beats infeasible
    assert deb_better(_e(1.0, 0.0), _e(2.0, 0.0))       # feasible: lower f wins
    assert deb_better(_e(9.0, 0.1), _e(-9.0, 0.2))      # infeasible: smaller violation wins
    assert not deb_better(_e(1.0, 0.0), _e(1.0, 0.0))
    assert deb_key(_e(3.0, 0.0)) == (0, 3.0)


# --- Nelder-Mead ----------------------------------------------------------------

WIDE_ROSENBROCK = Problem("rosenbrock_wide", rosenbrock, np.array([[-10.0, 10.0], [-10.0, 10.0]]))


def test_converges_on_convex_quadratic():
    target = np.array([0.3, -0.7])
    quad = Problem("quad", lambda x: float(np.sum((x - target) ** 2)), np.array([[-2.0, 2.0], [-2.0, 2.0]]))
    res = nelder_mead(Evaluator(quad, budget=300), x0=np.array([1.5, 1.5]), restart=False)
    assert np.allclose(res.best.x, target, atol=1e-5)


def test_matches_scipy_iterates_exactly():
    """Same initial simplex => our method must evaluate the same points as SciPy."""
    x0 = np.array([-1.2, 1.0])
    ev = Evaluator(WIDE_ROSENBROCK, budget=150)
    nelder_mead(ev, x0=x0, step_fraction=0.05, restart=False)
    ours = np.array([e.x for e in ev.history])

    simplex = np.array([x0, x0 + [0.05 * 20, 0], x0 + [0, 0.05 * 20]])
    scipy_points = []

    def recorded(x):
        """Objective wrapper that records every point SciPy evaluates."""
        scipy_points.append(np.array(x))
        return rosenbrock(x)

    minimize(recorded, x0, method="Nelder-Mead",
             options={"initial_simplex": simplex, "maxfev": 150, "xatol": 0, "fatol": 0})
    n = min(len(ours), len(scipy_points), 150)
    assert n >= 140
    assert np.allclose(ours[:n], np.array(scipy_points)[:n], atol=1e-12)


def test_solves_rosenbrock():
    res = nelder_mead(Evaluator(ROSENBROCK, budget=400), x0=np.array([-1.2, 1.0]), restart=False)
    assert res.best.f < 1e-8
    assert np.allclose(res.best.x, [1.0, 1.0], atol=1e-4)
    assert res.step_counts["shrink"] <= res.step_counts["reflect"]  # shrink should be rare


def test_uses_whole_budget_with_restarts():
    ev = Evaluator(ROSENBROCK, budget=1000)
    res = nelder_mead(ev, rng=np.random.default_rng(0))
    assert ev.n_evals == 1000
    assert res.n_restarts >= 1


def test_deterministic_given_seed():
    a = nelder_mead(Evaluator(ROSENBROCK, budget=300), rng=np.random.default_rng(5))
    b = nelder_mead(Evaluator(ROSENBROCK, budget=300), rng=np.random.default_rng(5))
    assert np.array_equal(a.best.x, b.best.x)


@pytest.mark.parametrize("tau", [0.6, 0.8, 1.0])
def test_constrained_kkt_problem_with_deb_rules(tau):
    problem = make_kkt_problem(tau)
    res = nelder_mead(Evaluator(problem, budget=500), x0=np.array([0.0, 0.0]), rng=np.random.default_rng(1))
    assert res.best.feasible
    assert res.best.f - problem.f_opt < 1e-3
