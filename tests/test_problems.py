"""Checks that every benchmark's analytic claims actually hold numerically."""

import numpy as np
import pytest
from scipy.optimize import NonlinearConstraint, minimize

from cs164opt.evaluator import BudgetExhausted, Evaluator
from cs164opt.problems import (
    KKT_SWITCH_TAU,
    RASTRIGIN,
    ROSENBROCK,
    kkt_analytic_solution,
    kkt_constraint_jacobian,
    kkt_constraints,
    kkt_objective,
    kkt_objective_gradient,
    make_kkt_problem,
    rastrigin,
    rastrigin_gradient,
    rosenbrock,
    rosenbrock_gradient,
    rosenbrock_hessian,
)


def finite_difference_gradient(f, x, h=1e-6):
    """Central finite-difference gradient, used to check analytic gradients."""
    x = np.asarray(x, dtype=float)
    grad = np.zeros_like(x)
    for i in range(x.size):
        e = np.zeros_like(x)
        e[i] = h
        grad[i] = (f(x + e) - f(x - e)) / (2 * h)
    return grad


# --- Rosenbrock ------------------------------------------------------------

def test_rosenbrock_optimum():
    assert rosenbrock(np.array([1.0, 1.0])) == 0.0
    assert np.allclose(rosenbrock_gradient(np.array([1.0, 1.0])), 0.0)
    rng = np.random.default_rng(0)
    for x in rng.uniform([-2, -1], [2, 3], size=(200, 2)):
        assert rosenbrock(x) >= 0.0


def test_rosenbrock_gradient_and_hessian_match_finite_differences():
    rng = np.random.default_rng(1)
    for x in rng.uniform([-2, -1], [2, 3], size=(20, 2)):
        assert np.allclose(rosenbrock_gradient(x), finite_difference_gradient(rosenbrock, x), rtol=1e-5, atol=1e-4)
        fd_hess = np.array([finite_difference_gradient(lambda z: rosenbrock_gradient(z)[i], x) for i in range(2)])
        assert np.allclose(rosenbrock_hessian(x), fd_hess, rtol=1e-5, atol=1e-3)


def test_rosenbrock_hessian_at_optimum_is_positive_definite_and_ill_conditioned():
    H = rosenbrock_hessian(np.array([1.0, 1.0]))
    assert np.allclose(H, [[802, -400], [-400, 200]])
    eig = np.linalg.eigvalsh(H)
    assert np.all(eig > 0)  # strict local (here global) minimum
    assert eig[1] / eig[0] == pytest.approx(2508, rel=1e-3)


# --- Rastrigin -------------------------------------------------------------

def test_rastrigin_optimum_and_gradient():
    assert rastrigin(np.zeros(2)) == 0.0
    rng = np.random.default_rng(2)
    for x in rng.uniform(-5.12, 5.12, size=(20, 2)):
        assert rastrigin(x) >= 0.0
        assert np.allclose(rastrigin_gradient(x), finite_difference_gradient(rastrigin, x), rtol=1e-5, atol=1e-4)


def test_rastrigin_has_local_minimum_near_integer_point():
    # Start a local gradient method next to (1, 1): it should stop at a local
    # minimum near (1, 1), not at the global minimum (0, 0).
    res = minimize(rastrigin, np.array([1.1, 0.9]), jac=rastrigin_gradient, method="BFGS")
    assert np.allclose(res.x, [0.995, 0.995], atol=0.01)
    assert res.fun > 1.0


def test_benchmark_metadata():
    assert ROSENBROCK.f_opt == rosenbrock(ROSENBROCK.x_opt)
    assert RASTRIGIN.f_opt == rastrigin(RASTRIGIN.x_opt)


# --- Constrained KKT benchmark ------------------------------------------------

TAUS = [0.3, 0.6, 0.8, KKT_SWITCH_TAU, 0.95, 1.0]


@pytest.mark.parametrize("tau", TAUS)
def test_kkt_conditions_hold(tau):
    sol = kkt_analytic_solution(tau)
    g = kkt_constraints(sol.x, tau)
    lam = sol.multipliers
    # 1. stationarity: grad f + sum lambda_i grad g_i = 0
    stationarity = kkt_objective_gradient(sol.x) + kkt_constraint_jacobian(sol.x).T @ lam
    assert np.allclose(stationarity, 0.0, atol=1e-12)
    # 2. primal feasibility
    assert np.all(g <= 1e-12)
    # 3. dual feasibility
    assert np.all(lam >= -1e-12)
    # 4. complementary slackness
    assert np.allclose(lam * g, 0.0, atol=1e-12)


def test_kkt_reference_values():
    s = kkt_analytic_solution(0.8)
    assert np.allclose(s.x, [0.8, 0.6]) and np.allclose(s.multipliers, [2 / 3, 4 / 3]) and s.f == pytest.approx(1.6)
    s = kkt_analytic_solution(0.6)
    assert np.allclose(s.x, [0.6, 0.8]) and np.allclose(s.multipliers, [0.25, 2.5]) and s.f == pytest.approx(2.0)
    s = kkt_analytic_solution(1.0)
    assert s.active == (True, False) and s.f == pytest.approx(6 - 2 * np.sqrt(5))


@pytest.mark.parametrize("tau", TAUS)
def test_kkt_point_matches_scipy_slsqp(tau):
    """An independent active-set solver (SLSQP) must find the same x* to high precision."""
    cons = [{"type": "ineq", "fun": lambda x: -kkt_constraints(x, tau), "jac": lambda x: -kkt_constraint_jacobian(x)}]
    res = minimize(kkt_objective, x0=np.zeros(2), jac=kkt_objective_gradient,
                   method="SLSQP", constraints=cons, options={"ftol": 1e-14})
    assert np.allclose(res.x, kkt_analytic_solution(tau).x, atol=1e-8)


@pytest.mark.parametrize("tau", TAUS)
def test_kkt_multipliers_match_scipy_trust_constr(tau):
    """trust-constr is an interior-point (barrier) method that also reports multipliers.

    It stops with a small positive barrier parameter, so it is only accurate to
    ~1e-4 in x. It is least accurate at tau = 2/sqrt5, where g2 is active but
    lambda2 = 0 (no strict complementarity), a known slow case for
    interior-point methods. Tolerances reflect that.
    """
    con = NonlinearConstraint(lambda x: kkt_constraints(x, tau), -np.inf, 0.0, jac=kkt_constraint_jacobian)
    res = minimize(kkt_objective, x0=np.zeros(2), jac=kkt_objective_gradient,
                   method="trust-constr", constraints=[con],
                   options={"gtol": 1e-12, "xtol": 1e-14, "maxiter": 5000})
    sol = kkt_analytic_solution(tau)
    degenerate = np.isclose(tau, KKT_SWITCH_TAU)
    assert np.allclose(res.x, sol.x, atol=5e-4 if degenerate else 1e-5)
    assert np.allclose(np.abs(res.v[0]), sol.multipliers, atol=5e-3 if degenerate else 1e-4)


@pytest.mark.parametrize("tau", [0.3, 0.6, 0.8, 0.95])
def test_envelope_theorem_multiplier_is_shadow_price(tau):
    h = 1e-6
    dfdtau = (kkt_analytic_solution(tau + h).f - kkt_analytic_solution(tau - h).f) / (2 * h)
    assert dfdtau == pytest.approx(-kkt_analytic_solution(tau).multipliers[1], abs=1e-5)


def test_kkt_problem_box_contains_unconstrained_minimizer():
    p = make_kkt_problem(0.8)
    assert np.all((p.bounds[:, 0] <= [2, 1]) & ([2, 1] <= p.bounds[:, 1]))


# --- Evaluator ------------------------------------------------------------------

def test_evaluator_counts_and_stops_at_budget():
    ev = Evaluator(make_kkt_problem(0.8), budget=3)
    ev(np.array([0.0, 0.0]))
    ev(np.array([2.0, 1.0]))  # infeasible point still costs budget
    ev(np.array([0.5, 0.5]))
    with pytest.raises(BudgetExhausted):
        ev(np.array([0.1, 0.1]))
    assert ev.n_evals == 3
    assert ev.best_feasible().x.tolist() == [0.5, 0.5]
    curve = ev.best_so_far_curve()
    assert curve[1] == curve[0] and curve[2] < curve[1]


def test_evaluator_memoizes_snapped_points():
    ev = Evaluator(ROSENBROCK, budget=2, snap=np.round)
    ev(np.array([0.9, 1.1]))
    ev(np.array([1.1, 0.9]))  # snaps to the same (1, 1): free
    assert ev.n_evals == 1
