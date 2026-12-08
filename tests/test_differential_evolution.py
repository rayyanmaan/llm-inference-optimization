"""Tests for Differential Evolution: operators, constraint handling, and comparison with SciPy."""

import numpy as np
import pytest
from scipy.optimize import NonlinearConstraint
from scipy.optimize import differential_evolution as scipy_de

from cs164opt.differential_evolution import (
    binomial_crossover,
    differential_evolution,
    mutate,
    repair_bounds,
)
from cs164opt.evaluator import Evaluator
from cs164opt.problems import (
    RASTRIGIN,
    ROSENBROCK,
    Problem,
    kkt_constraints,
    kkt_objective,
    make_kkt_problem,
    rastrigin,
)


# --- building blocks -------------------------------------------------------------

def test_mutation_uses_three_distinct_other_members():
    pop = np.arange(10, dtype=float).reshape(5, 2) * 10  # members are easy to tell apart
    rng = np.random.default_rng(0)
    for _ in range(200):
        v = mutate(pop, 0, F=1.0, rng=rng)
        # With F = 1, v = x_r1 + x_r2 - x_r3; check some triple of distinct rows k != 0 produces it.
        found = any(
            np.allclose(v, pop[a] + pop[b] - pop[c])
            for a in range(1, 5) for b in range(1, 5) for c in range(1, 5)
            if len({a, b, c}) == 3
        )
        assert found


def test_crossover_always_takes_at_least_one_mutant_coordinate():
    rng = np.random.default_rng(1)
    target, mutant = np.zeros(5), np.ones(5)
    for _ in range(200):
        assert binomial_crossover(target, mutant, CR=0.0, rng=rng).sum() == 1
    assert np.array_equal(binomial_crossover(target, mutant, CR=1.0, rng=rng), mutant)


def test_repair_keeps_points_in_box():
    rng = np.random.default_rng(2)
    lower, upper = np.array([0.0, 0.0]), np.array([1.0, 1.0])
    x = repair_bounds(np.array([-3.0, 0.5]), lower, upper, rng)
    assert 0.0 <= x[0] <= 1.0 and x[1] == 0.5


# --- whole algorithm --------------------------------------------------------------

def test_converges_on_convex_quadratic():
    target = np.array([0.3, -0.7])
    quad = Problem("quad", lambda x: float(np.sum((x - target) ** 2)), np.array([[-2.0, 2.0], [-2.0, 2.0]]))
    res = differential_evolution(Evaluator(quad, budget=1000), rng=np.random.default_rng(0))
    assert np.allclose(res.best.x, target, atol=1e-4)


def test_uses_exact_budget_and_is_deterministic():
    a_ev = Evaluator(ROSENBROCK, budget=95)
    a = differential_evolution(a_ev, rng=np.random.default_rng(3))
    b = differential_evolution(Evaluator(ROSENBROCK, budget=95), rng=np.random.default_rng(3))
    assert a_ev.n_evals == 95 and a.n_generations == 8  # 10 initial + 8 full generations + 5 partial
    assert np.array_equal(a.best.x, b.best.x)


def test_solves_rastrigin_globally_most_of_the_time():
    successes = 0
    for seed in range(10):
        res = differential_evolution(Evaluator(RASTRIGIN, budget=1000), rng=np.random.default_rng(seed))
        successes += res.best.f < 1e-3
    assert successes >= 8


@pytest.mark.parametrize("tau", [0.6, 0.8, 1.0])
def test_constrained_kkt_problem_with_deb_rules(tau):
    problem = make_kkt_problem(tau)
    res = differential_evolution(Evaluator(problem, budget=1000), rng=np.random.default_rng(4))
    assert res.best.feasible
    assert res.best.f - problem.f_opt < 1e-3


# --- comparison with SciPy's implementation ------------------------------------------
# RNG streams differ, so we compare outcome distributions over the same seeds and
# budget rather than individual iterates.

def _scipy_rastrigin_success(seed, budget=1000, pop=10):
    """Does SciPy's DE (same settings) reach the Rastrigin optimum? Used as a reference rate."""
    res = scipy_de(rastrigin, RASTRIGIN.bounds, strategy="rand1bin", mutation=0.8, recombination=0.9,
                   popsize=pop // 2, maxiter=budget // pop - 1, tol=0, polish=False,
                   init="latinhypercube", updating="deferred", rng=seed)
    return res.fun < 1e-3


def test_success_rate_similar_to_scipy_on_rastrigin():
    seeds = range(20)
    ours = sum(
        differential_evolution(Evaluator(RASTRIGIN, budget=1000), rng=np.random.default_rng(s)).best.f < 1e-3
        for s in seeds
    )
    theirs = sum(_scipy_rastrigin_success(s) for s in seeds)
    assert abs(ours - theirs) <= 4  # same algorithm, different random numbers


def test_scipy_constrained_de_agrees_on_kkt_optimum():
    tau = 0.8
    con = NonlinearConstraint(lambda x: kkt_constraints(x, tau), -np.inf, 0.0)
    theirs = scipy_de(kkt_objective, make_kkt_problem(tau).bounds, constraints=[con], strategy="rand1bin",
                      mutation=0.8, recombination=0.9, popsize=5, maxiter=99, tol=0, polish=False, rng=0)
    ours = differential_evolution(Evaluator(make_kkt_problem(tau), budget=1000), rng=np.random.default_rng(0))
    assert abs(theirs.fun - ours.best.f) < 1e-3
