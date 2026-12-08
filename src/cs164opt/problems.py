"""Benchmark problems with known analytic solutions.

Three problems are defined here:

1. Rosenbrock (unconstrained, smooth, badly conditioned curved valley).
2. Rastrigin (unconstrained, highly multimodal).
3. P(tau), a constrained convex problem whose KKT solution is known in closed
   form and whose active set changes with the parameter tau.

Convention used everywhere in this project: every problem is a MINIMIZATION,
and constraints are written as g_i(x) <= 0, so a point is feasible when every
entry of the constraint vector is <= 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

Array = np.ndarray


@dataclass(frozen=True)
class Problem:
    """A black-box optimization problem as seen by the optimizers.

    Optimizers only ever call `objective` and `constraints`; the known optimum
    is stored separately so we can score results afterwards.
    """

    name: str
    objective: Callable[[Array], float]
    bounds: Array  # shape (d, 2): lower and upper bound per coordinate
    constraints: Optional[Callable[[Array], Array]] = None  # g(x) <= 0
    x_opt: Optional[Array] = None
    f_opt: Optional[float] = None

    @property
    def dim(self) -> int:
        """Number of decision variables."""
        return self.bounds.shape[0]

    @property
    def is_constrained(self) -> bool:
        """True if the problem has inequality constraints g(x) <= 0."""
        return self.constraints is not None


# ---------------------------------------------------------------------------
# Rosenbrock
# ---------------------------------------------------------------------------

def rosenbrock(x: Array) -> float:
    """f(x, y) = (1 - x)^2 + 100 (y - x^2)^2.

    Both terms are squares, so f >= 0, and f = 0 only when x = 1 and y = x^2 = 1.
    Hence the unique global minimizer is (1, 1) with f* = 0.
    """
    x1, x2 = float(x[0]), float(x[1])
    return (1.0 - x1) ** 2 + 100.0 * (x2 - x1**2) ** 2


def rosenbrock_gradient(x: Array) -> Array:
    """Analytic gradient; used only for analysis and tests, never by our DFO methods."""
    x1, x2 = float(x[0]), float(x[1])
    return np.array([
        -2.0 * (1.0 - x1) - 400.0 * x1 * (x2 - x1**2),
        200.0 * (x2 - x1**2),
    ])


def rosenbrock_hessian(x: Array) -> Array:
    """Analytic Hessian. At (1, 1) it equals [[802, -400], [-400, 200]].

    Its eigenvalues there are about 1001.6 and 0.399 (condition number ~2508):
    the valley is ~2500x steeper across than along, which is why local methods
    make fast progress into the valley and then crawl along it.
    """
    x1, x2 = float(x[0]), float(x[1])
    return np.array([
        [2.0 - 400.0 * (x2 - x1**2) + 800.0 * x1**2, -400.0 * x1],
        [-400.0 * x1, 200.0],
    ])


ROSENBROCK = Problem(
    name="rosenbrock",
    objective=rosenbrock,
    bounds=np.array([[-2.0, 2.0], [-1.0, 3.0]]),
    x_opt=np.array([1.0, 1.0]),
    f_opt=0.0,
)


# ---------------------------------------------------------------------------
# Rastrigin
# ---------------------------------------------------------------------------

def rastrigin(x: Array) -> float:
    """f(x) = 10 d + sum_i (x_i^2 - 10 cos(2 pi x_i)).

    Each term x_i^2 - 10 cos(2 pi x_i) >= -10 with equality only at x_i = 0,
    so the global minimum is f(0) = 0. The cosine term creates a local minimum
    near every integer lattice point (about 11^2 = 121 of them on [-5.12, 5.12]^2).
    """
    x = np.asarray(x, dtype=float)
    return float(10.0 * x.size + np.sum(x**2 - 10.0 * np.cos(2.0 * np.pi * x)))


def rastrigin_gradient(x: Array) -> Array:
    """grad f = 2x + 20 pi sin(2 pi x); zero at the origin and near every integer point."""
    x = np.asarray(x, dtype=float)
    return 2.0 * x + 20.0 * np.pi * np.sin(2.0 * np.pi * x)


RASTRIGIN = Problem(
    name="rastrigin",
    objective=rastrigin,
    bounds=np.array([[-5.12, 5.12], [-5.12, 5.12]]),
    x_opt=np.array([0.0, 0.0]),
    f_opt=0.0,
)


# ---------------------------------------------------------------------------
# Constrained KKT benchmark P(tau)
# ---------------------------------------------------------------------------
#
#   minimize    f(x)  = (x1 - 2)^2 + (x2 - 1)^2
#   subject to  g1(x) = x1^2 + x2^2 - 1 <= 0      (stay inside the unit disk)
#               g2(x) = x1 - tau        <= 0      (parameterised "SLO-like" limit)
#
# Convex objective + convex constraints, and (0, 0) is strictly feasible for
# tau > 0 (Slater), so the KKT conditions are necessary AND sufficient; f is
# strictly convex, so the minimizer is unique. The feasible set is a closed,
# bounded, nonempty set, so a minimizer exists (Weierstrass).
#
# The analogy to the serving problem: f plays the role of -throughput, the two
# constraints play the role of the two latency SLOs, and tau is the SLO level.

KKT_SWITCH_TAU = 2.0 / np.sqrt(5.0)  # ~0.894: where g2 changes from inactive to active


def kkt_objective(x: Array) -> float:
    """Objective of P(tau): squared distance from x to the point (2, 1)."""
    return (float(x[0]) - 2.0) ** 2 + (float(x[1]) - 1.0) ** 2


def kkt_constraints(x: Array, tau: float) -> Array:
    """Constraints of P(tau): g1 = x1^2 + x2^2 - 1 (unit disk), g2 = x1 - tau."""
    x1, x2 = float(x[0]), float(x[1])
    return np.array([x1**2 + x2**2 - 1.0, x1 - tau])


def kkt_objective_gradient(x: Array) -> Array:
    """Gradient of the P(tau) objective: 2 (x - (2, 1))."""
    return np.array([2.0 * (x[0] - 2.0), 2.0 * (x[1] - 1.0)])


def kkt_constraint_jacobian(x: Array) -> Array:
    """Row i is the gradient of g_i (independent of tau)."""
    return np.array([[2.0 * x[0], 2.0 * x[1]], [1.0, 0.0]])


@dataclass(frozen=True)
class KKTSolution:
    """Analytic optimum of P(tau): point, KKT multipliers, optimal value, active constraints."""
    x: Array          # optimal point x*
    multipliers: Array  # (lambda1, lambda2) >= 0
    f: float          # optimal value f*
    active: tuple     # which constraints are active (g_i(x*) = 0)


def kkt_analytic_solution(tau: float) -> KKTSolution:
    """Closed-form KKT solution of P(tau) for 0 < tau <= 1.

    Regime A (tau >= 2/sqrt5): only the disk constraint binds. x* is the
    projection of (2, 1) onto the unit circle, x* = (2, 1)/sqrt5, with
    lambda1 = sqrt5 - 1 and lambda2 = 0.

    Regime B (tau < 2/sqrt5): both constraints bind, x* = (tau, sqrt(1 - tau^2)).
    Solving the stationarity equations
        2(x1 - 2) + 2 lambda1 x1 + lambda2 = 0
        2(x2 - 1) + 2 lambda1 x2           = 0
    gives lambda1 = 1/x2 - 1 and lambda2 = 4 - 2 tau / x2.

    Envelope theorem: d f*/d tau = -lambda2, i.e. lambda2 is the marginal
    improvement in the optimal value per unit of relaxing tau (shadow price).
    """
    if not 0.0 < tau <= 1.0:
        raise ValueError("tau must lie in (0, 1]")
    if tau >= KKT_SWITCH_TAU:
        x = np.array([2.0, 1.0]) / np.sqrt(5.0)
        lam = np.array([np.sqrt(5.0) - 1.0, 0.0])
        # At exactly tau = 2/sqrt5 g2 is also (weakly) active with lambda2 = 0.
        active = (True, bool(np.isclose(tau, KKT_SWITCH_TAU)))
    else:
        x2 = np.sqrt(1.0 - tau**2)
        x = np.array([tau, x2])
        lam = np.array([1.0 / x2 - 1.0, 4.0 - 2.0 * tau / x2])
        active = (True, True)
    return KKTSolution(x=x, multipliers=lam, f=kkt_objective(x), active=active)


def make_kkt_problem(tau: float) -> Problem:
    """P(tau) as a black-box problem. The box [-1.5, 2.5]^2 contains the
    unconstrained minimizer (2, 1), so the constraints (not the box) decide x*."""
    sol = kkt_analytic_solution(tau)
    return Problem(
        name=f"kkt_tau{tau:g}",
        objective=kkt_objective,
        constraints=lambda x: kkt_constraints(x, tau),
        bounds=np.array([[-1.5, 2.5], [-1.5, 2.5]]),
        x_opt=sol.x,
        f_opt=sol.f,
    )
