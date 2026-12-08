"""Constrained Bayesian Optimization (cBO), with our own loop and acquisition.

Idea: when each evaluation is expensive, spend computation to decide WHERE to
evaluate next. After every measurement:

1. Fit a Gaussian process (GP) surrogate to the objective and one to each
   constraint. A GP gives, at any untested point x, a prediction mu(x) AND an
   uncertainty sigma(x).
2. Score candidate points with an acquisition function that trades off
   points predicted to be good (exploitation) against points we know little
   about (exploration), and accounts for feasibility:

       EI(x)   = E[max(f_best - f(x), 0)]
               = (f_best - mu) Phi(z) + sigma phi(z),   z = (f_best - mu) / sigma
       PoF(x)  = prod_i P(g_i(x) <= 0) = prod_i Phi(-mu_i / sigma_i)
       cEI(x)  = EI(x) * PoF(x)

   (Gardner et al., 2014; Gelbart, Snoek & Adams, 2014.) Until a feasible
   point has been found there is no f_best, so we maximize PoF alone, i.e.
   first look for the feasible region.
3. Evaluate the best-scoring point on the real black box and repeat.

What is ours vs. library: scikit-learn fits the GP (kernel hyperparameters by
maximum likelihood). Input scaling, output standardization, EI, PoF, the
feasibility logic, acquisition maximization, the loop and the stopping rule are
implemented here.

Model predictions recorded in `BOStep` are PREDICTIONS; the evaluator history
holds the actual MEASUREMENTS. They are never mixed.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, qmc
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from .constraints import deb_key
from .evaluator import BudgetExhausted, Evaluation, Evaluator

Array = np.ndarray


# ---------------------------------------------------------------------------
# Acquisition pieces (closed form)
# ---------------------------------------------------------------------------

def expected_improvement(mu: Array, sigma: Array, f_best: float) -> Array:
    """EI for minimization. Zero where sigma = 0 and mu >= f_best."""
    sigma = np.maximum(sigma, 1e-12)
    z = (f_best - mu) / sigma
    return (f_best - mu) * norm.cdf(z) + sigma * norm.pdf(z)


def probability_of_feasibility(mus: list[Array], sigmas: list[Array]) -> Array:
    """prod_i P(g_i(x) <= 0) under independent Gaussian predictions of each g_i."""
    pof = np.ones_like(mus[0]) if mus else None
    for mu, sigma in zip(mus, sigmas):
        pof = pof * norm.cdf(-mu / np.maximum(sigma, 1e-12))
    return pof


# ---------------------------------------------------------------------------
# GP surrogate on the unit cube with standardized outputs
# ---------------------------------------------------------------------------

class Surrogate:
    """One GP for one scalar output, fitted on inputs scaled to [0, 1]^d."""

    def __init__(self, dim: int, seed: int, noise: bool):
        """Matern-5/2 kernel with a learned amplitude and per-axis length scales, plus a white-noise term."""
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
            length_scale=np.full(dim, 0.3), length_scale_bounds=(1e-2, 1e1), nu=2.5
        )
        # The noise term absorbs measurement noise (serving problem) or just adds
        # numerical stability (deterministic benchmarks, where its bound is tiny).
        kernel = kernel + WhiteKernel(1e-6 if not noise else 1e-2, (1e-10, 1e-3) if not noise else (1e-6, 1.0))
        self.gp = GaussianProcessRegressor(kernel=kernel, normalize_y=False, n_restarts_optimizer=2,
                                           random_state=seed)

    def fit(self, X: Array, y: Array) -> "Surrogate":
        # standardize the outputs (mean 0, sd 1) so one set of kernel bounds fits every output
        """Fit the GP to inputs X (already scaled to [0,1]^d) and raw outputs y."""
        self.mean, self.std = float(np.mean(y)), float(np.std(y)) or 1.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.gp.fit(X, (y - self.mean) / self.std)
        return self

    def predict(self, X: Array) -> tuple[Array, Array]:
        """Predicted mean and standard deviation, converted back to the original units."""
        mu, sd = self.gp.predict(np.atleast_2d(X), return_std=True)
        return mu * self.std + self.mean, sd * self.std


# ---------------------------------------------------------------------------
# The optimization loop
# ---------------------------------------------------------------------------

@dataclass
class BOStep:
    """Model-side record of one BO decision (predictions, not measurements)."""
    eval_index: int
    x: Array
    phase: str                 # "initial", "find_feasible" or "cEI"
    acquisition: float = np.nan
    pred_f_mean: float = np.nan
    pred_f_std: float = np.nan
    pof: float = np.nan


@dataclass
class BOResult:
    """Result of a cBO run: best measured point, evaluations used, and the model-side step log."""
    best: Optional[Evaluation]
    n_evals: int
    steps: list = field(default_factory=list)


def bayesian_optimization(
    evaluator: Evaluator,
    rng: Optional[np.random.Generator] = None,
    n_initial: Optional[int] = None,
    candidates: Optional[Array] = None,
    n_random_candidates: int = 2048,
    n_polish: int = 5,
    objective_transform: Optional[Callable[[Array], Array]] = None,
    noisy: bool = False,
) -> BOResult:
    """Minimize evaluator.problem with constrained EI until the budget is used up.

    n_initial:   size of the space-filling (scrambled Sobol) initial design; default 2d + 1.
    candidates:  for DISCRETE problems, the finite set of allowed points; the
                 acquisition is then maximized exactly by enumerating the
                 not-yet-evaluated candidates. If None (continuous problems),
                 the acquisition is maximized over random points and the best few
                 are polished with L-BFGS-B.
    objective_transform: monotone transform applied before modeling the objective
                 (e.g. log1p for Rosenbrock, whose values span many orders of magnitude).
    noisy:       allow the GP to fit a substantial noise level (serving problem).
    """
    rng = rng if rng is not None else np.random.default_rng()
    problem = evaluator.problem
    dim = problem.dim
    # the GP works on the unit cube [0,1]^d; these helpers convert in both directions
    lower, upper = problem.bounds[:, 0], problem.bounds[:, 1]
    to_unit = lambda x: (np.asarray(x) - lower) / (upper - lower)
    from_unit = lambda u: lower + np.asarray(u) * (upper - lower)
    transform = objective_transform or (lambda f: f)
    n_initial = n_initial or 2 * dim + 1
    seed = int(rng.integers(2**31))
    steps: list[BOStep] = []

    try:
        # --- 1. initial space-filling design (counts toward the budget) ---
        with warnings.catch_warnings():  # n need not be a power of 2 for our purpose
            warnings.simplefilter("ignore", UserWarning)
            unit = qmc.Sobol(d=dim, scramble=True, seed=rng).random(n_initial)
        if candidates is not None:  # snap the design to distinct grid points
            unit = _nearest_distinct(to_unit(candidates), unit)
        for u in unit:
            e = evaluator(from_unit(u))
            steps.append(BOStep(eval_index=e.index, x=e.x, phase="initial"))

        # --- 2. sequential model-based loop ---
        while True:  # one pass = fit models, choose one point, measure it
            hist = evaluator.history
            X = to_unit(np.array([e.x for e in hist]))
            # one GP for the objective and one GP per constraint, refitted on all data so far
            f_model = Surrogate(dim, seed, noisy).fit(X, transform(np.array([e.f for e in hist])))
            g_models = [
                Surrogate(dim, seed, noisy).fit(X, np.array([e.g[i] for e in hist]))
                for i in range(len(hist[0].g))
            ]
            # best MEASURED feasible objective; None until a feasible point has been seen
            feasible = [e for e in hist if e.feasible]
            f_best = min(transform(np.array([e.f for e in feasible]))) if feasible else None

            def acquisition(U: Array) -> Array:
                """cEI = EI x PoF, or PoF alone while no feasible point is known."""
                gm = [m.predict(U) for m in g_models]
                pof = probability_of_feasibility([m for m, _ in gm], [s for _, s in gm]) if gm else np.ones(len(U))
                if f_best is None:
                    return pof
                mu, sd = f_model.predict(U)
                return expected_improvement(mu, sd, f_best) * pof

            # choose the next point: the maximizer of the acquisition function
            if candidates is not None:
                # discrete case: score every unmeasured grid point and take the best
                seen = {tuple(np.round(e.x, 12)) for e in hist}
                pool = np.array([c for c in candidates if tuple(np.round(c, 12)) not in seen])
                if len(pool) == 0:
                    break  # every candidate measured: nothing left to learn
                U = to_unit(pool)
                scores = acquisition(U)
                u_next = U[int(np.argmax(scores))]
            else:
                # continuous case: score many random points, then polish the best few
                U = rng.random((n_random_candidates, dim))
                scores = acquisition(U)
                u_next = U[int(np.argmax(scores))]
                # Polish the top few starts with a local optimizer on -acquisition.
                for k in np.argsort(scores)[-n_polish:]:
                    res = minimize(lambda u: -acquisition(u[None, :])[0], U[k],
                                   method="L-BFGS-B", bounds=[(0.0, 1.0)] * dim)
                    if -res.fun > acquisition(u_next[None, :])[0]:
                        u_next = res.x

            # record what the model PREDICTED at the chosen point (kept apart from measurements)
            mu, sd = f_model.predict(u_next[None, :])
            gm = [m.predict(u_next[None, :]) for m in g_models]
            pof = probability_of_feasibility([m for m, _ in gm], [s for _, s in gm])[0] if gm else 1.0
            acq_value = float(acquisition(u_next[None, :])[0])
            e = evaluator(from_unit(u_next))  # the real (expensive) measurement
            steps.append(BOStep(
                eval_index=e.index, x=e.x, phase="cEI" if f_best is not None else "find_feasible",
                acquisition=acq_value, pred_f_mean=float(mu[0]), pred_f_std=float(sd[0]), pof=float(pof),
            ))
    except BudgetExhausted:
        pass  # normal way to stop: the budget is used up

    # return the best MEASURED point (never a model prediction)
    best = min(evaluator.history, key=deb_key) if evaluator.history else None
    return BOResult(best=best, n_evals=evaluator.n_evals, steps=steps)


def _nearest_distinct(grid_unit: Array, points_unit: Array) -> Array:
    """Map each design point to its nearest grid point, without repeating grid points."""
    chosen, used = [], set()
    for p in points_unit:
        order = np.argsort(np.linalg.norm(grid_unit - p, axis=1))
        k = next(k for k in order if k not in used)
        used.add(k)
        chosen.append(grid_unit[k])
    return np.array(chosen)
