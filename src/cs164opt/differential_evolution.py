"""Differential Evolution (DE/rand/1/bin), implemented from scratch.

Idea: keep a POPULATION of NP candidate points spread over the box. Each
generation, every member x_i competes against a "trial" point built from the
population itself:

    mutation   v = x_r1 + F (x_r2 - x_r3)       r1, r2, r3 distinct, all != i
    crossover  u_j = v_j  with probability CR (and always for one random j),
               u_j = x_ij otherwise
    selection  x_i <- u  if u is at least as good as x_i (Deb's rules)

The difference vector x_r2 - x_r3 is what makes DE work: while the population
is spread out, steps are large (global exploration); as it converges into a
basin, the differences and therefore the steps shrink automatically
(self-scaling local refinement). Selection only uses comparisons, so DE handles
constraints with the same feasibility rules as Nelder-Mead (Deb, 2000).

Storn & Price (1997). Settings: F = 0.8, CR = 0.9 (a common recommendation for
DE/rand/1/bin), Latin hypercube initialization, "deferred" (generational)
updating, as in the original algorithm. The population size NP is a key
budget-dependent choice: the first NP evaluations are spent before any
evolution happens, so a small budget needs a small population.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.stats import qmc

from .constraints import deb_key
from .evaluator import BudgetExhausted, Evaluation, Evaluator

Array = np.ndarray


@dataclass
class DEResult:
    """Result of a DE run: best point under Deb's rules, evaluations used, generations completed."""
    best: Optional[Evaluation]
    n_evals: int
    n_generations: int  # completed generations after initialization


def mutate(population: Array, i: int, F: float, rng: np.random.Generator) -> Array:
    """v = x_r1 + F (x_r2 - x_r3) with r1, r2, r3 distinct and different from i."""
    candidates = [k for k in range(len(population)) if k != i]
    r1, r2, r3 = rng.choice(candidates, size=3, replace=False)
    return population[r1] + F * (population[r2] - population[r3])


def binomial_crossover(target: Array, mutant: Array, CR: float, rng: np.random.Generator) -> Array:
    """Take each coordinate from the mutant with probability CR; one random
    coordinate always comes from the mutant so the trial differs from the target."""
    take_mutant = rng.random(target.size) < CR
    take_mutant[rng.integers(target.size)] = True
    return np.where(take_mutant, mutant, target)


def repair_bounds(x: Array, lower: Array, upper: Array, rng: np.random.Generator) -> Array:
    """Coordinates that left the box are redrawn uniformly inside it (as SciPy does)."""
    outside = (x < lower) | (x > upper)
    x = x.copy()
    x[outside] = rng.uniform(lower[outside], upper[outside])
    return x


def differential_evolution(
    evaluator: Evaluator,
    rng: Optional[np.random.Generator] = None,
    pop_size: int = 10,
    F: float = 0.8,
    CR: float = 0.9,
) -> DEResult:
    """Minimize evaluator.problem under Deb's rules until the budget is used up."""
    if pop_size < 4:
        raise ValueError("DE/rand/1 needs at least 4 population members")
    rng = rng if rng is not None else np.random.default_rng()
    lower, upper = evaluator.problem.bounds[:, 0], evaluator.problem.bounds[:, 1]
    dim = evaluator.problem.dim
    n_generations = 0

    try:
        # --- initialization: Latin hypercube sample of the box ---
        # each row is one population member; a Latin hypercube spreads them evenly
        unit = qmc.LatinHypercube(d=dim, seed=rng).random(pop_size)
        population = lower + unit * (upper - lower)  # rescale from [0,1]^d to the box
        fitness = [evaluator(x) for x in population]  # these NP evaluations count toward the budget

        # --- evolution ---
        while True:  # one pass = one generation
            trials = []
            for i in range(pop_size):
                # build one trial point per member: mutation, then crossover
                v = repair_bounds(mutate(population, i, F, rng), lower, upper, rng)
                u = binomial_crossover(population[i], v, CR, rng)
                trials.append((u, evaluator(u)))
            # Deferred update: the whole generation competes against the old population.
            for i, (u, e_u) in enumerate(trials):
                if not deb_key(fitness[i]) < deb_key(e_u):  # trial at least as good
                    population[i], fitness[i] = u, e_u
            n_generations += 1
    except BudgetExhausted:
        pass  # normal way to stop: the budget is used up

    # report the best point ever evaluated (not just the final population)
    best = min(evaluator.history, key=deb_key) if evaluator.history else None
    return DEResult(best=best, n_evals=evaluator.n_evals, n_generations=n_generations)
