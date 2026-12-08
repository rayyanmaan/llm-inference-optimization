"""Deb's feasibility rules: one ordering of points shared by NM and DE.

Nelder-Mead and Differential Evolution never use objective VALUES directly,
only comparisons ("is this point better than that one?"). That makes it
possible to handle constraints without any penalty weight, by changing what
"better" means (Deb, 2000):

1. a feasible point beats any infeasible point;
2. between two feasible points, the lower objective wins;
3. between two infeasible points, the smaller total constraint violation wins.

Implemented as a sort key: Python compares tuples left to right, so
(0, f) < (1, v) always, (0, f1) < (0, f2) iff f1 < f2, and (1, v1) < (1, v2) iff v1 < v2.
For unconstrained problems every point is feasible and the key reduces to f.

Violation is sum_i max(g_i(x), 0). For the serving problem the constraints are
written in normalized form g_i = L_i / tau_i - 1 so that TTFT and TPOT
violations are on the same scale.
"""

from __future__ import annotations

from .evaluator import Evaluation


def deb_key(e: Evaluation) -> tuple:
    """Sort key for Deb's rules: smaller key = better point."""
    # feasible points get first entry 0 (always ahead), infeasible points get 1
    return (0, e.f) if e.feasible else (1, e.violation)


def deb_better(a: Evaluation, b: Evaluation) -> bool:
    """True if a is strictly better than b under Deb's rules."""
    return deb_key(a) < deb_key(b)
