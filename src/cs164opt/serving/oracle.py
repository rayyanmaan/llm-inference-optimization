"""Replay engine: run optimizers against a table of MEASURED configurations, offline.

The serving problem as the optimizers see it (minimization convention):

    x = (log2 s, log2 b)  in a box               decision variables, log scale
    f(x)   = -T(snap(x)) / T_scale                (maximize throughput)
    g1(x)  = L_TTFT,p95(snap(x)) / tau_TTFT - 1   <= 0
    g2(x)  = L_TPOT,p95(snap(x)) / tau_TPOT - 1   <= 0

snap() maps a continuous point to the nearest measured grid configuration (log
space). Querying a configuration returns ONE randomly chosen replicate (real
measurement noise); repeated queries of the same configuration are memoized by
the Evaluator and cost nothing. Ground truth for scoring is the replicate MEAN,
so a method is never credited for a lucky draw (no winner's curse).

Failed configurations (server failed to start, timeout) are treated as a hidden
constraint: infeasible with a large violation and zero throughput.

Provenance guard: real analyses must use HARDWARE_MEASURED rows only. Synthetic
rows are accepted only with allow_synthetic=True (tests and dry runs), and an
oracle built from them is labeled synthetic in every output.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..problems import Problem
from .schema import HARDWARE, SYNTHETIC

FAILED_VIOLATION = 10.0


@dataclass(frozen=True)
class SLO:
    """A pair of latency limits: p95 TTFT and p95 TPOT, in milliseconds."""
    name: str
    ttft_ms: float
    tpot_ms: float


class ServingOracle:
    """The measured serving grid presented to the optimizers as a noisy black box."""
    def __init__(self, table: pd.DataFrame, slo: SLO, rng: np.random.Generator, allow_synthetic: bool = False):
        """Group measurements by configuration; refuse synthetic or mixed data for real analyses."""
        sources = set(table["source"])
        if not allow_synthetic and sources != {HARDWARE}:
            raise ValueError(f"replay on real analyses requires only {HARDWARE} rows, got {sources}")
        if sources - {HARDWARE, SYNTHETIC}:
            raise ValueError(f"unknown sources {sources}")
        if len(sources) > 1:
            raise ValueError("never mix synthetic and hardware rows in one oracle")
        self.source = sources.pop()
        self.slo, self.rng = slo, rng
        self.groups = {k: g for k, g in table.groupby(["max_num_seqs", "max_num_batched_tokens"])}
        self.configs = np.array(sorted(self.groups), dtype=float)          # (s, b)
        self.points = np.log2(self.configs)                                 # optimizer coordinates
        ok = table[table.status == "ok"]
        self.t_scale = float(ok["output_throughput_ss"].max()) if len(ok) else 1.0
        self._last: tuple | None = None

    # --- geometry ---------------------------------------------------------------
    @property
    def bounds(self) -> np.ndarray:
        """Search box in (log2 s, log2 b): smallest to largest measured level per axis."""
        return np.stack([self.points.min(axis=0), self.points.max(axis=0)], axis=1)

    def snap(self, x: np.ndarray) -> np.ndarray:
        """Nearest measured configuration in log2 space, each axis scaled to [0, 1]."""
        lo, hi = self.bounds[:, 0], self.bounds[:, 1]
        d = (self.points - x) / (hi - lo)
        return self.points[int(np.argmin(np.sum(d**2, axis=1)))]

    def config_of(self, x: np.ndarray) -> tuple[int, int]:
        """Convert optimizer coordinates (log2 s, log2 b) back to integer (s, b)."""
        s, b = np.round(2.0 ** np.asarray(x)).astype(int)
        return int(s), int(b)

    # --- one noisy observation -------------------------------------------------------
    def _observe(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        """Return (objective, constraints) from ONE randomly drawn replicate of the configuration."""
        key = tuple(np.round(x, 9))
        if self._last is not None and self._last[0] == key:   # objective + constraints of ONE evaluation
            return self._last[1]
        rows = self.groups[self.config_of(x)]
        row = rows.iloc[int(self.rng.integers(len(rows)))]
        if row.status != "ok":
            obs = (0.0, np.array([FAILED_VIOLATION, FAILED_VIOLATION]))
        else:
            obs = (-row.output_throughput_ss / self.t_scale,
                   np.array([row.p95_ttft_ms / self.slo.ttft_ms - 1.0, row.p95_tpot_ms / self.slo.tpot_ms - 1.0]))
        self._last = (key, obs)
        return obs

    def problem(self) -> Problem:
        """Package the oracle as a Problem that any optimizer in this project can use."""
        return Problem(
            name=f"serving[{self.source}]/{self.slo.name}",
            objective=lambda x: self._observe(x)[0],
            constraints=lambda x: self._observe(x)[1],
            bounds=self.bounds,
        )

    # --- ground truth (replicate means) --------------------------------------------------
    def truth(self) -> pd.DataFrame:
        """Ground truth per configuration: replicate means and feasibility under this SLO."""
        rows = []
        for (s, b), g in self.groups.items():
            ok = g[g.status == "ok"]
            failed = len(ok) < len(g) / 2
            T = ok.output_throughput_ss.mean() if len(ok) else 0.0
            ttft = ok.p95_ttft_ms.mean() if len(ok) else np.inf
            tpot = ok.p95_tpot_ms.mean() if len(ok) else np.inf
            rows.append({"max_num_seqs": s, "max_num_batched_tokens": b, "T_mean": T,
                         "p95_ttft_mean": ttft, "p95_tpot_mean": tpot, "n_replicates": len(g),
                         "feasible": (not failed) and ttft <= self.slo.ttft_ms and tpot <= self.slo.tpot_ms,
                         "ttft_slack": 1 - ttft / self.slo.ttft_ms, "tpot_slack": 1 - tpot / self.slo.tpot_ms})
        return pd.DataFrame(rows)

    def optimum(self) -> pd.Series | None:
        """True constrained optimum (best feasible replicate mean), or None if nothing is feasible."""
        t = self.truth()
        feas = t[t.feasible]
        return None if feas.empty else feas.loc[feas.T_mean.idxmax()]
