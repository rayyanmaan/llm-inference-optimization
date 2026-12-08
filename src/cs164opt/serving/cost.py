"""Cost estimation and the spend ledger: the code-level guard against overspending.

Every real GPU evaluation appends a row to data/cost_ledger.csv with its measured
container seconds and the cost implied by Modal's published prices. A launch is
refused if the ledger total plus the estimated cost of the planned phase would
exceed either the phase cap or the total project cap.

The ledger is an ESTIMATE from measured seconds × list price. The Modal dashboard
is the authority; the user checks it after every phase.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .config import ROOT

LEDGER = ROOT / "data" / "cost_ledger.csv"
FIELDS = ["timestamp_utc", "phase", "experiment_id", "gpu", "container_seconds", "est_cost_usd", "note"]


class BudgetError(RuntimeError):
    """Raised when a planned GPU phase would exceed a budget cap."""
    pass


def cost_per_second(cfg: dict, gpu: str) -> float:
    """Dollar cost of one container second: GPU price plus CPU and memory prices."""
    p, c = cfg["budget"]["prices_usd_per_second"], cfg["budget"]["container"]
    return p[gpu.rstrip("!")] + c["cpu_cores"] * p["cpu_core"] + c["memory_gib"] * p["memory_gib"]


@dataclass
class EvalTimeEstimate:
    """Predicted duration of one evaluation, split into its parts (seconds)."""
    startup_s: float     # vLLM engine start (weights from Volume, compile, CUDA graphs)
    warmup_s: float
    benchmark_s: float
    overhead_s: float    # container boot, image pull, server shutdown

    @property
    def total_s(self) -> float:
        """Total predicted seconds for one evaluation."""
        return self.startup_s + self.warmup_s + self.benchmark_s + self.overhead_s


def estimate_phase_cost(cfg: dict, gpu: str, n_evals: int, per_eval: EvalTimeEstimate,
                        fixed_overhead_s: float = 120.0) -> float:
    """Upper-end cost estimate for n sequential evaluations in one container."""
    return cost_per_second(cfg, gpu) * (n_evals * per_eval.total_s + fixed_overhead_s)


def ledger_total(ledger: Path = LEDGER, phase: str | None = None) -> float:
    """Sum of recorded spend in the ledger, optionally for one phase only."""
    if not ledger.exists():
        return 0.0
    with ledger.open() as f:
        return sum(float(r["est_cost_usd"]) for r in csv.DictReader(f) if phase is None or r["phase"] == phase)


def check_budget(cfg: dict, phase: str, planned_cost: float, n_evals: int, ledger: Path = LEDGER) -> None:
    """Raise BudgetError unless the planned phase fits inside every cap."""
    b = cfg["budget"]
    if phase not in b["phase_caps_usd"]:
        raise BudgetError(f"unknown phase {phase!r}")
    if n_evals > b["max_evals_per_invocation"][phase]:
        raise BudgetError(f"{n_evals} evaluations exceeds the per-invocation cap for {phase}")
    spent_phase, spent_total = ledger_total(ledger, phase), ledger_total(ledger)
    if spent_phase + planned_cost > b["phase_caps_usd"][phase]:
        raise BudgetError(f"{phase}: spent ${spent_phase:.2f} + planned ${planned_cost:.2f} "
                          f"> phase cap ${b['phase_caps_usd'][phase]:.2f}")
    if spent_total + planned_cost > b["total_cap_usd"]:
        raise BudgetError(f"total: spent ${spent_total:.2f} + planned ${planned_cost:.2f} "
                          f"> total cap ${b['total_cap_usd']:.2f}")


def record_spend(phase: str, experiment_id: str, gpu: str, container_seconds: float, cost_usd: float,
                 note: str = "", ledger: Path = LEDGER) -> None:
    """Append one evaluation's measured seconds and estimated cost to the ledger."""
    ledger.parent.mkdir(parents=True, exist_ok=True)
    new = not ledger.exists()
    with ledger.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "phase": phase,
                    "experiment_id": experiment_id, "gpu": gpu, "container_seconds": round(container_seconds, 1),
                    "est_cost_usd": round(cost_usd, 4), "note": note})
