"""Live closed-loop constrained BO on the H100 (phase live_and_validation). DRY-RUN BY DEFAULT.

  .venv/bin/python scripts/run_live_cbo.py <processed_table.csv>                         # dry run
  .venv/bin/python scripts/run_live_cbo.py <processed_table.csv> --authorize live_and_validation

Purpose: check that the offline replay reflects real behaviour. cBO runs with EXACTLY the
replay settings (cs164opt.serving.replay: n_initial 4, exact acquisition over the 42 grid
configurations, GP noise term on), at the headline (moderate) SLO, seed 0, budget 10, but every
query is a FRESH hardware measurement instead of a replay draw. The processed table is used only
for geometry (grid points, bounds, snapping) and the same throughput scale; no table value is
shown to the optimizer.

Outputs (never overwritten):
  data/raw/live-<ts>/<eval_id>.json      verbatim hardware records (HARDWARE_MEASURED)
  data/raw/live-<ts>/bo_steps.json       the model's predictions at each step (SURROGATE_PREDICTED)
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from cs164opt.bayes_opt import bayesian_optimization
from cs164opt.evaluator import BudgetExhausted, Evaluator
from cs164opt.problems import Problem
from cs164opt.serving.config import ROOT, load_config
from cs164opt.serving.cost import check_budget, cost_per_second, ledger_total, record_spend
from cs164opt.serving.oracle import SLO, ServingOracle
from cs164opt.serving.parse import parse_bench_result

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from run_gpu_phase import FIRST_START_PENALTY_S, GRID_MARGIN, modal_auth_present, predicted_eval_seconds  # noqa: E402

PHASE = "live_and_validation"
BUDGET, SEED, N_INITIAL = 10, 0, 4


def main() -> None:
    """Live closed-loop cBO on the H100 (dry run unless --authorize is given)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("table")
    ap.add_argument("--authorize", default="")
    args = ap.parse_args()
    cfg = load_config()
    r = cfg["slo_rule"]
    slo = SLO("ttft-moderate/tpot-moderate", r["ttft_ms"]["moderate"], r["tpot_ms"]["moderate"])
    geometry = ServingOracle(pd.read_csv(args.table), slo, np.random.default_rng(0))   # geometry + scale only
    gpu, rate = cfg["hardware"]["gpu_final"], cost_per_second(cfg, cfg["hardware"]["gpu_final"])

    # Pessimistic plan: every step could be the slowest configuration (s = 16), plus one cold start.
    worst = predicted_eval_seconds(16)
    planned = rate * (GRID_MARGIN * BUDGET * worst + FIRST_START_PENALTY_S + 120.0)
    print(f"live cBO: {BUDGET} evaluations on {gpu} at SLO {slo}; seed {SEED}, n_initial {N_INITIAL}")
    print(f"pessimistic estimate ${planned:.2f} (phase cap ${cfg['budget']['phase_caps_usd'][PHASE]:.2f}); "
          f"ledger ${ledger_total():.2f} of ${cfg['budget']['total_cap_usd']:.2f}")
    check_budget(cfg, PHASE, planned, BUDGET)
    if args.authorize != PHASE:
        print("DRY RUN: budget check passed; nothing launched.")
        return
    if not modal_auth_present():
        sys.exit("Modal is not authenticated on this machine.")

    import modal
    from serving.modal_app import app, evaluate_one_on_h100

    experiment_id = f"live-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    raw_dir = ROOT / "data" / "raw" / experiment_id
    raw_dir.mkdir(parents=True, exist_ok=False)
    meta = {"experiment_id": experiment_id, "phase": PHASE, "gpu": gpu,
            "engine_fixed": cfg["engine_fixed"], "workload": cfg["workload"]}
    C = cfg["workload"]["max_concurrency"]
    stop_factor = 1 + cfg["budget"]["stop_if_cost_per_eval_exceeds_estimate_by"]
    state = {"last": None, "n": 0, "stop": False}

    def measure(x: np.ndarray):
        """Measure configuration x on the H100 (once per point), log cost, and return (f, g)."""
        key = tuple(np.round(x, 9))
        if state["last"] is not None and state["last"][0] == key:
            return state["last"][1]
        if state["stop"]:
            raise BudgetExhausted("stopped by the cost rule")
        s, b = geometry.config_of(x)
        i = state["n"]
        c = {"eval_id": f"live-{i:03d}-s{s}-b{b}", "max_num_seqs": s, "max_num_batched_tokens": b}
        rec = evaluate_one_on_h100.remote(c, meta, cfg["modal"]["per_eval_timeout_s"])
        with (raw_dir / f"{c['eval_id']}.json").open("x") as f:
            json.dump(rec, f, indent=1)
        secs = rec.get("timings", {}).get("total_s", 0.0)
        record_spend(PHASE, experiment_id, gpu, secs, secs * rate, note=c["eval_id"])
        own = predicted_eval_seconds(s) + (FIRST_START_PENALTY_S if i == 0 else 0.0)
        print(f"{c['eval_id']}: {rec['status']}  {secs:.0f}s  ~${secs * rate:.3f}", flush=True)
        if secs > stop_factor * own or rec["status"] != "ok":
            print("STOP: cost rule or failed evaluation; no further proposals will be measured.")
            state["stop"] = True
        if rec["status"] == "ok":
            m = parse_bench_result(rec["bench_result"], C, C, C)
            obs = (-m["output_throughput_ss"] / geometry.t_scale,
                   np.array([m["p95_ttft_ms"] / slo.ttft_ms - 1.0, m["p95_tpot_ms"] / slo.tpot_ms - 1.0]))
        else:
            obs = (0.0, np.array([10.0, 10.0]))
        state["n"] += 1
        state["last"] = (key, obs)
        return obs

    problem = Problem(name=f"serving[HARDWARE_LIVE]/{slo.name}", objective=lambda x: measure(x)[0],
                      constraints=lambda x: measure(x)[1], bounds=geometry.bounds)
    ev = Evaluator(problem, budget=BUDGET, snap=geometry.snap)
    with modal.enable_output(), app.run():
        try:
            res = bayesian_optimization(ev, rng=np.random.default_rng(SEED), n_initial=N_INITIAL,
                                        candidates=geometry.points, noisy=True)
            steps = res.steps
        except BudgetExhausted as exc:
            print(f"ended early: {exc}")
            steps = []
    with (raw_dir / "bo_steps.json").open("x") as f:
        json.dump({"source": "SURROGATE_PREDICTED", "slo": asdict(slo), "seed": SEED, "budget": BUDGET,
                   "steps": [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in asdict(st).items()}
                             for st in steps],
                   "measured_sequence": [list(geometry.config_of(e.x)) for e in ev.history]}, f, indent=1)
    print(f"raw records in {raw_dir}. Check the Modal dashboard usage now.")
    if state["stop"]:
        sys.exit("PROBLEM: live run stopped early")


if __name__ == "__main__":
    main()
