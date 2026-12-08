"""The single entry point for cloud work. DRY-RUN BY DEFAULT.

  uv run python scripts/run_gpu_phase.py pilot                      # dry run: plan + cost, no cloud
  uv run python scripts/run_gpu_phase.py pilot --authorize pilot    # real run (needs user approval)

A real run needs ALL of:
  * --authorize equal to the phase name (an explicit, per-phase decision);
  * Modal authentication already set up by the user (`modal setup`); this script
    never creates or reads credentials;
  * the estimated phase cost to fit the phase cap AND the total cap, given the
    ledger in data/cost_ledger.csv.
During a real run each evaluation is saved immediately and immutably to
data/raw/<experiment_id>/<eval_id>.json, its estimated cost is added to the ledger,
and the run stops early if an evaluation costs > 25% more than estimated.
The dry run never imports the Modal app, so it cannot touch the cloud.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np
from datetime import datetime, timezone
from pathlib import Path

from cs164opt.serving.config import ROOT, decision_grid, load_config

sys.path.insert(0, str(ROOT))  # so `serving.modal_app` is importable for authorized runs
from cs164opt.serving.cost import (
    BudgetError, EvalTimeEstimate, check_budget, cost_per_second, estimate_phase_cost, ledger_total, record_spend,
)

PHASES = ("download", "smoke", "pilot", "grid", "live_and_validation")

# Pessimistic pre-pilot time estimates (seconds). The pilot replaces these with measurements.
ESTIMATES = {
    "smoke": EvalTimeEstimate(startup_s=240, warmup_s=10, benchmark_s=60, overhead_s=30),
    "pilot": EvalTimeEstimate(startup_s=150, warmup_s=15, benchmark_s=170, overhead_s=20),
    "grid": EvalTimeEstimate(startup_s=120, warmup_s=15, benchmark_s=120, overhead_s=15),
    "live_and_validation": EvalTimeEstimate(startup_s=120, warmup_s=15, benchmark_s=120, overhead_s=15),
}
SMOKE_WORKLOAD = {"max_concurrency": 32, "num_prompts": 128, "num_warmups": 4}

# Measured on the H100 pilot (data/cost_ledger.csv, experiment pilot-20261207T113457Z): seconds per
# evaluation (server start + warmup + benchmark + shutdown), averaged over b at each s.
PILOT_EVAL_SECONDS = {16: (214.3 + 212.1) / 2, 64: (134.2 + 124.0) / 2, 256: (128.2 + 130.8) / 2}
GRID_MARGIN = 1.15            # pessimism on top of the pilot-based prediction
GRID_SESSIONS = 3             # the grid is split over 3 containers (each well inside the 3600 s timeout)
FIRST_START_PENALTY_S = 130.0  # cold first start in a fresh container: observed 60, 90, 170 s vs 40-88 s warm
SENTINEL = (64, 2048)         # re-measured at the start and end of every session: drift / between-container check


GRID_TABLE = ROOT / "data" / "processed" / "serving" / "grid1-20261207T124744Z_table.csv"
REPLICATE_SESSION = GRID_SESSIONS + 1   # grid session 4 = frontier replicates in a fresh container


def frontier_replicate_pairs(min_throughput: float = 5000.0) -> list[tuple[int, int]]:
    """Rule fixed 2026-12-07 (user-approved): Pareto-optimal configurations for (max T, min p95 TTFT,
    min p95 TPOT) on the measured grid, with T >= 5000 tok/s and only ONE measurement so far."""
    import pandas as pd
    t = pd.read_csv(GRID_TABLE)
    m = t.groupby(["max_num_seqs", "max_num_batched_tokens"]).agg(
        T=("output_throughput_ss", "mean"), ttft=("p95_ttft_ms", "mean"), tpot=("p95_tpot_ms", "mean"),
        n=("output_throughput_ss", "size")).reset_index()
    X = m[["T", "ttft", "tpot"]].to_numpy()
    keep = []
    for i in range(len(m)):
        dominated = any((X[j, 0] >= X[i, 0]) and (X[j, 1] <= X[i, 1]) and (X[j, 2] <= X[i, 2]) and (X[j] != X[i]).any()
                        for j in range(len(m)))
        if not dominated and X[i, 0] >= min_throughput and m.n.iloc[i] == 1:
            keep.append((int(m.max_num_seqs.iloc[i]), int(m.max_num_batched_tokens.iloc[i])))
    random.Random(2027).shuffle(keep)
    return keep


VALIDATION_SESSIONS = 2   # each validation configuration is re-measured once in each of 2 fresh containers


def validation_pairs(table_stem: str) -> list[tuple[int, int]]:
    """Rule fixed 2026-12-07: the distinct exact optima of the 9 approved SLO pairs (from
    analyze_slo.py) plus the pre-registered GP off-grid predictions (predict_offgrid.py)."""
    import json

    import pandas as pd
    sens = pd.read_csv(ROOT / "data/processed/serving" / f"slo_sensitivity_{table_stem}.csv")
    opt = sens[(sens.kind == "approved") & sens.T_star.notna()]
    pairs = sorted({(int(a), int(b)) for a, b in zip(opt.s, opt.b)})
    pred = json.loads((ROOT / "data/processed/serving" / f"gp_{table_stem}_offgrid_predictions.json").read_text())
    pairs += [(p["max_num_seqs"], p["max_num_batched_tokens"]) for p in pred["predictions"]]
    return pairs


def predicted_eval_seconds(s: int) -> float:
    """Interpolate measured pilot time per evaluation in log2(s) (s dominates benchmark length)."""
    xs = sorted(PILOT_EVAL_SECONDS)
    return float(np.interp(np.log2(s), np.log2(xs), [PILOT_EVAL_SECONDS[x] for x in xs]))


def plan(phase: str, cfg: dict, session: int = 0, table_stem: str = "") -> tuple[list[dict], dict]:
    """List of configurations and workload for a phase (and session), with predicted durations."""
    w = dict(cfg["workload"])
    if phase == "smoke":
        w.update(SMOKE_WORKLOAD)
        pairs = [(16, 512), (32, 2048)]
    elif phase == "pilot":
        # Four corners (range check: do s and b matter at all?) + the centre twice (first noise estimate).
        # Trimmed from 8 to 6 evaluations so the pessimistic estimate fits the $3 pilot cap.
        pairs = [(16, 512), (256, 16384), (256, 512), (16, 16384), (64, 2048), (64, 2048)]
    elif phase == "grid":
        pairs = decision_grid(cfg)
        random.Random(2026).shuffle(pairs)   # randomized order, so drift is not confounded with (s, b)
        if session == REPLICATE_SESSION:
            chunk = frontier_replicate_pairs()
        elif not 1 <= session <= GRID_SESSIONS:
            raise SystemExit(f"grid needs --session 1..{REPLICATE_SESSION}")
        else:
            chunk = pairs[session - 1::GRID_SESSIONS]          # disjoint, together cover the whole grid
        pairs = [SENTINEL] + chunk + [SENTINEL]
    elif phase == "live_and_validation":
        if not table_stem or not 1 <= session <= VALIDATION_SESSIONS:
            raise SystemExit(f"validation needs --table <stem> and --session 1..{VALIDATION_SESSIONS}")
        pairs = validation_pairs(table_stem)
        random.Random(3000 + session).shuffle(pairs)     # a different order in each container
    else:
        raise SystemExit(f"{phase}: not a launcher phase (the live cBO run uses scripts/run_live_cbo.py)")
    # Grid phases must stay on the grid; validation may test off-grid configurations (b >= s, inside bounds).
    valid = set(decision_grid(cfg)) if phase in ("pilot", "grid") else None
    configs = []
    for i, (s, b) in enumerate(pairs):
        dv = cfg["decision_variables"]
        in_box = min(dv["max_num_seqs"]) <= s <= max(dv["max_num_seqs"]) and \
            min(dv["max_num_batched_tokens"]) <= b <= max(dv["max_num_batched_tokens"])
        if b < s or (valid is not None and (s, b) not in valid) or (phase != "smoke" and not in_box):
            raise SystemExit(f"invalid configuration {(s, b)}")
        tag = ("validation" if phase == "live_and_validation" else phase) + (str(session) if session else "")
        pred = predicted_eval_seconds(s) + (FIRST_START_PENALTY_S if i == 0 and phase != "smoke" else 0.0)
        configs.append({"eval_id": f"{tag}-{i:03d}-s{s}-b{b}", "max_num_seqs": s, "max_num_batched_tokens": b,
                        "predicted_s": round(pred, 1)})
    return configs, w


def modal_auth_present() -> bool:
    """Existence check only. Never reads credential contents."""
    return Path.home().joinpath(".modal.toml").exists() or bool(os.environ.get("MODAL_TOKEN_ID"))


def main() -> None:
    """Dry-run by default: plan, check budget, and only with --authorize run the phase on Modal."""
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=PHASES)
    ap.add_argument("--authorize", default="", help="must equal the phase name to run for real")
    ap.add_argument("--session", type=int, default=0, help="grid / validation: which session")
    ap.add_argument("--table", default="", help="validation only: stem of the processed table")
    args = ap.parse_args()
    cfg = load_config()
    real = args.authorize == args.phase

    if args.phase == "download":
        print("download: CPU-only weight download into a Modal Volume (~15 GB; no GPU).")
        if not real:
            print("DRY RUN: nothing launched. Re-run with --authorize download after user approval.")
            return
        if not modal_auth_present():
            sys.exit("Modal is not authenticated on this machine. The USER must run `modal setup` first.")
        import modal
        from serving.modal_app import app, download_weights
        with modal.enable_output(), app.run():
            print(download_weights.remote())
        return

    gpu = cfg["hardware"]["gpu_smoke"] if args.phase == "smoke" else cfg["hardware"]["gpu_final"]
    configs, workload = plan(args.phase, cfg, args.session, args.table)
    est = ESTIMATES[args.phase]
    rate = cost_per_second(cfg, gpu)
    if args.phase in ("grid", "live_and_validation"):   # per-configuration predictions from pilot timings
        planned = rate * (GRID_MARGIN * sum(c["predicted_s"] for c in configs) + 120.0)
        per_eval_cost = rate * GRID_MARGIN * float(np.mean([c["predicted_s"] for c in configs]))
    else:
        planned = estimate_phase_cost(cfg, gpu, len(configs), est)
        per_eval_cost = rate * est.total_s
    print(f"phase {args.phase}: {len(configs)} evaluations on {gpu}")
    for c in configs:
        print("   ", c["eval_id"])
    print(f"estimated: {per_eval_cost / rate:.0f} s/eval, ${per_eval_cost:.3f}/eval, phase total ${planned:.2f} "
          f"(cap ${cfg['budget']['phase_caps_usd'][args.phase]:.2f}); ledger so far ${ledger_total():.2f} "
          f"of ${cfg['budget']['total_cap_usd']:.2f}")
    try:
        check_budget(cfg, args.phase, planned, len(configs))
    except BudgetError as exc:
        sys.exit(f"REFUSED: {exc}")
    if not real:
        print("DRY RUN: budget check passed; nothing launched. "
              f"Re-run with --authorize {args.phase} only after explicit user approval.")
        return
    if not modal_auth_present():
        sys.exit("Modal is not authenticated on this machine. The USER must run `modal setup` first.")

    import modal
    from serving.modal_app import app, evaluate_on_h100, evaluate_on_l40s_smoke

    tag = "validation" if args.phase == "live_and_validation" else args.phase
    experiment_id = f"{tag}{args.session or ''}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    raw_dir = ROOT / "data" / "raw" / experiment_id
    raw_dir.mkdir(parents=True, exist_ok=False)
    meta = {"experiment_id": experiment_id, "phase": args.phase, "gpu": gpu,
            "engine_fixed": cfg["engine_fixed"], "workload": workload}
    fn = evaluate_on_l40s_smoke if args.phase == "smoke" else evaluate_on_h100
    session_budget_s = planned / rate
    stop_factor = 1 + cfg["budget"]["stop_if_cost_per_eval_exceeds_estimate_by"]
    predicted = {c["eval_id"]: c["predicted_s"] for c in configs}
    stopped, bad = False, []
    with modal.enable_output(), app.run():
        for rec in fn.remote_gen(configs, meta, cfg["modal"]["per_eval_timeout_s"], session_budget_s):
            with (raw_dir / f"{rec['eval_id']}.json").open("x") as f:   # "x": never overwrite raw data
                json.dump(rec, f, indent=1)
            secs = rec.get("timings", {}).get("total_s", 0.0)
            record_spend(args.phase, experiment_id, gpu, secs, secs * rate, note=rec["eval_id"])
            print(f"{rec['eval_id']}: {rec['status']}  {secs:.0f}s  ~${secs * rate:.3f}")
            # Stop rule: this evaluation's cost vs. ITS OWN estimate (pilot-based for the grid).
            own_estimate_s = predicted[rec["eval_id"]] if args.phase in ("grid", "live_and_validation") \
                else per_eval_cost / rate
            if secs > stop_factor * own_estimate_s:
                print("STOP: evaluation cost exceeded estimate by more than 25%; ending session.")
                stopped = True
                break
            if rec["status"] != "ok":
                bad.append(rec["eval_id"])
    print(f"raw records in {raw_dir}. Check the Modal dashboard usage now.")
    if stopped or bad:   # non-zero exit so chained sessions do not continue after a problem
        sys.exit(f"PROBLEM: stopped={stopped}, non-ok evaluations={bad}")


if __name__ == "__main__":
    main()
