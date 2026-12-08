"""Offline replay of the four optimizers against the MEASURED H100 table (no GPU, no cost).

  .venv/bin/python scripts/run_replay.py <processed_table.csv> [--seeds 50] [--budget 25]

For each of the 9 SLO pairs in configs/serving.yaml (slo_rule) and each method, run
`--seeds` independent replays with a budget of `--budget` unique configurations
(the grid has 42). Every query returns one randomly drawn real replicate; scoring
uses replicate means (see cs164opt.serving.oracle).

Writes a NEW directory data/processed/replay/<run_id>/:
  slo_<ttft>_<tpot>.csv   one row per (method, seed, evaluation), saved as each SLO finishes
  truth.csv               ground-truth feasibility / optimum per SLO
  metadata.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from cs164opt.serving.config import ROOT, load_config
from cs164opt.serving.oracle import SLO, ServingOracle
from cs164opt.serving.replay import METHODS, run_method

LEVELS = ("strict", "moderate", "relaxed")


def slo_pairs(cfg: dict) -> list[SLO]:
    """The 9 SLO pairs: strict / moderate / relaxed for TTFT crossed with TPOT."""
    r = cfg["slo_rule"]
    return [SLO(f"ttft-{a}/tpot-{b}", r["ttft_ms"][a], r["tpot_ms"][b]) for a in LEVELS for b in LEVELS]


def one_run(job) -> pd.DataFrame:
    """One replay run (SLO, method, seed) with its own independent noise stream."""
    table_path, slo, method, seed, budget = job
    table = pd.read_csv(table_path)
    # Oracle noise stream depends on (seed, slo, method): replicate draws are independent across methods.
    orng = np.random.default_rng([seed, zlib.crc32(slo.name.encode()), zlib.crc32(method.encode())])
    oracle = ServingOracle(table, slo, orng)
    trace = run_method(method, oracle, budget=budget, seed=seed)
    trace["ttft_slo_ms"], trace["tpot_slo_ms"] = slo.ttft_ms, slo.tpot_ms
    return trace


def main() -> None:
    """Run every method for every SLO pair and seed; save results per SLO as they finish."""
    ap = argparse.ArgumentParser()
    ap.add_argument("table")
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--budget", type=int, default=25)
    args = ap.parse_args()
    cfg = load_config()
    table_path = str(Path(args.table).resolve())
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "data" / "processed" / "replay" / run_id
    out.mkdir(parents=True, exist_ok=False)

    table = pd.read_csv(table_path)
    truths = []
    for slo in slo_pairs(cfg):
        t = ServingOracle(table, slo, np.random.default_rng(0)).truth()
        t["slo"], t["ttft_slo_ms"], t["tpot_slo_ms"] = slo.name, slo.ttft_ms, slo.tpot_ms
        truths.append(t)
    pd.concat(truths).to_csv(out / "truth.csv", index=False)

    t0 = time.time()
    with ProcessPoolExecutor() as pool:
        for slo in slo_pairs(cfg):
            jobs = [(table_path, slo, m, s, args.budget) for m in METHODS for s in range(args.seeds)]
            df = pd.concat(pool.map(one_run, jobs, chunksize=4))
            name = slo.name.replace("/", "_")
            df.to_csv(out / f"slo_{name}.csv", index=False)
            print(f"{slo.name}: {len(jobs)} runs done ({time.time() - t0:.0f}s)", flush=True)
    (out / "metadata.json").write_text(json.dumps({
        "run_id": run_id, "table": args.table, "seeds": args.seeds, "budget": args.budget,
        "methods": list(METHODS), "slo_rule": cfg["slo_rule"], "wall_seconds": round(time.time() - t0, 1),
        "settings": "see src/cs164opt/serving/replay.py docstring (frozen before hardware data)",
    }, indent=2))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
