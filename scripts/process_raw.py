"""Raw hardware records -> processed table (raw files are only read, never modified).

  uv run python scripts/process_raw.py data/raw/<experiment_id> [more dirs...]

Writes data/processed/serving/<first_experiment_id>_table.csv (refuses to overwrite).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from cs164opt.serving.config import ROOT, load_config
from cs164opt.serving.parse import parse_bench_result
from cs164opt.serving.schema import HARDWARE, PROCESSED_COLUMNS, validate_raw_record


def process_record(rec: dict, cfg: dict, replicate: int) -> dict:
    """Turn one raw hardware record into one row of the processed table."""
    validate_raw_record(rec)
    w = rec["workload"]
    row = {"source": rec["source"], "experiment_id": rec["experiment_id"], "phase": rec["phase"],
           "eval_id": rec["eval_id"], "replicate": replicate,
           "max_num_seqs": rec["config"]["max_num_seqs"], "max_num_batched_tokens": rec["config"]["max_num_batched_tokens"],
           "status": rec["status"], "gpu_name": rec["hardware"].get("name"),
           "server_start_s": rec["timings"].get("server_start_s"), "eval_total_s": rec["timings"].get("total_s")}
    if rec["status"] == "ok":
        C = w["max_concurrency"]
        m = parse_bench_result(rec["bench_result"], exclude_first=C, exclude_last=C, max_concurrency=C)
        row.update({k: m.get(k) for k in PROCESSED_COLUMNS if k in m})
    return {k: row.get(k) for k in PROCESSED_COLUMNS}


def main() -> None:
    """Process every raw record in the given directories into one table (refuses to overwrite)."""
    cfg = load_config()
    dirs = [Path(d) for d in sys.argv[1:]]
    rows, counts = [], {}
    for d in dirs:
        for path in sorted(d.glob("*.json")):
            rec = json.loads(path.read_text())
            if "config" not in rec:          # e.g. a skipped-for-budget marker
                continue
            key = (rec["config"]["max_num_seqs"], rec["config"]["max_num_batched_tokens"])
            counts[key] = counts.get(key, 0) + 1
            rows.append(process_record(rec, cfg, counts[key]))
    df = pd.DataFrame(rows)
    if set(df.source) != {HARDWARE}:
        raise SystemExit(f"refusing: processed tables for analysis must be {HARDWARE} only, got {set(df.source)}")
    out = ROOT / "data" / "processed" / "serving" / f"{dirs[0].name}_table.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    df.to_csv(out, index=False)
    print(f"{len(df)} rows -> {out}")


if __name__ == "__main__":
    main()
