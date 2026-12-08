"""Record types and provenance labels for serving data.

Every value in this project has exactly one provenance label:
  ANALYTIC            derived mathematically (e.g. KKT solution)
  NUMERICAL_FUNCTION  evaluated on a mathematical test function
  SURROGATE_PREDICTED a GP prediction (never a measurement)
  HARDWARE_MEASURED   physically measured on the GPU
  SYNTHETIC_FAKE      invented test data for pipeline testing only

Raw hardware records are written once (one JSON file per evaluation, never
modified). Processed tables are derived from them by scripts/process_raw.py.
"""

from __future__ import annotations

HARDWARE = "HARDWARE_MEASURED"
SYNTHETIC = "SYNTHETIC_FAKE"
SURROGATE = "SURROGATE_PREDICTED"
SOURCES = {"ANALYTIC", "NUMERICAL_FUNCTION", SURROGATE, HARDWARE, SYNTHETIC}

RAW_SCHEMA_VERSION = 1
RAW_REQUIRED = [
    "schema_version", "source", "experiment_id", "phase", "eval_id", "timestamp_utc",
    "config",          # {"max_num_seqs": s, "max_num_batched_tokens": b}
    "engine_fixed", "workload", "model", "software", "hardware", "modal",
    "timings",         # server_start_s, warmup+bench_s, total_s, container_uptime_s
    "server_info",     # KV-cache capacity and preemption counters scraped from vLLM
    "status",          # "ok" | "server_failed" | "bench_failed" | "timeout"
    "error",
    "bench_result",    # verbatim vllm bench serve JSON (with --save-detailed), or null
]
STATUSES = {"ok", "server_failed", "bench_failed", "timeout"}

PROCESSED_COLUMNS = [
    "source", "experiment_id", "phase", "eval_id", "replicate", "max_num_seqs", "max_num_batched_tokens",
    "status", "output_throughput_ss", "p95_ttft_ms", "p95_tpot_ms", "p50_ttft_ms", "p50_tpot_ms",
    "p99_ttft_ms", "p99_tpot_ms", "mean_ttft_ms", "mean_tpot_ms", "littles_law_ratio", "n_errors",
    "gpu_name", "server_start_s", "eval_total_s", "est_cost_usd",
]


class SchemaError(ValueError):
    """Raised when a raw hardware record is incomplete or mislabeled."""
    pass


def validate_raw_record(rec: dict) -> None:
    """Check that a raw record has every required field, a valid label, and b >= s."""
    missing = [k for k in RAW_REQUIRED if k not in rec]
    if missing:
        raise SchemaError(f"raw record missing {missing}")
    if rec["source"] not in (HARDWARE, SYNTHETIC):
        raise SchemaError(f"raw record has invalid source {rec['source']!r}")
    if rec["status"] not in STATUSES:
        raise SchemaError(f"invalid status {rec['status']!r}")
    if rec["status"] == "ok" and not rec["bench_result"]:
        raise SchemaError("status ok but no bench_result")
    cfg = rec["config"]
    if cfg["max_num_batched_tokens"] < cfg["max_num_seqs"]:
        raise SchemaError("record violates the known constraint b >= s")
