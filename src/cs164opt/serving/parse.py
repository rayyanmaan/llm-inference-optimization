"""Turn one raw `vllm bench serve` result (saved with --save-detailed) into metrics.

Field names follow vLLM v0.34.0 vllm/benchmarks/serve.py (inspected 2026-12-07):
per-request lists `ttfts`, `latencies`, `start_times`, `output_lens`, `errors`,
plus run-level `duration`, `completed`, `failed`, `output_throughput`.

Definitions (seconds in raw data, milliseconds in our metrics):
  TTFT_i  = time from sending request i to its first output token (includes queueing)
  TPOT_i  = (latency_i - TTFT_i) / (output_len_i - 1)      (same definition as vLLM)
  E2E_i   = latency_i

Steady state. In a closed loop with concurrency C, all C requests arrive at t=0
(a burst that inflates TTFT), and the last C requests run with fewer than C in
flight (a drain tail). Requests are ordered by start time; the first and last
`exclude` requests are dropped from the LATENCY statistics. Throughput is measured
over the window [t_a, t_b] (start times of the first and last kept request) by
counting the output tokens actually GENERATED inside it. Request i produces its
first token at start_i + TTFT_i and the remaining (n_i - 1) tokens at a constant
average rate until end_i, so its tokens inside the window are

  1{first token in window} + (n_i - 1) * |[first_i, end_i] ∩ [t_a, t_b]| / (end_i - first_i)

  T_ss = sum_i tokens_i / (t_b - t_a)                                (tokens / s)

(An earlier version counted only requests COMPLETING in the window; on synthetic
closed-loop data that was biased by ~14% when the window spans only a few request
lifetimes, so it was replaced.)

Consistency check (Little's law, closed loop with zero think time):
  C ≈ request_throughput_ss × mean E2E latency of kept requests.
"""

from __future__ import annotations

import numpy as np

PERCENTILES = (50, 95, 99)


class ParseError(ValueError):
    """Raised when a benchmark result cannot be turned into metrics."""
    pass


def _q(x: np.ndarray, p: float) -> float:
    """Percentile p of x (NaN for an empty array)."""
    return float(np.percentile(x, p)) if len(x) else float("nan")


def parse_bench_result(raw: dict, exclude_first: int, exclude_last: int, max_concurrency: int) -> dict:
    """Compute steady-state throughput and latency percentiles from one raw benchmark result."""
    required = ["ttfts", "latencies", "start_times", "output_lens", "errors", "duration", "completed", "failed"]
    missing = [k for k in required if k not in raw]
    if missing:
        raise ParseError(f"raw result lacks {missing}: was --save-detailed used?")

    ok = np.array([not e for e in raw["errors"]])
    start = np.asarray(raw["start_times"], dtype=float)
    ttft = np.asarray(raw["ttfts"], dtype=float)
    lat = np.asarray(raw["latencies"], dtype=float)
    out_len = np.asarray(raw["output_lens"], dtype=float)
    n = len(start)

    order = np.argsort(start, kind="stable")
    kept = order[exclude_first: n - exclude_last]
    kept = kept[ok[kept]]
    if len(kept) < 2:
        raise ParseError("steady-state window is empty")

    end = start + lat
    first = start + ttft
    t_a, t_b = start[kept].min(), start[kept].max()
    if t_b <= t_a:
        raise ParseError("steady-state window has zero length")
    window = t_b - t_a
    overlap = np.clip(np.minimum(end, t_b) - np.maximum(first, t_a), 0.0, None)
    decode_span = np.maximum(end - first, 1e-12)
    tokens = ((first >= t_a) & (first <= t_b)).astype(float)
    tokens = tokens + (out_len - 1) * overlap / decode_span
    tokens_in_window = float(tokens[ok].sum())

    tpot = (lat[kept] - ttft[kept]) / np.maximum(out_len[kept] - 1, 1)
    mean_out = float(out_len[ok].mean())
    req_tput = tokens_in_window / mean_out / window        # requests/s implied by token throughput
    mean_e2e = float(lat[kept].mean())

    m = {
        "n_requests": int(n), "n_failed": int(raw["failed"]), "n_errors": int((~ok).sum()),
        "n_kept": int(len(kept)), "window_s": float(window),
        "output_throughput_ss": tokens_in_window / window,          # PRIMARY objective T(x)
        "request_throughput_ss": float(req_tput),
        "output_throughput_full": float(raw.get("output_throughput", np.nan)),  # vLLM's whole-run figure
        "duration_full_s": float(raw["duration"]),
        "littles_law_concurrency": float(req_tput * mean_e2e),       # should be ≈ C
        "littles_law_ratio": float(req_tput * mean_e2e / max_concurrency),
        "mean_e2e_ms": 1e3 * mean_e2e,
    }
    for name, arr in (("ttft", ttft[kept]), ("tpot", tpot)):
        m[f"mean_{name}_ms"] = 1e3 * float(arr.mean())
        for p in PERCENTILES:
            m[f"p{p}_{name}_ms"] = 1e3 * _q(arr, p)
    return m


def goodput(raw: dict, exclude_first: int, exclude_last: int, ttft_slo_ms: float, tpot_slo_ms: float) -> float:
    """Fraction of steady-state requests meeting BOTH per-request SLOs.
    Computed offline for any SLO, so SLOs never need to be fixed before measuring."""
    start = np.asarray(raw["start_times"], dtype=float)
    order = np.argsort(start, kind="stable")
    kept = order[exclude_first: len(start) - exclude_last]
    ok = np.array([not e for e in raw["errors"]])[kept]
    ttft = 1e3 * np.asarray(raw["ttfts"], dtype=float)[kept]
    lat = 1e3 * np.asarray(raw["latencies"], dtype=float)[kept]
    out_len = np.asarray(raw["output_lens"], dtype=float)[kept]
    tpot = (lat - ttft) / np.maximum(out_len - 1, 1)
    return float(np.mean(ok & (ttft <= ttft_slo_ms) & (tpot <= tpot_slo_ms)))
