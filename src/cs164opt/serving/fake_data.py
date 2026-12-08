"""SYNTHETIC data for testing the pipeline without a GPU. NEVER a measurement.

Generates fake `vllm bench serve` outputs with the same field names as the real
tool, from a toy closed-loop queueing model:

  * the server processes min(s, C) requests at once; the rest wait in a queue;
  * per-step decode time grows with batch size; large prefill chunks (b) stall
    decoding (raises TPOT) but finish prompts sooner (lowers TTFT).

The toy model's parameters are invented. Its only purpose is to produce
plausible-SHAPED data so the parser, replay engine and optimizers can be tested
end to end. Every record carries source = "SYNTHETIC_FAKE" and is written only
under data/synthetic/. Tests check that nothing synthetic is accepted as
hardware data.
"""

from __future__ import annotations

import numpy as np

SYNTHETIC_SOURCE = "SYNTHETIC_FAKE"


def toy_step_times(s: int, b: int, input_len: int) -> tuple[float, float]:
    """Invented step-time model: (decode step seconds, prefill seconds per prompt)."""
    decode = 0.008 + 0.00006 * s + 0.0000012 * b          # bigger batches and chunks: slower steps
    prefill = max(1, int(np.ceil(input_len / b))) * (0.010 + 0.0000025 * min(b, input_len))
    return decode, prefill


def fake_bench_result(s: int, b: int, *, num_prompts: int, max_concurrency: int, input_len: int,
                      output_len: int, seed: int, noise: float = 0.03) -> dict:
    """Simulate one closed-loop benchmark run with the toy queueing model (SYNTHETIC)."""
    rng = np.random.default_rng([seed, s, b])
    decode, prefill = toy_step_times(s, b, input_len)
    servers = min(s, max_concurrency)
    free_at = np.zeros(servers)   # when each of the s "slots" becomes free
    client_free = np.zeros(max_concurrency)
    starts, ttfts, lats = [], [], []
    for _ in range(num_prompts):
        c = int(np.argmin(client_free))
        t0 = client_free[c]                         # closed loop: next request when a client frees
        k = int(np.argmin(free_at))
        begin = max(t0, free_at[k])                 # wait for a server slot (queueing)
        jitter = rng.lognormal(0.0, noise)
        ttft = (begin - t0) + prefill * jitter
        latency = ttft + (output_len - 1) * decode * jitter
        free_at[k] = t0 + latency
        client_free[c] = t0 + latency
        starts.append(t0)
        ttfts.append(ttft)
        lats.append(latency)
    duration = max(s_ + l for s_, l in zip(starts, lats))
    return {
        "source": SYNTHETIC_SOURCE,
        "duration": duration, "completed": num_prompts, "failed": 0,
        "output_throughput": num_prompts * output_len / duration,
        "ttfts": ttfts, "latencies": lats, "start_times": starts,
        "output_lens": [output_len] * num_prompts, "input_lens": [input_len] * num_prompts,
        "errors": [""] * num_prompts,
    }
