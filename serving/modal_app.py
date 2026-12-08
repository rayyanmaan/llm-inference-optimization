"""Modal application: the ONLY code in this project that can use cloud resources.

Importing this module defines objects but runs and bills nothing. Cloud work only
happens through scripts/run_gpu_phase.py with an explicit --authorize flag
(dry-run by default), which calls these functions inside `app.run()`.

One evaluation = one (max_num_seqs, max_num_batched_tokens) configuration:
  1. start `vllm serve` with that configuration (weights read from a Volume);
  2. wait until /health answers;
  3. record vLLM's KV-cache capacity line and its /metrics counters;
  4. run `vllm bench serve` (closed loop, fixed lengths, random prompts) on localhost,
     so client and server share the container and network latency is excluded;
  5. stop the server; return the verbatim benchmark JSON plus metadata.
Results are streamed back one evaluation at a time (generator), so a crash late in
a session never loses earlier measurements.

Decorator settings are literal constants (the container does not read
configs/serving.yaml); tests/test_serving.py checks they match the config.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import time
import urllib.request
from datetime import datetime, timezone

import modal

APP_NAME = "cs164-llm-serving"
VLLM_VERSION = "0.34.0"
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"                       # pending user approval
MODEL_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
GPU_FINAL = "H100!"            # exact H100, no H200 substitution
GPU_SMOKE = "L40S"
FUNCTION_TIMEOUT_S = 3600
STARTUP_TIMEOUT_S = 900
SCALEDOWN_WINDOW_S = 2
LIVE_SCALEDOWN_S = 10          # live closed-loop cBO only: container stays warm while the local GP picks the next point
MAX_CONTAINERS = 1
CPU_CORES = 4
MEMORY_MIB = 32 * 1024
WEIGHTS_VOLUME = "cs164-hf-weights"
CACHE_VOLUME = "cs164-vllm-cache"
WEIGHTS_DIR = "/weights"
CACHE_DIR = "/vllm-cache"
PORT = 8000

app = modal.App(APP_NAME)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(f"vllm=={VLLM_VERSION}", "huggingface_hub[hf_xet]")
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "VLLM_CACHE_ROOT": CACHE_DIR, "HF_HUB_DISABLE_TELEMETRY": "1",
          "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1"})
)
weights_volume = modal.Volume.from_name(WEIGHTS_VOLUME, create_if_missing=True, version=2)
cache_volume = modal.Volume.from_name(CACHE_VOLUME, create_if_missing=True, version=2)


def model_dir() -> str:
    """Path of the pinned model revision inside the weights Volume."""
    return f"{WEIGHTS_DIR}/{MODEL_ID}/{MODEL_REVISION}"


# ---------------------------------------------------------------------------
# CPU-only: download weights once into the Volume (no GPU billed)
# ---------------------------------------------------------------------------

@app.function(image=image, volumes={WEIGHTS_DIR: weights_volume}, cpu=2, memory=4096,
              timeout=1800, scaledown_window=SCALEDOWN_WINDOW_S, max_containers=1)
def download_weights() -> dict:
    """Download the model weights once into the Volume (CPU only, no GPU billed)."""
    from huggingface_hub import snapshot_download

    target = model_dir()
    t0 = time.time()
    if not os.path.exists(os.path.join(target, "config.json")):
        snapshot_download(repo_id=MODEL_ID, revision=MODEL_REVISION, local_dir=target,
                          allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*"])
        weights_volume.commit()
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(target) for f in fs)
    return {"path": target, "bytes": size, "seconds": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------
# GPU: evaluate configurations
# ---------------------------------------------------------------------------

def _scrape_metrics() -> dict:
    """Read selected counters (preemptions, KV-cache use, queue lengths) from vLLM's /metrics."""
    wanted = ("vllm:num_preemptions", "vllm:kv_cache_usage_perc", "vllm:num_requests_running",
              "vllm:num_requests_waiting")
    try:
        text = urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics", timeout=10).read().decode()
    except Exception as exc:  # metrics are diagnostic; never fail an evaluation over them
        return {"error": repr(exc)}
    out = {}
    for line in text.splitlines():
        if line.startswith(wanted) and "_created" not in line.split("{")[0]:  # skip creation-timestamp gauges
            name, value = line.rsplit(" ", 1)
            out[name] = float(value)
    return out


def _installed_version(pkg: str) -> str:
    """Version of an installed Python package, for the provenance record."""
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version(pkg)
    except PackageNotFoundError:
        return "not installed"


def _gpu_info() -> dict:
    """GPU model, driver, memory, clock and power limit from nvidia-smi."""
    q = "name,driver_version,memory.total,clocks.max.sm,power.limit"
    try:
        line = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30).stdout.strip()
        return dict(zip(q.split(","), [v.strip() for v in line.split(",")]))
    except Exception as exc:
        return {"error": repr(exc)}


def _serve_command(s: int, b: int, eng: dict) -> list[str]:
    """Command line that starts the vLLM server with configuration (s, b) and the fixed engine settings."""
    return [
        "vllm", "serve", model_dir(), "--served-model-name", MODEL_ID, "--port", str(PORT),
        "--dtype", eng["dtype"], "--gpu-memory-utilization", str(eng["gpu_memory_utilization"]),
        "--max-model-len", str(eng["max_model_len"]), "--max-num-seqs", str(s),
        "--max-num-batched-tokens", str(b), "--no-enable-prefix-caching", "--enable-chunked-prefill",
        "--generation-config", eng["generation_config"], "--seed", str(eng["seed"]),
    ]


def _bench_command(w: dict, result_dir: str, result_name: str) -> list[str]:
    """Command line for the closed-loop vLLM benchmark client (fixed lengths, random prompts)."""
    return [
        "vllm", "bench", "serve", "--backend", "openai", "--base-url", f"http://127.0.0.1:{PORT}",
        "--endpoint", "/v1/completions", "--model", MODEL_ID, "--tokenizer", model_dir(),
        "--dataset-name", "random", "--random-input-len", str(w["input_len"]),
        "--random-output-len", str(w["output_len"]), "--random-range-ratio", str(w["range_ratio"]),
        "--num-prompts", str(w["num_prompts"]), "--max-concurrency", str(w["max_concurrency"]),
        "--request-rate", "inf", "--ignore-eos", "--temperature", str(w["temperature"]),
        "--num-warmups", str(w["num_warmups"]), "--seed", str(w["seed"]),
        "--percentile-metrics", "ttft,tpot,itl,e2el",
        "--metric-percentiles", ",".join(str(p) for p in w["percentiles"]),
        "--save-result", "--save-detailed", "--result-dir", result_dir, "--result-filename", result_name,
        "--disable-tqdm",
    ]


KV_RE = re.compile(r"KV cache size: ([\d,]+) tokens, Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x")


def _evaluate_one(cfg: dict, meta: dict, per_eval_timeout_s: float) -> dict:
    """Measure ONE configuration: start server, wait for health, benchmark, stop server, return the record."""
    s, b = cfg["max_num_seqs"], cfg["max_num_batched_tokens"]
    eng, w = meta["engine_fixed"], meta["workload"]
    t_start = time.time()
    record = {
        "schema_version": 1, "source": "HARDWARE_MEASURED", "experiment_id": meta["experiment_id"],
        "phase": meta["phase"], "eval_id": cfg["eval_id"],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": {"max_num_seqs": s, "max_num_batched_tokens": b}, "engine_fixed": eng, "workload": w,
        "model": {"id": MODEL_ID, "revision": MODEL_REVISION},
        "software": {"vllm": VLLM_VERSION, "vllm_installed": _installed_version("vllm")}, "hardware": _gpu_info(),
        "modal": {"gpu_requested": meta["gpu"], "app": APP_NAME, "task_id": os.environ.get("MODAL_TASK_ID")},
        "timings": {}, "server_info": {}, "status": "server_failed", "error": None, "bench_result": None,
    }
    log_path = f"/tmp/server_{cfg['eval_id']}.log"
    server = subprocess.Popen(_serve_command(s, b, eng), stdout=open(log_path, "w"), stderr=subprocess.STDOUT,
                              start_new_session=True)
    try:
        deadline = t_start + per_eval_timeout_s
        while True:  # wait for the server
            if server.poll() is not None:
                raise RuntimeError(f"vllm serve exited with code {server.returncode}")
            if time.time() > deadline:
                record["status"] = "timeout"
                raise TimeoutError("server did not become healthy in time")
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5).status == 200:
                    break
            except Exception:
                pass
            time.sleep(2)
        record["timings"]["server_start_s"] = round(time.time() - t_start, 1)
        m = KV_RE.search(open(log_path).read())
        if m:
            record["server_info"].update({"kv_cache_tokens": int(m.group(1).replace(",", "")),
                                          "kv_max_concurrency_at_max_model_len": float(m.group(3))})
        record["server_info"]["metrics_before"] = _scrape_metrics()

        record["status"] = "bench_failed"
        t_bench = time.time()
        name = f"{cfg['eval_id']}.json"
        subprocess.run(_bench_command(w, "/tmp/results", name), check=True, capture_output=True, text=True,
                       timeout=max(30.0, deadline - time.time()))
        record["timings"]["warmup_and_bench_s"] = round(time.time() - t_bench, 1)
        record["server_info"]["metrics_after"] = _scrape_metrics()
        with open(f"/tmp/results/{name}") as f:
            record["bench_result"] = json.load(f)
        record["status"] = "ok"
    except subprocess.TimeoutExpired:
        record["status"], record["error"] = "timeout", "benchmark exceeded per-evaluation timeout"
    except subprocess.CalledProcessError as exc:
        record["error"] = (exc.stderr or "")[-4000:]
    except Exception as exc:
        record["error"] = repr(exc)
    finally:
        try:
            os.killpg(server.pid, signal.SIGTERM)
            server.wait(timeout=60)
        except Exception:
            os.killpg(server.pid, signal.SIGKILL)
        record["server_log_tail"] = open(log_path).read()[-6000:]
        record["timings"]["total_s"] = round(time.time() - t_start, 1)
    return record


def _run_evaluations(configs: list[dict], meta: dict, per_eval_timeout_s: float, session_budget_s: float):
    """Measure a list of configurations one after another in the same container, yielding each record."""
    t0 = time.time()
    if not os.path.exists(os.path.join(model_dir(), "config.json")):
        raise RuntimeError("weights missing from Volume: run the download step first (CPU only)")
    for cfg in configs:
        # Skip (never start) an evaluation that would not finish inside the session budget, judged by its
        # predicted duration when one is supplied (grid), otherwise by the per-evaluation timeout.
        if time.time() - t0 + cfg.get("predicted_s", per_eval_timeout_s) > session_budget_s:
            yield {"status": "skipped_session_budget", "eval_id": cfg["eval_id"]}
            continue
        rec = _evaluate_one(cfg, meta, per_eval_timeout_s)
        rec["timings"]["container_uptime_s"] = round(time.time() - t0, 1)
        cache_volume.commit()
        yield rec


_GPU_KW = dict(image=image, volumes={WEIGHTS_DIR: weights_volume, CACHE_DIR: cache_volume},
               cpu=CPU_CORES, memory=MEMORY_MIB, timeout=FUNCTION_TIMEOUT_S, startup_timeout=STARTUP_TIMEOUT_S,
               scaledown_window=SCALEDOWN_WINDOW_S, max_containers=MAX_CONTAINERS)  # no retries (Modal default)


@app.function(gpu=GPU_FINAL, **_GPU_KW)
def evaluate_on_h100(configs: list[dict], meta: dict, per_eval_timeout_s: float, session_budget_s: float):
    """Modal GPU function: a batch session on exactly one H100."""
    yield from _run_evaluations(configs, meta, per_eval_timeout_s, session_budget_s)


@app.function(gpu=GPU_SMOKE, **_GPU_KW)
def evaluate_on_l40s_smoke(configs: list[dict], meta: dict, per_eval_timeout_s: float, session_budget_s: float):
    """Modal GPU function: smoke-test session on a cheaper L40S (never used for results)."""
    yield from _run_evaluations(configs, meta, per_eval_timeout_s, session_budget_s)


# ---------------------------------------------------------------------------
# Live closed-loop cBO: ONE configuration per call. The optimizer runs locally
# (scripts/run_live_cbo.py) and calls this once per step; the 10 s scaledown keeps
# the container warm between steps (the local GP step takes about a second), so only the
# first call pays the cold start.
# ---------------------------------------------------------------------------

@app.function(gpu=GPU_FINAL, image=image, volumes={WEIGHTS_DIR: weights_volume, CACHE_DIR: cache_volume},
              cpu=CPU_CORES, memory=MEMORY_MIB, timeout=900, startup_timeout=STARTUP_TIMEOUT_S,
              scaledown_window=LIVE_SCALEDOWN_S, max_containers=MAX_CONTAINERS)
def evaluate_one_on_h100(cfg: dict, meta: dict, per_eval_timeout_s: float) -> dict:
    """Modal GPU function: one configuration per call, used by the live cBO run."""
    if not os.path.exists(os.path.join(model_dir(), "config.json")):
        raise RuntimeError("weights missing from Volume")
    rec = _evaluate_one(cfg, meta, per_eval_timeout_s)
    cache_volume.commit()
    return rec
