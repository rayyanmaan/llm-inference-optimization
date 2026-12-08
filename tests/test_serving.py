"""Stage 6 tests. All local: SYNTHETIC data only, no Modal calls, no GPU."""

import copy
import importlib
import sys

import numpy as np
import pandas as pd
import pytest

from cs164opt.serving import cost
from cs164opt.serving.config import ROOT, ConfigError, decision_grid, load_config, validate_config
from cs164opt.serving.fake_data import SYNTHETIC_SOURCE, fake_bench_result
from cs164opt.serving.oracle import SLO, ServingOracle
from cs164opt.serving.parse import ParseError, goodput, parse_bench_result
from cs164opt.serving.replay import METHODS, run_method
from cs164opt.serving.schema import HARDWARE, SYNTHETIC, SchemaError, validate_raw_record

CFG = load_config()


# --- configuration -------------------------------------------------------------

def test_config_is_valid_and_grid_respects_known_constraint():
    grid = decision_grid(CFG)
    assert grid and all(b >= s for s, b in grid)
    assert len(grid) == len(CFG["decision_variables"]["max_num_seqs"]) * len(CFG["decision_variables"]["max_num_batched_tokens"])


@pytest.mark.parametrize("mutate, message", [
    (lambda c: c["engine_fixed"].update(enable_prefix_caching=True), "prefix caching"),
    (lambda c: c["workload"].update(max_concurrency=64), "irrelevant"),
    (lambda c: c["hardware"].update(gpu_final="H100"), "exact form"),
    (lambda c: c["budget"].update(total_cap_usd=30.0), "25"),
    (lambda c: c["modal"].update(scaledown_window_s=300), "scaledown"),
    (lambda c: c["workload"].update(ignore_eos=False), "fixed"),
])
def test_config_validation_rejects_unsafe_designs(mutate, message):
    bad = copy.deepcopy(CFG)
    mutate(bad)
    with pytest.raises(ConfigError, match=message):
        validate_config(bad)


# --- cost guards -----------------------------------------------------------------

def test_budget_guard_refuses_over_cap(tmp_path):
    ledger = tmp_path / "ledger.csv"
    cost.check_budget(CFG, "pilot", 2.5, 8, ledger=ledger)              # fits
    with pytest.raises(cost.BudgetError, match="phase cap"):
        cost.check_budget(CFG, "pilot", 3.5, 8, ledger=ledger)
    with pytest.raises(cost.BudgetError, match="per-invocation"):
        cost.check_budget(CFG, "pilot", 1.0, 9, ledger=ledger)
    cost.record_spend("grid", "x", "H100", 3600, 12.9, ledger=ledger)
    cost.record_spend("smoke", "y", "L40S", 600, 0.9, ledger=ledger)
    cost.record_spend("pilot", "z", "H100", 600, 2.9, ledger=ledger)
    with pytest.raises(cost.BudgetError, match="phase cap"):
        cost.check_budget(CFG, "pilot", 0.2, 1, ledger=ledger)
    assert cost.ledger_total(ledger) == pytest.approx(16.7)
    # Phase caps sum to $22 < $25, so the total cap binds only if it is lowered (or
    # spending is recorded outside the phases); check that it is enforced independently.
    tight = copy.deepcopy(CFG)
    tight["budget"]["total_cap_usd"] = 20.0
    with pytest.raises(cost.BudgetError, match="total cap"):
        cost.check_budget(tight, "live_and_validation", 4.5, 10, ledger=ledger)


def test_cost_rate_uses_published_prices():
    rate = cost.cost_per_second(CFG, "H100!")
    assert rate == pytest.approx(0.001192 + 4 * 0.0000131 + 32 * 0.00000222)
    assert 4.0 < rate * 3600 < 5.0   # ~$4.5/hour including CPU and memory


# --- parser (on SYNTHETIC vLLM-format output) -----------------------------------------

def _fake(s=64, b=2048, C=64, n=512):
    """One synthetic benchmark result with default settings."""
    return fake_bench_result(s, b, num_prompts=n, max_concurrency=C, input_len=1024, output_len=256, seed=0)


@pytest.mark.parametrize("n", [256, 512, 4096])
def test_parser_metrics_and_littles_law_on_closed_loop(n):
    """Little's law (C = X * E2E) must hold even for SHORT runs: the token-overlap
    throughput estimator has no edge bias (the old completion-count one was ~14% off at n=512)."""
    raw = _fake(n=n)
    m = parse_bench_result(raw, exclude_first=64, exclude_last=64, max_concurrency=64)
    assert m["n_kept"] == n - 128
    assert m["littles_law_ratio"] == pytest.approx(1.0, abs=0.03)
    assert m["p95_tpot_ms"] >= m["p50_tpot_ms"] > 0
    assert m["output_throughput_ss"] > 0


def test_parser_requires_detailed_fields():
    raw = _fake()
    del raw["ttfts"]
    with pytest.raises(ParseError, match="save-detailed"):
        parse_bench_result(raw, 64, 64, 64)


def test_queueing_shows_up_in_ttft_when_s_below_concurrency():
    small_s = parse_bench_result(_fake(s=16, C=64), 64, 64, 64)
    large_s = parse_bench_result(_fake(s=64, C=64), 64, 64, 64)
    assert small_s["p95_ttft_ms"] > large_s["p95_ttft_ms"]


def test_goodput_is_a_fraction_and_monotone_in_slo():
    raw = _fake()
    tight, loose = goodput(raw, 64, 64, 50, 5), goodput(raw, 64, 64, 1e6, 1e6)
    assert 0.0 <= tight <= loose == 1.0


# --- raw schema --------------------------------------------------------------------

def _raw_record(source=HARDWARE, s=16, b=512):
    """Minimal valid raw record for schema tests."""
    return {"schema_version": 1, "source": source, "experiment_id": "e", "phase": "pilot", "eval_id": "i",
            "timestamp_utc": "t", "config": {"max_num_seqs": s, "max_num_batched_tokens": b},
            "engine_fixed": {}, "workload": {}, "model": {}, "software": {}, "hardware": {}, "modal": {},
            "timings": {}, "server_info": {}, "status": "ok", "error": None, "bench_result": {"x": 1}}


def test_raw_schema_validation():
    validate_raw_record(_raw_record())
    with pytest.raises(SchemaError, match="b >= s"):
        validate_raw_record(_raw_record(s=64, b=32))
    with pytest.raises(SchemaError, match="source"):
        validate_raw_record(_raw_record(source="made_up"))


# --- replay oracle (SYNTHETIC grid) -------------------------------------------------------

@pytest.fixture(scope="module")
def synthetic_table():
    """Processed table built from synthetic results (2 replicates per configuration)."""
    rows = []
    for s in (16, 32, 64, 128):
        for b in (512, 2048, 8192):
            for rep in range(2):
                raw = fake_bench_result(s, b, num_prompts=384, max_concurrency=128, input_len=1024,
                                        output_len=256, seed=rep)
                m = parse_bench_result(raw, 64, 64, 128)
                rows.append({"source": SYNTHETIC, "max_num_seqs": s, "max_num_batched_tokens": b,
                             "replicate": rep, "status": "ok", "output_throughput_ss": m["output_throughput_ss"],
                             "p95_ttft_ms": m["p95_ttft_ms"], "p95_tpot_ms": m["p95_tpot_ms"]})
    return pd.DataFrame(rows)


def _slo(table):
    """A 'moderate' SLO at the median latencies of a table."""
    return SLO("moderate", ttft_ms=float(table.p95_ttft_ms.median()), tpot_ms=float(table.p95_tpot_ms.median()))


def test_oracle_refuses_synthetic_unless_allowed_and_never_mixes(synthetic_table):
    with pytest.raises(ValueError, match="HARDWARE_MEASURED"):
        ServingOracle(synthetic_table, _slo(synthetic_table), np.random.default_rng(0))
    mixed = synthetic_table.copy()
    mixed.loc[0, "source"] = HARDWARE
    with pytest.raises(ValueError, match="never mix"):
        ServingOracle(mixed, _slo(synthetic_table), np.random.default_rng(0), allow_synthetic=True)


def test_oracle_snap_truth_and_consistent_replicate(synthetic_table):
    o = ServingOracle(synthetic_table, _slo(synthetic_table), np.random.default_rng(0), allow_synthetic=True)
    assert o.config_of(o.snap(np.log2([60, 1900]))) == (64, 2048)
    p = o.problem()
    x = o.snap(np.log2([64, 2048]))
    f, g = p.objective(x), p.constraints(x)          # one evaluation: same replicate for f and g
    rows = synthetic_table[(synthetic_table.max_num_seqs == 64) & (synthetic_table.max_num_batched_tokens == 2048)]
    match = rows[np.isclose(-rows.output_throughput_ss / o.t_scale, f)]
    assert len(match) == 1 and np.isclose(match.p95_ttft_ms.iloc[0] / o.slo.ttft_ms - 1, g[0])
    opt = o.optimum()
    assert opt is not None and opt.feasible
    t = o.truth()
    assert opt.T_mean == t[t.feasible].T_mean.max()


@pytest.mark.parametrize("method", METHODS)
def test_replay_runs_every_method_and_scores_against_truth(synthetic_table, method):
    o = ServingOracle(synthetic_table, _slo(synthetic_table), np.random.default_rng(1), allow_synthetic=True)
    trace = run_method(method, o, budget=8, seed=0)
    assert len(trace) == 8
    assert set(trace.data_source) == {SYNTHETIC_SOURCE}
    assert len(set(zip(trace.s, trace.b))) == 8                  # memoized: 8 distinct configurations
    final = trace.iloc[-1]
    if final.get("rec_truly_feasible", False):
        assert final.regret >= 0


# --- Modal app: static checks only (import defines objects; nothing runs) --------------------

def test_modal_app_constants_match_config():
    sys.path.insert(0, str(ROOT))
    m = importlib.import_module("serving.modal_app")
    assert m.MODEL_ID == CFG["model"]["id"] and m.MODEL_REVISION == CFG["model"]["revision"]
    assert m.VLLM_VERSION == CFG["software"]["vllm"]
    assert m.GPU_FINAL == CFG["hardware"]["gpu_final"] == "H100!"
    assert m.GPU_SMOKE == CFG["hardware"]["gpu_smoke"]
    assert m.SCALEDOWN_WINDOW_S == CFG["modal"]["scaledown_window_s"]
    assert m.MAX_CONTAINERS == CFG["modal"]["max_containers"] == 1
    assert m.FUNCTION_TIMEOUT_S == CFG["modal"]["function_timeout_s"]
    assert m.APP_NAME == CFG["modal"]["app_name"]
    assert (m.CPU_CORES, m.MEMORY_MIB // 1024) == (CFG["budget"]["container"]["cpu_cores"], CFG["budget"]["container"]["memory_gib"])


def test_modal_commands_carry_the_controlled_settings():
    sys.path.insert(0, str(ROOT))
    m = importlib.import_module("serving.modal_app")
    serve = m._serve_command(64, 2048, CFG["engine_fixed"])
    for flag in ["--no-enable-prefix-caching", "--enable-chunked-prefill", "--max-num-seqs", "--max-num-batched-tokens"]:
        assert flag in serve
    assert serve[serve.index("--generation-config") + 1] == "vllm"
    bench = m._bench_command(CFG["workload"], "/tmp/r", "x.json")
    for flag in ["--ignore-eos", "--save-detailed", "--save-result"]:
        assert flag in bench
    assert bench[bench.index("--max-concurrency") + 1] == str(CFG["workload"]["max_concurrency"])
    assert bench[bench.index("--endpoint") + 1] == "/v1/completions"     # raw completions: no chat template
    assert bench[bench.index("--request-rate") + 1] == "inf"


def test_grid_sessions_cover_grid_once_with_sentinels():
    sys.path.insert(0, str(ROOT / "scripts"))
    g = importlib.import_module("run_gpu_phase")
    seen = []
    for k in range(1, g.GRID_SESSIONS + 1):
        configs, _ = g.plan("grid", CFG, k)
        pairs = [(c["max_num_seqs"], c["max_num_batched_tokens"]) for c in configs]
        assert pairs[0] == pairs[-1] == g.SENTINEL                   # drift check at both ends of every session
        assert all(c["predicted_s"] > 0 for c in configs)
        seen += pairs[1:-1]
    assert sorted(seen) == sorted(decision_grid(CFG))               # disjoint sessions, whole grid exactly once
    assert g.predicted_eval_seconds(16) > g.predicted_eval_seconds(256)


def test_validation_plan_allows_offgrid_but_stays_in_box(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    g = importlib.import_module("run_gpu_phase")
    monkeypatch.setattr(g, "validation_pairs", lambda stem: [(256, 512), (157, 512), (256, 1448)])
    configs, _ = g.plan("live_and_validation", CFG, 1, "x")
    assert {(c["max_num_seqs"], c["max_num_batched_tokens"]) for c in configs} == {(256, 512), (157, 512), (256, 1448)}
    assert configs[0]["eval_id"].startswith("validation1-")
    monkeypatch.setattr(g, "validation_pairs", lambda stem: [(300, 512)])        # outside the box
    with pytest.raises(SystemExit):
        g.plan("live_and_validation", CFG, 1, "x")
    with pytest.raises(SystemExit):                                               # grid phases stay on the grid
        monkeypatch.setattr(g, "frontier_replicate_pairs", lambda: [(157, 512)])
        g.plan("grid", CFG, 4)
