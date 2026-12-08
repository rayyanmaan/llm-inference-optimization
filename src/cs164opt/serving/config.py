"""Load and validate configs/serving.yaml. Invalid experiment designs fail here, locally."""

from __future__ import annotations

import math
from itertools import product
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PATH = ROOT / "configs" / "serving.yaml"


class ConfigError(ValueError):
    """Raised when configs/serving.yaml describes an invalid experiment."""
    pass


def load_config(path: Path = DEFAULT_PATH) -> dict:
    """Read configs/serving.yaml and validate it before anything else uses it."""
    cfg = yaml.safe_load(Path(path).read_text())
    validate_config(cfg)
    return cfg


def decision_grid(cfg: dict) -> list[tuple[int, int]]:
    """All (s, b) pairs that vLLM accepts (b >= s). The b >= s rule is a KNOWN constraint
    taken from vLLM's own validation, so invalid pairs are never measured."""
    dv = cfg["decision_variables"]
    return [(s, b) for s, b in product(dv["max_num_seqs"], dv["max_num_batched_tokens"]) if b >= s]


def validate_config(cfg: dict) -> None:
    """Check the experimental design rules (fixed workload, closed loop, one GPU, budget caps)."""
    errors: list[str] = []
    w, eng, dv, st = cfg["workload"], cfg["engine_fixed"], cfg["decision_variables"], cfg["steady_state"]
    C = w["max_concurrency"]

    if len(cfg["model"]["revision"]) != 40:
        errors.append("model.revision must be a full 40-character commit hash")
    if eng["max_model_len"] < w["input_len"] + w["output_len"]:
        errors.append("max_model_len must hold input_len + output_len")
    if eng["enable_prefix_caching"]:
        errors.append("prefix caching must be OFF for controlled measurements")
    if not w["ignore_eos"] or w["range_ratio"] != 0.0:
        errors.append("output length must be fixed (ignore_eos true, range_ratio 0)")
    if w["request_rate"] != math.inf and str(w["request_rate"]) != "inf":
        errors.append("closed-loop design requires request_rate inf (concurrency-limited)")
    if max(dv["max_num_seqs"]) > C:
        errors.append(f"max_num_seqs above max_concurrency C={C} would be irrelevant (never reached)")
    if sorted(dv["max_num_seqs"]) != dv["max_num_seqs"] or sorted(dv["max_num_batched_tokens"]) != dv["max_num_batched_tokens"]:
        errors.append("decision-variable levels must be sorted ascending")
    if w["num_prompts"] - st["exclude_first"] - st["exclude_last"] < C:
        errors.append("steady-state window must keep at least C requests")
    if not cfg["hardware"]["gpu_final"].endswith("!"):
        errors.append('final GPU must use the exact form (e.g. "H100!") so Modal cannot substitute hardware')
    if cfg["hardware"]["max_gpus_at_once"] != 1 or cfg["modal"]["max_containers"] != 1:
        errors.append("exactly one GPU / container at a time")
    if cfg["modal"]["scaledown_window_s"] > 10:
        errors.append("scaledown window must stay short: idle containers are billed")
    b = cfg["budget"]
    if sum(b["phase_caps_usd"].values()) > b["total_cap_usd"] + 1e-9:
        errors.append("phase caps exceed the total cap")
    if b["total_cap_usd"] > 25.0:
        errors.append("total cap above the agreed $25 ceiling")
    if not decision_grid(cfg):
        errors.append("decision grid is empty")
    if errors:
        raise ConfigError("; ".join(errors))
