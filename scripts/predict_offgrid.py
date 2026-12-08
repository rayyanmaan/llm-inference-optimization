"""GP model of the measured serving surface: leave-one-out accuracy + PRE-REGISTERED off-grid predictions.

  .venv/bin/python scripts/predict_offgrid.py <processed_table.csv>

Three GPs (same Surrogate class as cBO; inputs = (log2 s, log2 b) scaled to [0,1]^2), fitted on every
individual hardware measurement:  T,  log TTFT_p95,  TPOT_p95.

1. Leave-one-CONFIGURATION-out on the grid: refit without all replicates of one configuration and
   predict it. This is an honest held-out accuracy estimate of the surrogate.
2. Off-grid predictions, written BEFORE any measurement of those configurations (provenance
   SURROGATE_PREDICTED). Candidates = configurations off the grid in s, in b, or in both, using
   geometric midpoints between adjacent grid levels (rounded to integers, b >= s). Two configurations are pre-registered by a fixed rule:
     (a) the predicted constrained optimum at the moderate SLO (max predicted T s.t. predicted
         p95 TTFT and TPOT within the SLO);
     (b) the predicted unconstrained maximum of T (tests interpolation on the near-optimal plateau).
Writes data/processed/serving/gp_<table>_loo.csv and gp_<table>_offgrid_predictions.json (never overwritten).
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from cs164opt.bayes_opt import Surrogate
from cs164opt.serving.config import ROOT, load_config


def fit_predict(train: pd.DataFrame, Xq: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> dict:
    """Fit three GPs (T, log TTFT, TPOT) on train and predict at the query configurations."""
    X = (np.log2(train[["max_num_seqs", "max_num_batched_tokens"]].to_numpy(float)) - lo) / (hi - lo)
    U = (np.log2(Xq) - lo) / (hi - lo)
    out = {}
    for name, y in [("T", train.output_throughput_ss.to_numpy()), ("log_ttft", np.log(train.p95_ttft_ms.to_numpy())),
                    ("tpot", train.p95_tpot_ms.to_numpy())]:
        mu, sd = Surrogate(2, seed=0, noise=True).fit(X, y).predict(U)
        out[name] = (mu, sd)
    return out


def main() -> None:
    """Leave-one-out accuracy check, then pre-register off-grid predictions (never overwritten)."""
    table_path = Path(sys.argv[1])
    t = pd.read_csv(table_path)
    t = t[t.status == "ok"]
    cfg = load_config()
    slo = cfg["slo_rule"]
    tt, tp = slo["ttft_ms"]["moderate"], slo["tpot_ms"]["moderate"]
    S = np.array(sorted(t.max_num_seqs.unique()), float)
    B = np.array(sorted(t.max_num_batched_tokens.unique()), float)
    lo, hi = np.log2([S.min(), B.min()]), np.log2([S.max(), B.max()])
    stem = table_path.stem
    loo_path = ROOT / "data/processed/serving" / f"gp_{stem}_loo.csv"
    pred_path = ROOT / "data/processed/serving" / f"gp_{stem}_offgrid_predictions.json"
    if loo_path.exists() or pred_path.exists():
        sys.exit("refusing to overwrite existing GP outputs")

    # 1. leave-one-configuration-out
    rows = []
    means = t.groupby(["max_num_seqs", "max_num_batched_tokens"]).agg(
        T=("output_throughput_ss", "mean"), ttft=("p95_ttft_ms", "mean"), tpot=("p95_tpot_ms", "mean")).reset_index()
    for _, c in means.iterrows():
        train = t[~((t.max_num_seqs == c.max_num_seqs) & (t.max_num_batched_tokens == c.max_num_batched_tokens))]
        p = fit_predict(train, np.array([[c.max_num_seqs, c.max_num_batched_tokens]]), lo, hi)
        rows.append({"s": int(c.max_num_seqs), "b": int(c.max_num_batched_tokens),
                     "T_meas": c["T"], "T_pred": p["T"][0][0], "T_sd": p["T"][1][0],
                     "ttft_meas": c.ttft, "ttft_pred": float(np.exp(p["log_ttft"][0][0])),
                     "tpot_meas": c.tpot, "tpot_pred": p["tpot"][0][0], "tpot_sd": p["tpot"][1][0]})
    loo = pd.DataFrame(rows)
    loo["T_rel_err"] = (loo.T_pred - loo.T_meas) / loo.T_meas
    loo["T_z"] = (loo.T_pred - loo.T_meas) / loo.T_sd
    loo["ttft_rel_err"] = (loo.ttft_pred - loo.ttft_meas) / loo.ttft_meas
    loo["tpot_rel_err"] = (loo.tpot_pred - loo.tpot_meas) / loo.tpot_meas
    loo.to_csv(loo_path, index=False)
    for col in ("T_rel_err", "ttft_rel_err", "tpot_rel_err"):
        print(f"LOO {col}: median |err| {loo[col].abs().median():.3f}, max |err| {loo[col].abs().max():.3f}")
    print(f"LOO T: fraction within ±2 sd {(loo.T_z.abs() <= 2).mean():.2f}")

    # 2. off-grid candidates and pre-registered predictions (model fitted on ALL data)
    s_mid = np.round(np.sqrt(S[:-1] * S[1:])).astype(int)
    b_mid = np.round(np.sqrt(B[:-1] * B[1:])).astype(int)
    # off-grid in s, in b, or in both (every candidate differs from all measured configurations)
    pairs = {(int(a), int(c)) for a in s_mid for c in B} | {(int(a), int(c)) for a in S for c in b_mid} \
        | {(int(a), int(c)) for a in s_mid for c in b_mid}
    cand = np.array(sorted((a, c) for a, c in pairs if c >= a), float)
    p = fit_predict(t, cand, lo, hi)
    T_mu, T_sd = p["T"]
    ttft_mu = np.exp(p["log_ttft"][0])
    tpot_mu, tpot_sd = p["tpot"]
    feas = (ttft_mu <= tt) & (tpot_mu <= tp)
    picks = {}
    if feas.any():
        i = int(np.argmax(np.where(feas, T_mu, -np.inf)))
        picks["moderate_slo_predicted_optimum"] = i
    picks["unconstrained_predicted_max_T"] = int(np.argmax(T_mu))
    grid_opt = means[(means.ttft <= tt) & (means.tpot <= tp)]
    record = {"source": "SURROGATE_PREDICTED", "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "table": str(table_path), "slo_moderate": {"ttft_ms": tt, "tpot_ms": tp},
              "grid_best_moderate_T": float(grid_opt["T"].max()) if len(grid_opt) else None,
              "predictions": []}
    for label, i in picks.items():
        record["predictions"].append({
            "label": label, "max_num_seqs": int(cand[i, 0]), "max_num_batched_tokens": int(cand[i, 1]),
            "T_mean": float(T_mu[i]), "T_sd": float(T_sd[i]), "p95_ttft_ms_median": float(ttft_mu[i]),
            "p95_tpot_ms_mean": float(tpot_mu[i]), "p95_tpot_ms_sd": float(tpot_sd[i]),
            "predicted_feasible_moderate": bool(feas[i])})
    with pred_path.open("x") as f:
        json.dump(record, f, indent=1)
    print(json.dumps(record["predictions"], indent=1))
    print(f"grid best under moderate SLO: {record['grid_best_moderate_T']}")


if __name__ == "__main__":
    main()
