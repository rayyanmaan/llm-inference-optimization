"""Figure B: how well the GP surrogate predicts real measurements.

  .venv/bin/python scripts/plot_gp_validation.py

Panel (a): throughput. Panel (b): p95 TPOT, with the moderate SLO limit marked.
Two kinds of points:
  * leave-one-out on the grid: each configuration predicted by a GP fitted without it
    (data/processed/serving/gp_<table>_loo.csv);
  * the two off-grid configurations whose predictions were saved BEFORE they were measured
    (gp_<table>_offgrid_predictions.json), against the mean of their two validation runs
    (data/raw/validation*/).
Error bars are +-2 predicted standard deviations. Writes figures/figB_gp_validation.{pdf,png}.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cs164opt.serving.config import ROOT, load_config
from cs164opt.serving.parse import parse_bench_result

STEM = "grid4-20261207T153140Z_table"
GRID_COLOR, NEW_COLOR, TEXT = "#257de0", "#f47230", "#333333"


def offgrid_points(C: int) -> pd.DataFrame:
    """Pre-registered predictions joined with the mean of their measured validation runs."""
    pred = json.loads((ROOT / "data/processed/serving" / f"gp_{STEM}_offgrid_predictions.json").read_text())
    rows = []
    for p in pred["predictions"]:
        s, b = p["max_num_seqs"], p["max_num_batched_tokens"]
        runs = []
        for f in sorted((ROOT / "data/raw").glob("validation*/*.json")):
            rec = json.loads(f.read_text())
            if rec["status"] == "ok" and (rec["config"]["max_num_seqs"], rec["config"]["max_num_batched_tokens"]) == (s, b):
                runs.append(parse_bench_result(rec["bench_result"], C, C, C))
        rows.append({"s": s, "b": b, "T_pred": p["T_mean"], "T_sd": p["T_sd"],
                     "tpot_pred": p["p95_tpot_ms_mean"], "tpot_sd": p["p95_tpot_ms_sd"],
                     "T_meas": np.mean([r["output_throughput_ss"] for r in runs]),
                     "tpot_meas": np.mean([r["p95_tpot_ms"] for r in runs])})
    return pd.DataFrame(rows)


def main() -> None:
    """Draw both panels from saved files only."""
    cfg = load_config()
    C = cfg["workload"]["max_concurrency"]
    loo = pd.read_csv(ROOT / "data/processed/serving" / f"gp_{STEM}_loo.csv")
    new = offgrid_points(C)
    tpot_limit = cfg["slo_rule"]["tpot_ms"]["moderate"]

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), constrained_layout=True)
    panels = [("T", "throughput [tokens/s]", "(a) Throughput"), ("tpot", "p95 TPOT [ms]", "(b) Time per output token")]
    for ax, (col, unit, title) in zip(axes, panels):
        lo = min(loo[f"{col}_meas"].min(), loo[f"{col}_pred"].min()) * 0.9
        hi = max(loo[f"{col}_meas"].max(), loo[f"{col}_pred"].max()) * 1.05
        ax.plot([lo, hi], [lo, hi], color="#bbbbbb", lw=1, zorder=0)          # perfect prediction
        ax.errorbar(loo[f"{col}_meas"], loo[f"{col}_pred"], yerr=2 * loo[f"{col}_sd"], fmt="o", ms=4,
                    color=GRID_COLOR, ecolor=GRID_COLOR, elinewidth=0.8, alpha=0.8,
                    label="grid, leave-one-out (42)")
        ax.errorbar(new[f"{col}_meas"], new[f"{col}_pred"], yerr=2 * new[f"{col}_sd"], fmt="s", ms=7,
                    color=NEW_COLOR, ecolor=NEW_COLOR, elinewidth=1.2, mec="white",
                    label="new configurations, predicted before measuring (2)")
        for _, r in new.iterrows():
            left = r.s == 256  # the top-right point is labelled on its left so it stays inside the axes
            ax.annotate(f"({int(r.s)}, {int(r.b)})", (r[f"{col}_meas"], r[f"{col}_pred"]),
                        xytext=(-8 if left else 8, -12), ha="right" if left else "left",
                        textcoords="offset points", fontsize=7.5, color=TEXT)
        if col == "tpot":
            for f in (ax.axvline, ax.axhline):
                f(tpot_limit, color="#999999", lw=1, ls=":")
            ax.text(tpot_limit, hi, f" moderate limit {tpot_limit:.1f} ms", fontsize=7, color="#777777",
                    va="top", ha="left")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel(f"measured {unit}"); ax.set_ylabel(f"GP prediction {unit}")
        ax.set_title(title, fontsize=10, loc="left")
        ax.grid(alpha=0.25, lw=0.6); ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower right")
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"figB_gp_validation.{ext}", dpi=200)
    plt.close(fig)
    print(new.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
