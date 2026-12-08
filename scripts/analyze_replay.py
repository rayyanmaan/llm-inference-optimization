"""Analyze an offline replay run (data/processed/replay/<run_id>/): reads only, writes new files.

  .venv/bin/python scripts/analyze_replay.py [run_dir]

Scoring (fair-comparison protocol), after k unique evaluations:
  * recommendation = best OBSERVED feasible configuration so far;
  * success_k      = the recommendation is TRULY feasible (replicate means) and within 5% of T*;
  * rel_regret_k   = (T* - T_true(rec)) / T*, set to 1 when there is no recommendation or the
                     recommendation is truly infeasible (a feasible-looking draw of an infeasible config);
  * false_feasible = a recommendation exists but is truly infeasible.
For SLOs whose true feasible set is empty, the correct answer is "nothing feasible":
we report how often each method falsely claims a feasible configuration.

Writes summary.csv (per SLO x method x k) and figures/fig3_replay.{pdf,png} (headline SLO + overview).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"cbo": "#257de0", "nm": "#00b894", "de": "#f47230", "random": "#8a8a8a"}
LABELS = {"cbo": "cBO", "nm": "Nelder-Mead", "de": "DE", "random": "random search"}
HEADLINE = "ttft-moderate/tpot-moderate"


def load(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read every per-SLO replay CSV and the ground-truth table."""
    runs = pd.concat([pd.read_csv(p) for p in sorted(run_dir.glob("slo_*.csv"))], ignore_index=True)
    truth = pd.read_csv(run_dir / "truth.csv")
    return runs, truth


def score(runs: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Mark each step as success / false feasible and compute scored regret."""
    tstar = truth[truth.feasible].groupby("slo").T_mean.max()
    r = runs.copy()
    r["k"] = r["eval"]                                       # eval is already 1-based
    r["T_star"] = r.slo.map(tstar)                                    # NaN when nothing is feasible
    has_rec = r.get("rec_s").notna() if "rec_s" in r else pd.Series(False, index=r.index)
    truly = r.get("rec_truly_feasible", pd.Series(False, index=r.index)).fillna(False).astype(bool)
    r["false_feasible"] = has_rec & ~truly
    r["rel_regret_scored"] = np.where(has_rec & truly, r.rel_regret, 1.0)
    r["success"] = has_rec & truly & (r.rel_regret <= 0.05)
    return r


def summarize(r: pd.DataFrame) -> pd.DataFrame:
    """Aggregate over seeds: success rate, regret quantiles, evaluations to reach 5% of T*."""
    g = r.groupby(["slo", "method", "k"])
    s = g.agg(median_rel_regret=("rel_regret_scored", "median"),
              q25=("rel_regret_scored", lambda x: x.quantile(0.25)),
              q75=("rel_regret_scored", lambda x: x.quantile(0.75)),
              p_success=("success", "mean"), p_false_feasible=("false_feasible", "mean"),
              n=("seed", "nunique")).reset_index()
    # evaluations to reach success (first k with success), per seed; censored = never within budget
    first = r[r.success].groupby(["slo", "method", "seed"]).k.min()
    seeds = r.groupby(["slo", "method"]).seed.nunique()
    e = first.groupby(["slo", "method"]).agg(["median", "count"]).rename(columns={"median": "median_k_to_5pct",
                                                                               "count": "n_reached"})
    e = e.join(seeds.rename("n_seeds"), how="right").fillna({"n_reached": 0})
    e["frac_reached"] = e.n_reached / e.n_seeds
    return s.merge(e.reset_index(), on=["slo", "method"], how="left")


def figure(summary: pd.DataFrame, truth: pd.DataFrame, out_stem: Path) -> None:
    """Figure 3: (a) success rate vs budget at the headline SLO, (b) success at k = 10 for every SLO."""
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5), constrained_layout=True)
    h = summary[summary.slo == HEADLINE]
    a = axes[0]
    for m in ["cbo", "nm", "de", "random"]:
        d = h[h.method == m].sort_values("k")
        a.plot(d.k, d.p_success, color=COLORS[m], lw=2, label=LABELS[m],
               ls=":" if m == "random" else "-")
    a.set_xlabel("unique configurations measured (evaluations)")
    a.set_ylabel("P(feasible and within 5% of $T^*$)")
    a.set_ylim(-0.02, 1.02)
    a.set_title("(a) Moderate SLO: success rate vs. budget", fontsize=10)
    a.legend(frameon=False, fontsize=8, loc="lower right")
    # (b) success rate at a fixed budget for every SLO with a non-empty feasible set
    #     (a fixed-k rate counts never-successful seeds correctly; a median-of-reached would not)
    b = axes[1]
    k_fix = 10
    slos = [s for s in sorted(summary.slo.unique()) if truth[(truth.slo == s) & truth.feasible].shape[0] > 0]
    x = np.arange(len(slos))
    for i, m in enumerate(["cbo", "nm", "de", "random"]):
        d = summary[(summary.method == m) & (summary.k == k_fix)].set_index("slo").reindex(slos)
        b.bar(x + (i - 1.5) * 0.2, d.p_success, width=0.18, color=COLORS[m], label=LABELS[m],
              hatch="//" if m == "random" else None, edgecolor="white", linewidth=0)
    nfeas = [int(truth[(truth.slo == s) & truth.feasible].shape[0]) for s in slos]
    b.set_xticks(x, [s.replace("ttft-", "TTFT ").replace("/tpot-", "\nTPOT ") + f"\n|F|={n}" for s, n in zip(slos, nfeas)],
                 fontsize=7)
    b.set_ylabel(f"P(success) after {k_fix} evaluations")
    b.set_ylim(0, 1.05)
    b.set_title(f"(b) All SLOs with a non-empty feasible set, k = {k_fix}", fontsize=10)
    for ax in axes:
        ax.grid(alpha=0.25, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    for ext in ("pdf", "png"):
        fig.savefig(out_stem.with_suffix(f".{ext}"), dpi=200)
    plt.close(fig)


def main() -> None:
    """Score one replay run, write summary.csv and Figure 3, print key tables."""
    run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted((ROOT / "data/processed/replay").glob("*/truth.csv"))[-1].parent
    runs, truth = load(run_dir)
    r = score(runs, truth)
    summary = summarize(r)
    out = run_dir / "summary.csv"
    if out.exists():
        sys.exit(f"refusing to overwrite {out}")
    summary.to_csv(out, index=False)
    figure(summary, truth, ROOT / "figures" / "fig3_replay")
    pd.set_option("display.width", 220)
    print("feasible-set size per SLO:", truth.groupby("slo").feasible.sum().to_dict())
    per = summary.drop_duplicates(["slo", "method"])[["slo", "method", "median_k_to_5pct", "frac_reached"]]
    print(per.to_string(index=False))
    for k in (5, 10, 15, 25):
        d = summary[summary.k == k].pivot(index="slo", columns="method", values="p_success").round(2)
        print(f"\nP(success) at k={k}\n{d.to_string()}")
    ff = summary[summary.k == summary.k.max()].pivot(index="slo", columns="method", values="p_false_feasible").round(2)
    print(f"\nP(false feasible claim) at final k\n{ff.to_string()}")


if __name__ == "__main__":
    main()
