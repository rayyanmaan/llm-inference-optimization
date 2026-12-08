"""Exact SLO sensitivity on the measured grid (replicate means): re-solve max T s.t. SLOs.

  .venv/bin/python scripts/analyze_slo.py <processed_table.csv>

On a finite configuration set the optimal value T*(tau_TTFT, tau_TPOT) is a
non-decreasing STEP function, so "derivatives" are replaced by their discrete analogue:
  * a constraint is BINDING at (tau) if dropping it strictly increases T*
    (= a positive "price"; the discrete counterpart of a positive KKT multiplier);
  * the throughput price of tightening is reported as a finite difference over SLO steps.
Writes data/processed/serving/slo_sensitivity_<table>.csv (9 approved SLO pairs + fine sweep)
and figures/fig2_serving_surface.{pdf,png}, figures/fig4_slo_frontier.{pdf,png}.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cs164opt.serving.config import ROOT, load_config

LEVELS = ("strict", "moderate", "relaxed")


def means(table: pd.DataFrame) -> pd.DataFrame:
    """Replicate means (and spread) per configuration."""
    ok = table[table.status == "ok"]
    return ok.groupby(["max_num_seqs", "max_num_batched_tokens"]).agg(
        T=("output_throughput_ss", "mean"), T_sd=("output_throughput_ss", "std"),
        ttft=("p95_ttft_ms", "mean"), tpot=("p95_tpot_ms", "mean"), n=("output_throughput_ss", "size")).reset_index()


def solve(m: pd.DataFrame, ttft: float, tpot: float) -> dict:
    """Exact re-solve: best feasible configuration by replicate mean for one SLO pair."""
    f = m[(m.ttft <= ttft) & (m.tpot <= tpot)]
    if f.empty:
        return {"T_star": np.nan, "s": np.nan, "b": np.nan, "n_feasible": 0}
    best = f.loc[f["T"].idxmax()]
    # near-optimal set: feasible configs within 1% of T* (plateau width)
    return {"T_star": best["T"], "s": int(best.max_num_seqs), "b": int(best.max_num_batched_tokens),
            "n_feasible": len(f), "n_within_1pct": int((f["T"] >= 0.99 * best["T"]).sum()),
            "ttft_slack": 1 - best.ttft / ttft, "tpot_slack": 1 - best.tpot / tpot}


def binding(m: pd.DataFrame, ttft: float, tpot: float) -> tuple[bool, bool]:
    """Is each constraint binding? (dropping it would strictly raise T*)."""
    base = solve(m, ttft, tpot)["T_star"]
    base = -np.inf if np.isnan(base) else base
    no_ttft, no_tpot = solve(m, np.inf, tpot)["T_star"], solve(m, ttft, np.inf)["T_star"]
    return (bool(np.nan_to_num(no_ttft, nan=-np.inf) > base + 1e-9),
            bool(np.nan_to_num(no_tpot, nan=-np.inf) > base + 1e-9))


def main() -> None:
    """Re-solve for the 9 approved SLO pairs plus a fine TPOT sweep; write CSV and figures."""
    table_path = Path(sys.argv[1])
    cfg = load_config()
    r = cfg["slo_rule"]
    m = means(pd.read_csv(table_path))
    rows = []
    for a in LEVELS:
        for b in LEVELS:
            res = solve(m, r["ttft_ms"][a], r["tpot_ms"][b])
            bt, bp = binding(m, r["ttft_ms"][a], r["tpot_ms"][b])
            rows.append({"kind": "approved", "ttft_level": a, "tpot_level": b, "ttft_slo_ms": r["ttft_ms"][a],
                         "tpot_slo_ms": r["tpot_ms"][b], **res, "ttft_binding": bt, "tpot_binding": bp})
    # fine sweep for the frontier figure
    tpots = np.linspace(7.0, 36.0, 300)       # TPOT is the binding constraint at the approved levels
    for tt in (r["ttft_ms"]["strict"], r["ttft_ms"]["moderate"], r["ttft_ms"]["relaxed"], np.inf):
        for tp in tpots:
            res = solve(m, tt, tp)
            bt, bp = binding(m, tt, tp)
            rows.append({"kind": "sweep", "ttft_slo_ms": tt, "tpot_slo_ms": tp, **res,
                         "ttft_binding": bt, "tpot_binding": bp})
    out = pd.DataFrame(rows)
    path = ROOT / "data" / "processed" / "serving" / f"slo_sensitivity_{table_path.stem}.csv"
    if path.exists():
        sys.exit(f"refusing to overwrite {path}")
    out.to_csv(path, index=False)
    pd.set_option("display.width", 200)
    print(out[out.kind == "approved"].drop(columns="kind").round(3).to_string(index=False))
    print("\nper-config replicate spread (n>1):")
    print(m[m.n > 1][["max_num_seqs", "max_num_batched_tokens", "n", "T", "T_sd"]].round(1).to_string(index=False))
    figures(m, out, r)


def figures(m: pd.DataFrame, out: pd.DataFrame, r: dict) -> None:
    """Figure 2 (measured surfaces) and Figure 4 (T* staircase over the TPOT limit)."""
    S = sorted(m.max_num_seqs.unique()); B = sorted(m.max_num_batched_tokens.unique())
    grid = m.pivot(index="max_num_seqs", columns="max_num_batched_tokens", values="T").reindex(index=S, columns=B)
    tt, tp = r["ttft_ms"]["moderate"], r["tpot_ms"]["moderate"]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), constrained_layout=True)
    for ax, (col, title, unit) in zip(axes, [("T", "(a) throughput T", "tok/s"),
                                             ("ttft", "(b) p95 TTFT", "s"), ("tpot", "(c) p95 TPOT", "ms")]):
        v = m.pivot(index="max_num_seqs", columns="max_num_batched_tokens", values=col).reindex(index=S, columns=B)
        v = v / 1000 if col == "ttft" else v
        cmap = "Blues" if col == "T" else "Oranges"
        im = ax.imshow(v.values, origin="lower", cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(B)), [str(b) for b in B], fontsize=7)
        ax.set_yticks(range(len(S)), [str(s) for s in S], fontsize=7)
        ax.set_xlabel("max_num_batched_tokens b"); ax.set_ylabel("max_num_seqs s")
        ax.set_title(f"{title} [{unit}]", fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.85)
        for i, s in enumerate(S):
            for j, b in enumerate(B):
                row = m[(m.max_num_seqs == s) & (m.max_num_batched_tokens == b)].iloc[0]
                feas = row.ttft <= tt and row.tpot <= tp
                if feas:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="#111111", lw=1.6))
    opt = out[(out.kind == "approved") & (out.ttft_level == "moderate") & (out.tpot_level == "moderate")].iloc[0]
    if not np.isnan(opt.T_star):
        axes[0].plot(B.index(opt.b), S.index(opt.s), marker="*", ms=14, color="#ffd43b", mec="#111111")
    fig.suptitle("Measured H100 response surfaces (replicate means); outlined = feasible under the moderate SLO "
                 f"(TTFT ≤ {tt/1000:.1f} s, TPOT ≤ {tp:.1f} ms); ★ = constrained optimum", fontsize=9)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"fig2_serving_surface.{ext}", dpi=200)
    plt.close(fig)

    # Fig 4: one staircase (TTFT unconstrained) labelled with the optimal (s, b); below it, the TPOT range in
    # which each TTFT level leaves a non-empty feasible set (above that range T* equals the black staircase).
    fig, (ax, axb) = plt.subplots(2, 1, figsize=(6.4, 4.2), sharex=True, constrained_layout=True,
                                  gridspec_kw={"height_ratios": [3.2, 1]})
    sw = out[out.kind == "sweep"]
    free = sw[np.isinf(sw.ttft_slo_ms)]
    ax.step(free.tpot_slo_ms, free.T_star, where="post", color="#1f4e8c", lw=2.2)
    steps = free.dropna(subset=["T_star"]).drop_duplicates("T_star")
    for j, (_, st) in enumerate(steps.iterrows()):
        last = j == len(steps) - 1
        ax.annotate(f"({int(st.s)}, {int(st.b)})", (st.tpot_slo_ms, st.T_star), xytext=(14 if last else 3, 4 if last else -11),
                    textcoords="offset points", fontsize=7.5, color="#333333", va="top" if not last else "bottom")
    for lvl in LEVELS:
        for a_ in (ax, axb):
            a_.axvline(r["tpot_ms"][lvl], color="#bbbbbb", lw=1, ls=":", zorder=0)
        ax.text(r["tpot_ms"][lvl], 1.0, f"{lvl} ", transform=ax.get_xaxis_transform(), fontsize=7,
                color="#888888", ha="right", va="top")
    ax.set_ylabel("max feasible throughput T* [tok/s]")
    ax.set_title("Re-solving under different SLOs (exact, measured grid); label = optimal (s, b)", fontsize=9.5)
    ax.grid(alpha=0.25, lw=0.6); ax.spines[["top", "right"]].set_visible(False)
    xmax = float(sw.tpot_slo_ms.max())
    for i, lvl in enumerate(LEVELS):
        d = sw[(sw.ttft_slo_ms == r["ttft_ms"][lvl]) & sw.T_star.notna()]
        start = float(d.tpot_slo_ms.min()) if len(d) else np.nan
        if np.isfinite(start):
            axb.barh(i, xmax - start, left=start, height=0.55, color="#4292c6", edgecolor="none")
            axb.text(start + 0.4, i, f"from {start:.1f} ms", ha="left", va="center", fontsize=7.5, color="white")
    axb.set_yticks(range(len(LEVELS)), [f"TTFT ≤ {r['ttft_ms'][l]/1000:.1f} s" for l in LEVELS], fontsize=7.5)
    axb.set_xlabel("TPOT SLO τ_TPOT [ms]")
    axb.set_title("feasible set non-empty (T* then equals the curve above)", fontsize=8, loc="left")
    axb.spines[["top", "right"]].set_visible(False)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"fig4_slo_frontier.{ext}", dpi=200)
    plt.close(fig)


def figures_only(table_path: Path) -> None:
    """Redraw figures from the saved sensitivity CSV (no recomputation, no overwrite of data)."""
    cfg = load_config()
    m = means(pd.read_csv(table_path))
    out = pd.read_csv(ROOT / "data" / "processed" / "serving" / f"slo_sensitivity_{table_path.stem}.csv")
    figures(m, out, cfg["slo_rule"])

if __name__ == "__main__":
    if "--figures-only" in sys.argv:
        figures_only(Path(sys.argv[1]))
    else:
        main()
