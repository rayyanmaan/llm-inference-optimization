"""Figure 1 and the benchmark summary tables, built only from saved Stage 5 data.

Usage: uv run python scripts/make_benchmark_figures.py [run_dir]
(defaults to the most recent directory in data/processed/benchmarks/)

Outputs:
  figures/fig1_benchmarks.pdf / .png
  data/processed/benchmarks/<run_id>/summary_by_budget.csv
  data/processed/benchmarks/<run_id>/kkt_table.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cs164opt.problems import KKT_SWITCH_TAU, kkt_analytic_solution

ROOT = Path(__file__).resolve().parents[1]

# Palette validated with the dataviz skill's checker (3 hues, all-pairs CVD-safe);
# random search is the neutral baseline, NM variants share a hue (same algorithm).
STYLE = {
    "cbo":        dict(color="#257de0", ls="-",  label="Constrained BO"),
    "de":         dict(color="#f47230", ls="-",  label="Differential Evolution"),
    "nm_restart": dict(color="#00b894", ls="-",  label="Nelder-Mead"),
    "nm_local":   dict(color="#00b894", ls="--", label="Nelder-Mead (single run)"),
    "random":     dict(color="#8a8a8a", ls=":",  label="Random search"),
}
ORDER = ["cbo", "de", "nm_restart", "nm_local", "random"]
TEXT, GRID = "#191919", "#e6e6e6"
SUCCESS = {"rosenbrock": 1e-4, "rastrigin": 0.5}  # Rastrigin: f < 0.5 means the global basin
KKT_SUCCESS = 1e-3
FLOOR = 1e-12  # plotting floor for gaps that reach machine precision
PANELS = [("rosenbrock", "(a) Rosenbrock\nunconstrained, ill-conditioned"),
          ("rastrigin", "(b) Rastrigin\nunconstrained, multimodal"),
          ("kkt_0.8", "(c) KKT problem P(\u03c4 = 0.8)\nconstrained, both active")]
# Within 100 evaluations no NM run met its convergence test, so NM with and without
# restarts produced identical trajectories (checked in main); plot one NM line.
FIG_METHODS = ["cbo", "de", "nm_restart", "random"]


def tau_of(problem: str) -> float:
    """The tau value encoded in a KKT problem name."""
    return KKT_SWITCH_TAU if problem == "kkt_switch" else float(problem.split("_")[1])


def success_threshold(problem: str) -> float:
    """Optimality-gap threshold that counts as success for this benchmark."""
    return SUCCESS.get(problem, KKT_SUCCESS)


def quantile_curves(df: pd.DataFrame) -> pd.DataFrame:
    """Per (problem, method, eval): median and IQR of the gap over seeds.
    A run with no feasible point yet counts as +inf (worse than any feasible
    result), so the median is undefined until most runs are feasible."""
    g = df.assign(gap=df["gap"].fillna(np.inf))
    q = g.groupby(["problem", "method", "eval"])["gap"].quantile([0.25, 0.5, 0.75]).unstack()
    q.columns = ["q25", "median", "q75"]
    return q.reset_index()


def figure1(curves: pd.DataFrame, out: Path) -> None:
    """Figure 1: median and IQR of the optimality gap vs evaluations for each benchmark."""
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#b3b3b3", "axes.labelcolor": TEXT,
                         "xtick.color": TEXT, "ytick.color": TEXT, "font.family": "sans-serif"})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), constrained_layout=True)
    for ax, (problem, title) in zip(axes, PANELS):
        for method in FIG_METHODS:
            c = curves[(curves.problem == problem) & (curves.method == method)]
            st = STYLE[method]
            med = np.clip(c["median"].replace(np.inf, np.nan), FLOOR, None)
            lo = np.clip(c["q25"].replace(np.inf, np.nan), FLOOR, None)
            hi = np.clip(c["q75"].replace(np.inf, np.nan), FLOOR, None)
            ax.plot(c["eval"], med, color=st["color"], ls=st["ls"], lw=1.6, label=st["label"])
            ax.fill_between(c["eval"], lo, hi, color=st["color"], alpha=0.12, lw=0)
        ax.set_yscale("log")
        ax.set_title(title, fontsize=8, color=TEXT, loc="left")
        ax.set_xlabel("function evaluations")
        ax.grid(True, which="major", color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhline(success_threshold(problem), color="#b3b3b3", lw=0.8, ls="-.")
        ax.annotate("success threshold", (100, success_threshold(problem)), xytext=(0, 2),
                    textcoords="offset points", ha="right", va="bottom", fontsize=6, color="#666666")
    axes[0].set_ylabel("best feasible $f - f^*$  (median, IQR)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False, fontsize=7)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=200)
    plt.close(fig)


def summary_by_budget(df: pd.DataFrame, budgets: list[int]) -> pd.DataFrame:
    """Gap statistics and success rates at fixed budgets."""
    rows = []
    for (problem, method), d in df.groupby(["problem", "method"]):
        for b in budgets:
            at_b = d[d["eval"] == b]
            gap = at_b["gap"].fillna(np.inf)
            rows.append({
                "problem": problem, "method": method, "budget": b, "n_seeds": len(at_b),
                "median_gap": gap.median(), "q25_gap": gap.quantile(0.25), "q75_gap": gap.quantile(0.75),
                "success_rate": float((gap < success_threshold(problem)).mean()),
                "feasible_found_rate": float(at_b["gap"].notna().mean()),
            })
    return pd.DataFrame(rows)


def kkt_table(df: pd.DataFrame, budget: int) -> pd.DataFrame:
    """Analytic KKT solution vs. the best point each black-box method found."""
    rows = []
    for problem in sorted(p for p in df.problem.unique() if p.startswith("kkt")):
        sol = kkt_analytic_solution(tau_of(problem))
        d = df[(df.problem == problem) & (df["eval"] <= budget)]
        for method in ORDER:
            m = d[(d.method == method) & d.feasible]
            best = m.loc[m.groupby("seed")["f"].idxmin()]
            dist = np.hypot(best.x1 - sol.x[0], best.x2 - sol.x[1])
            rows.append({
                "problem": problem, "tau": round(tau_of(problem), 4),
                "x_star": f"({sol.x[0]:.4f}, {sol.x[1]:.4f})",
                "lambda": f"({sol.multipliers[0]:.4f}, {sol.multipliers[1]:.4f})",
                "f_star": round(sol.f, 6), "active": str(sol.active), "method": method, "budget": budget,
                "median_gap": (best.f - sol.f).median(), "median_dist_to_x_star": dist.median(),
                "feasible_runs": f"{best.seed.nunique()}/{d.seed.nunique()}",
            })
    return pd.DataFrame(rows)


def main() -> None:
    """Build benchmark summary tables and Figure 1 from one benchmark run."""
    base = ROOT / "data" / "processed" / "benchmarks"
    run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted(base.iterdir())[-1]
    df = pd.read_csv(run_dir / "evals.csv")
    key = ["problem", "seed", "eval"]
    a = df[df.method == "nm_local"].sort_values(key)[["x1", "x2"]].to_numpy()
    b = df[df.method == "nm_restart"].sort_values(key)[["x1", "x2"]].to_numpy()
    if not (a.shape == b.shape and (a == b).all()):
        raise SystemExit("NM variants differ: plot both lines (update FIG_METHODS)")
    figure1(quantile_curves(df), ROOT / "figures" / "fig1_benchmarks")
    summary_by_budget(df, [20, 50, 100]).to_csv(run_dir / "summary_by_budget.csv", index=False)
    kkt_table(df, 50).to_csv(run_dir / "kkt_table.csv", index=False)
    print(f"figure and tables written from {run_dir.name}")


if __name__ == "__main__":
    main()
