"""Stage 5b analysis: recover the shadow price lambda2(tau) from black-box solutions.

  uv run python scripts/analyze_kkt_sweep.py [data/processed/kkt_sweep/<run_id>]

Reads runs.csv from the sweep (never modifies it) and writes, next to it,
  lambda_table.csv   per (method, budget, tau): analytic lambda2, exact finite
                     difference, numerical estimates and their spread
and the figure figures/figA_kkt_shadow_price.{pdf,png} (appendix figure).

Estimators at an interior tau_k with neighbours tau_{k-1} < tau_k < tau_{k+1}:
  exact FD      -(f*(tau_{k+1}) - f*(tau_{k-1})) / (tau_{k+1} - tau_{k-1})      ANALYTIC
  median FD     same stencil applied to the per-tau MEDIAN of f_hat over seeds
  per-seed FD   same stencil applied to each seed's f_hat (paired: same seed at
                every tau), summarised by median and IQR across seeds
Error decomposition:
  finite-difference bias = exact FD - lambda2            (no optimizer involved)
  optimizer error        = numerical FD - exact FD       (no stencil involved)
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
COLORS = {"cbo": "#257de0", "nm": "#00b894", "de": "#f47230", "random": "#8a8a8a"}
LABELS = {"cbo": "cBO", "nm": "Nelder-Mead", "de": "DE", "random": "random"}


def latest_run() -> Path:
    """Most recent KKT sweep run directory."""
    runs = sorted((ROOT / "data" / "processed" / "kkt_sweep").glob("*/runs.csv"))
    if not runs:
        sys.exit("no sweep results found")
    return runs[-1].parent


def fd(taus: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Central difference -df/dtau at interior points (NaN at the two ends)."""
    out = np.full(len(taus), np.nan)
    out[1:-1] = -(f[2:] - f[:-2]) / (taus[2:] - taus[:-2])
    return out


def build_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Per method and budget: finite-difference estimates of lambda2 from re-solved optimal values."""
    taus = np.array(sorted(runs.tau.unique()))
    f_star = np.array([kkt_analytic_solution(t).f for t in taus])
    lam2 = np.array([kkt_analytic_solution(t).multipliers[1] for t in taus])
    exact_fd = fd(taus, f_star)
    rows = []
    for (method, budget), g in runs.groupby(["method", "budget"]):
        wide = g.pivot(index="seed", columns="tau", values="f_hat")[taus]       # seeds x taus
        med_f = wide.median(axis=0).to_numpy()
        per_seed = np.vstack([fd(taus, r) for r in wide.to_numpy()])            # NaN if a seed had no feasible point
        for k, t in enumerate(taus):
            col = per_seed[:, k]
            ok = col[~np.isnan(col)]
            rows.append({
                "method": method, "budget": budget, "tau": t, "regime": "B" if t < KKT_SWITCH_TAU - 1e-12 else "A",
                "f_star": f_star[k], "lambda2": lam2[k], "exact_fd": exact_fd[k],
                "fd_bias": exact_fd[k] - lam2[k],
                "median_f_hat": med_f[k], "median_gap": med_f[k] - f_star[k],
                "lambda2_hat_from_median": fd(taus, med_f)[k],
                "lambda2_hat_seed_median": np.median(ok) if len(ok) else np.nan,
                "lambda2_hat_seed_q25": np.percentile(ok, 25) if len(ok) else np.nan,
                "lambda2_hat_seed_q75": np.percentile(ok, 75) if len(ok) else np.nan,
                "n_seeds_used": len(ok),
            })
    t = pd.DataFrame(rows)
    t["optimizer_error_median"] = t.lambda2_hat_seed_median - t.exact_fd
    t["seed_iqr"] = t.lambda2_hat_seed_q75 - t.lambda2_hat_seed_q25
    return t


def make_figure(table: pd.DataFrame, budget: int, out_stem: Path) -> None:
    """Figure A: optimal value p(tau) and the recovered shadow price lambda2(tau)."""
    tt = np.linspace(0.38, 1.0, 400)
    fs = [kkt_analytic_solution(x).f for x in tt]
    ls = [kkt_analytic_solution(x).multipliers[1] for x in tt]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 3.4), constrained_layout=True)
    for ax in (a, b):
        ax.axvline(KKT_SWITCH_TAU, color="#c8c8c8", lw=1, ls="--", zorder=0)
        ax.grid(alpha=0.25, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel(r"$\tau$ (bound in $x_1 \leq \tau$)")
    a.plot(tt, fs, color="#222222", lw=2, label=r"analytic $f^*(\tau)$")
    b.plot(tt, ls, color="#222222", lw=2, label=r"analytic $\lambda_2(\tau)$")
    for m in ["cbo", "nm"]:
        g = table[(table.method == m) & (table.budget == budget)].sort_values("tau")
        a.plot(g.tau, g.median_f_hat, "o", ms=5, color=COLORS[m], mec="white", mew=1, label=f"{LABELS[m]} median")
        gi = g.dropna(subset=["lambda2_hat_seed_median"])
        b.errorbar(gi.tau + (0.004 if m == "nm" else -0.004), gi.lambda2_hat_seed_median,
                   yerr=[gi.lambda2_hat_seed_median - gi.lambda2_hat_seed_q25,
                         gi.lambda2_hat_seed_q75 - gi.lambda2_hat_seed_median],
                   fmt="o", ms=5, color=COLORS[m], mec="white", mew=1, elinewidth=1.5, capsize=0,
                   label=f"{LABELS[m]}: per-seed FD, median & IQR")
    a.set_ylabel(r"optimal value $f^*$")
    a.set_title(r"(a) Optimal value vs. constraint level" "\n" r"(budget %d evaluations)" % budget, fontsize=10)
    b.set_ylabel(r"shadow price $\lambda_2 = -df^*/d\tau$")
    b.set_title("(b) Multiplier recovered from black-box\nsolutions by finite differences", fontsize=10)
    a.text(KKT_SWITCH_TAU + 0.005, a.get_ylim()[1] * 0.97, r"$g_2$ inactive", fontsize=8, va="top", color="#666666")
    a.legend(fontsize=8, frameon=False)
    b.legend(fontsize=8, frameon=False, loc="upper right")
    for ext in ("pdf", "png"):
        fig.savefig(out_stem.with_suffix(f".{ext}"), dpi=200)
    plt.close(fig)


def main() -> None:
    """Build the lambda table and Figure A for one sweep run (never overwrites)."""
    run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else latest_run()
    runs = pd.read_csv(run_dir / "runs.csv")
    table = build_table(runs)
    out_csv = run_dir / "lambda_table.csv"
    if out_csv.exists():
        sys.exit(f"refusing to overwrite {out_csv}")
    table.to_csv(out_csv, index=False)
    (ROOT / "figures").mkdir(exist_ok=True)
    make_figure(table, 100, ROOT / "figures" / "figA_kkt_shadow_price")

    pd.set_option("display.width", 200)
    cols = ["tau", "lambda2", "exact_fd", "fd_bias", "lambda2_hat_seed_median", "seed_iqr",
            "optimizer_error_median", "median_gap", "n_seeds_used"]
    for m in ["cbo", "nm", "de", "random"]:
        for bud in sorted(table.budget.unique()):
            g = table[(table.method == m) & (table.budget == bud)].dropna(subset=["exact_fd"])
            print(f"\n=== {m}, budget {bud} ===")
            print(g[cols].round(4).to_string(index=False))
    print(f"\nwrote {out_csv} and figures/figA_kkt_shadow_price.(pdf|png)")


if __name__ == "__main__":
    main()
