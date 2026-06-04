"""End-to-end pipeline: data -> regimes -> optimisation -> overlay -> backtest.

Produces results/equity_curve.png and results/performance.csv (the artifacts
referenced by the README).

    python run_pipeline.py
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src import config as C
from src import data, regimes, optimizer, overlay, backtest


def main():
    # 1) Data (fetched from public sources on first run, cached afterwards)
    ds = data.load_dataset()
    macro, prices = ds["macro"], ds["prices"]
    returns = np.log(prices / prices.shift(1)).dropna()

    # 2) Regimes
    model, post_raw, labels, _ = regimes.fit_regimes(macro)
    post = regimes.smooth_posteriors(post_raw)
    print("Regimes:", {k: labels[k] for k in post.columns})

    # 3) Align returns with posteriors
    common = returns.index.intersection(post.index)
    R, P = returns.loc[common], post.loc[common]
    print(f"Backtest span: {R.index.min().date()} -> {R.index.max().date()} "
          f"({len(R)} months)")

    # 4) Regime-conditional MVO -> base mixture
    means, covs = optimizer.regime_moments(R, P)
    state_w = optimizer.structural_weights(means, covs, labels)
    W_base = optimizer.base_mixture(P, state_w)

    # 5) Macro / geo overlay
    W = overlay.apply_overlay(W_base, macro, P, labels)

    # 6) Backtest vs static barbell
    r_strat = backtest.backtest(W, R, tc=C.TC_STRATEGY)
    r_bench = backtest.backtest(backtest.barbell_targets(R.index), R, tc=C.TC_BENCHMARK)

    perf = pd.DataFrame({"Regime strategy": backtest.perf_stats(r_strat),
                         "Static barbell": backtest.perf_stats(r_bench)}).T
    print("\nPerformance:\n", perf.round(4))
    print("\nTurnover (strategy):", {k: round(v, 4) for k, v in backtest.turnover(W).items()})
    for name, (s, e) in C.CRISIS_WINDOWS.items():
        print(f"{name}: strat={backtest.window_stats(r_strat, s, e)} "
              f"bench={backtest.window_stats(r_bench, s, e)}")

    # 7) Save artifacts
    C.RESULTS_DIR.mkdir(exist_ok=True)
    perf.to_csv(C.RESULTS_DIR / "performance.csv")

    cum_s = np.exp(r_strat.cumsum()); cum_b = np.exp(r_bench.cumsum())
    plt.figure(figsize=(11, 6))
    plt.plot(cum_s, label="Regime strategy", lw=2.2)
    plt.plot(cum_b, label="Static barbell", lw=2.0, alpha=0.85)
    for _, (s, e) in C.CRISIS_WINDOWS.items():
        plt.axvspan(pd.to_datetime(s), pd.to_datetime(e), color="grey", alpha=0.12)
    plt.title("Cumulative performance: regime strategy vs. static barbell")
    plt.ylabel("Growth of 1 (log-return based)"); plt.xlabel("Date")
    plt.grid(alpha=0.25, ls="--"); plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(C.RESULTS_DIR / "equity_curve.png", dpi=150)
    print("\nSaved results/equity_curve.png and results/performance.csv")


if __name__ == "__main__":
    main()