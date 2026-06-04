# Regime-Switching Fixed-Income Allocation Model

A tactical fixed-income asset-allocation strategy that detects market regimes with a
**Gaussian Hidden Markov Model (HMM)** and rotates a multi-sector bond portfolio using
**regime-conditional mean-variance optimisation** plus a **macro / geopolitical overlay**.
Backtested against a static barbell benchmark over ~2000–2025, net of transaction costs.

> Built as an **8-person company project assigned by Union Investment** (Frankfurt School,
> Experiential Learning). Co-developed by the team — see [Credits](#credits).

---

## Results

**Original study** (licensed total-return indices, full sample, with the ISM growth signal):

| Strategy            | Ann. Return | Ann. Vol | Sharpe | Max Drawdown |
|---------------------|:-----------:|:--------:|:------:|:------------:|
| **Regime strategy** | **4.6%**    | 3.8%     | **1.20** | **−10.5%** |
| Static barbell      | 4.0%        | 3.8%     | 1.07     | −11.8%       |

The regime strategy compounded to roughly **15% greater cumulative wealth** at similar
volatility, with the advantage widening through the 2020 stress period, at ~21% annual turnover.

**Reproducible public-data run** (this repo): `run_pipeline.py` rebuilds the strategy entirely
from Yahoo Finance and writes the chart below and `results/performance.csv`. Because it uses
**ETF proxies**, a **shorter sample** (ETF inception ~2007), **ETF-based credit/inflation signals**
in place of FRED OAS spreads and breakevens, and omits the growth (ISM) and policy/geo (EPU/GPR)
tilts, its figures differ from the original study above — the value here is a fully reproducible,
end-to-end implementation, not a replication of the exact numbers.

Latest public-data run (Yahoo proxies, 2007–2026):

| Strategy            | Ann. Return | Ann. Vol | Sharpe | Max Drawdown |
|---------------------|:-----------:|:--------:|:------:|:------------:|
| **Regime strategy** | **4.2%**    | 4.6%     | **0.90** | **−11.4%** |
| Static barbell      | 3.1%        | 4.2%     | 0.75     | −12.7%       |

Annual turnover ≈ 16%. In both crisis windows the regime strategy ended ahead cumulatively
(GFC +15.2% vs +11.5%; COVID +6.7% vs +5.2%); its interim GFC drawdown was deeper than the
barbell's — an honest trade-off of the proxy-signal version.

![Cumulative performance](results/equity_curve.png)

---

## How it works

1. **Regime detection** (`src/regimes.py`) — a diagonal-covariance Gaussian HMM is fit on five
   standardised risk features: equity vol (VIX), a rates-vol proxy (annualised σ of daily 10Y
   changes), HY and IG credit-stress signals (credit-ETF underperformance vs Treasuries), and the
   10Y–3M curve slope. The number of regimes is chosen by **BIC**. States are labelled economically
   (*Carry-Friendly → Volatility Transition → Defensive → Capital-Protection*) by a transparent
   stress score.
2. **Regime-conditional optimisation** (`src/optimizer.py`) — for each regime, a
   posterior-weighted mean and a **Ledoit–Wolf shrinkage** covariance feed a mean-variance
   solution `w = Σ⁻¹μ / γ`, with risk aversion `γ` rising with defensiveness, under long-only
   IPS-style bounds. The per-period base allocation is the **posterior-probability mixture** of
   the regime portfolios.
3. **Macro overlay** (`src/overlay.py`) — an inflation tilt (from a TIPS-vs-Treasury proxy), a
   VIX-driven risk-off tilt, a regime-driven target "safe share", and a **dynamic gold tail-hedge
   floor** that rises with equity vol.
4. **Backtest** (`src/backtest.py`) — monthly rebalancing with turnover-based transaction costs,
   benchmarked against a static barbell, with crisis-window (GFC, COVID) and turnover analytics.

The 6-sector universe: 7–10Y Treasuries, 1–3M bills, IG credit, HY credit, TIPS, and gold (tail hedge).

---

## Quick start

```bash
git clone https://github.com/SighFTW/regime-switching-fi-allocation.git
cd regime-switching-fi-allocation
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_pipeline.py        # fetches public data on first run, then backtests
```

Outputs land in `results/` (`equity_curve.png`, `performance.csv`).

---

## Data

No proprietary or licensed data is committed. **Every input comes from Yahoo Finance**
(`yfinance`) — no API keys, no FRED. After one successful run the monthly panel is cached
to `data/` (git-ignored), so subsequent runs need no network at all.

| Input | Source (Yahoo ticker) |
|-------|-----------------------|
| Equity vol | `^VIX` |
| Rates level / vol / curve | `^TNX` (10Y), `^IRX` (3M) |
| HY / IG credit-stress signals | ETF relative performance: `HYG`, `LQD` vs `IEF` |
| Inflation signal | `TIP` vs `IEF` |
| Asset prices | ETF proxies: `IEF`, `BIL`, `LQD`, `HYG`, `TIP`, `GLD` |

The original study used licensed total-return indices and FRED series (OAS spreads, breakevens,
ISM, EPU, GPR). Because those are not reliably reachable without a key or a stable FRED
connection, this public version **proxies the credit and inflation regime signals from liquid
ETF relative performance** — the same economic intuition (credit underperformance = stress,
TIPS outperformance = rising inflation expectations) sourced entirely from Yahoo. The growth
(ISM) and policy/geopolitical (EPU/GPR) tilts from the original are omitted here.

To make the repo fully offline, run it once and commit the cached panel:
`git add -f data/macro_monthly.parquet data/prices_monthly.parquet`.

---

## Repository structure

```
regime-switching-fi-allocation/
├── README.md
├── requirements.txt
├── run_pipeline.py            # end-to-end driver -> results/
├── src/
│   ├── config.py              # universe, bounds, regime gamma, paths
│   ├── data.py                # public-source fetchers (no committed data)
│   ├── regimes.py             # HMM + BIC selection + state labelling
│   ├── optimizer.py           # regime-conditional MVO (Ledoit-Wolf)
│   ├── overlay.py             # macro/geo tilts + tail-hedge floor
│   └── backtest.py            # cost-aware backtest + analytics
├── notebooks/
│   └── fi_allocation_model_original.ipynb   # original exploratory notebook
├── data/                      # git-ignored cache
└── results/                   # generated artifacts
```

---

## Notes & limitations

- A research prototype, not investment advice. In-sample regime moments make this an illustrative
  framework rather than a live strategy; out-of-sample / walk-forward validation is future work.
- HMM labelling and posterior smoothing use documented heuristics (`src/regimes.py`); results are
  reproducible given `random_state=42`.

## Credits

Company project assigned by **Union Investment** (Frankfurt School of Finance & Management).
Co-developed by: Xili Wang, Junyan Gong, Berk Ozkan, Jiaqi Liu and Matteo Nuti.

## License

MIT — see [LICENSE](LICENSE).
