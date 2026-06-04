"""Central configuration for the regime-switching FI allocation model.

Everything that a user might want to tweak (asset universe, optimisation
bounds, regime risk-aversion, file paths) lives here so the rest of the code
stays declarative.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
DATA_FILE = DATA_DIR / "inputs_monthly.parquet"  # built by src/data.py, git-ignored

# ---------------------------------------------------------------------------
# Asset universe (model names -> free ETF proxy tickers used by the fetcher)
# ---------------------------------------------------------------------------
# NOTE: the original study used licensed total-return indices. For a public,
# fully reproducible repo we substitute liquid ETF proxies pulled from a free
# source. Swap these out in src/data.py if you have access to the index series.
ASSET_PROXIES = {
    "Rates_10Y": "IEF",     # 7-10Y US Treasuries
    "Bills_3M": "BIL",      # 1-3M T-Bills
    "IG_Credit": "LQD",     # US IG corporates
    "HY_Credit": "HYG",     # US HY corporates
    "Infl_Linked": "TIP",   # US TIPS
    "Tail_Hedge": "GLD",    # Gold (tail hedge)
}
ASSETS = list(ASSET_PROXIES.keys())

# Long-only IPS-style bounds, same order as ASSETS
#                  Rates Bills  IG    HY    ILB   Tail
ASSET_MIN = [0.15, 0.15, 0.05, 0.00, 0.00, 0.00]
ASSET_MAX = [0.60, 0.60, 0.30, 0.30, 0.30, 0.30]

# ---------------------------------------------------------------------------
# Regimes
# ---------------------------------------------------------------------------
# HMM features (monthly). The number of regimes is chosen by BIC over this set.
HMM_FEATURES = [
    "VIX",                 # equity vol (Yahoo ^VIX, monthly avg)
    "MOVE_Proxy",          # annualised vol of daily 10Y yield change (Yahoo ^TNX)
    "HY_Stress",           # HY credit stress: HYG underperformance vs IEF
    "IG_Stress",           # IG credit stress: LQD underperformance vs IEF
    "Slope_10Y_3M",        # ^TNX - ^IRX
]
HMM_N_STATES_GRID = [2, 3, 4]
HMM_RANDOM_STATE = 42

# Economic labels ordered from least to most defensive. State labelling ranks
# the fitted states by a stress score (see src/regimes.py) and assigns labels
# in this order. Risk aversion (gamma) rises with defensiveness.
REGIME_LABELS = ["Carry-Friendly", "Volatility Transition", "Defensive", "Capital-Protection"]
REGIME_GAMMA = {"Carry-Friendly": 3.0, "Volatility Transition": 5.0,
                "Defensive": 8.0, "Capital-Protection": 10.0}
REGIME_SAFE_TARGET = {"Carry-Friendly": 0.40, "Volatility Transition": 0.45,
                      "Defensive": 0.50, "Capital-Protection": 0.55}

# ---------------------------------------------------------------------------
# Macro / geopolitical overlay
# ---------------------------------------------------------------------------
OVERLAY_SIGNALS = ["BE_5Y", "ISM", "US_EPU", "GPR"]   # inflation, growth, policy, geo
TILT_INFL, TILT_GROWTH, TILT_RISK = 0.02, 0.02, 0.02   # tilt sensitivities

# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------
TC_STRATEGY = 0.0005      # 5 bps per unit turnover, regime strategy
TC_BENCHMARK = 0.0010     # 10 bps, static barbell
BARBELL_WEIGHTS = {       # static benchmark, same universe
    "Rates_10Y": 0.35, "Bills_3M": 0.30, "IG_Credit": 0.10,
    "HY_Credit": 0.05, "Infl_Linked": 0.05, "Tail_Hedge": 0.05,
}
CRISIS_WINDOWS = {
    "GFC (2007-2009)": ("2007-07-01", "2009-06-30"),
    "COVID (2020)": ("2020-02-01", "2020-12-31"),
}
PERIODS_PER_YEAR = 12