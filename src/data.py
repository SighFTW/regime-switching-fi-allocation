"""Data layer — single source (Yahoo Finance via yfinance). No FRED, no API keys.

Why Yahoo-only: FRED's public endpoints were unreachable from some networks
(timeouts / blocks), so every model input is derived from Yahoo Finance, which is
widely reachable and needs no key. Credit- and inflation-regime signals that would
normally come from FRED (OAS spreads, breakevens) are PROXIED from liquid ETF
relative performance (see README). After one successful run the monthly panel is
cached to data/ (git-ignored), so subsequent runs need no network at all.

Run:  python -m src.data
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd

from . import config as C

START = "1995-01-01"


def _yahoo_close(ticker: str) -> pd.Series:
    """Full-history adjusted close for one ticker, timezone-stripped."""
    import yfinance as yf
    h = yf.Ticker(ticker).history(period="max", auto_adjust=True)
    if h.empty:
        raise RuntimeError(f"no data returned for {ticker}")
    s = h["Close"].copy()
    idx = pd.to_datetime(s.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    s.index = idx
    return s.sort_index()


def _rel_momentum(a: pd.Series, b: pd.Series, win: int = 3) -> pd.Series:
    """Monthly relative log-return of a vs b over `win` months (a - b)."""
    am, bm = a.resample("ME").last(), b.resample("ME").last()
    return np.log(am / am.shift(win)) - np.log(bm / bm.shift(win))


def fetch_macro() -> pd.DataFrame:
    """Monthly regime features + overlay signals, all from Yahoo Finance.

    Credit/inflation signals are ETF-relative-performance proxies (a robust,
    no-key stand-in for FRED OAS spreads and breakevens).
    """
    vix = _yahoo_close("^VIX")
    tnx = _yahoo_close("^TNX")     # 10Y Treasury yield index
    irx = _yahoo_close("^IRX")     # 13-week T-bill yield index
    ief = _yahoo_close("IEF")
    hyg = _yahoo_close("HYG")
    lqd = _yahoo_close("LQD")
    tip = _yahoo_close("TIP")

    df = pd.DataFrame({
        "VIX": vix.resample("ME").mean(),
        "MOVE_Proxy": tnx.diff().resample("ME").std() * np.sqrt(252),
        "Slope_10Y_3M": tnx.resample("ME").last() - irx.resample("ME").last(),
        "HY_Stress": -_rel_momentum(hyg, ief),   # +ve = HY underperforming = stress
        "IG_Stress": -_rel_momentum(lqd, ief),   # +ve = IG underperforming = stress
        "Infl_Proxy": _rel_momentum(tip, ief),   # +ve = TIPS outperforming = rising BE
    })
    return df


def fetch_assets() -> pd.DataFrame:
    """Monthly asset prices via free ETF proxies (config.ASSET_PROXIES)."""
    cols = {}
    for model_name, ticker in C.ASSET_PROXIES.items():
        try:
            cols[model_name] = _yahoo_close(ticker)
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"Price fetch failed for {model_name} ({ticker}): {exc}")
            cols[model_name] = pd.Series(dtype=float)
    px = pd.DataFrame(cols).resample("ME").last()
    return px[C.ASSETS]


def build_dataset(save: bool = True) -> dict:
    """Fetch macro + prices, align monthly, optionally cache to data/."""
    macro = fetch_macro()
    prices = fetch_assets()
    C.DATA_DIR.mkdir(exist_ok=True)
    if save and len(macro) and len(prices):
        macro.to_parquet(C.DATA_DIR / "macro_monthly.parquet")
        prices.to_parquet(C.DATA_DIR / "prices_monthly.parquet")
    elif save:
        warnings.warn("Not caching: a data fetch returned empty (see warnings above).")
    return {"macro": macro, "prices": prices}


def load_dataset(rebuild: bool = False) -> dict:
    """Load cached data, building it first if absent or if rebuild=True."""
    mp = C.DATA_DIR / "macro_monthly.parquet"
    pp = C.DATA_DIR / "prices_monthly.parquet"
    if not rebuild and mp.exists() and pp.exists():
        return {"macro": pd.read_parquet(mp), "prices": pd.read_parquet(pp)}
    return build_dataset(save=True)


if __name__ == "__main__":
    d = build_dataset()
    print("Macro:", d["macro"].shape, "| Prices:", d["prices"].shape)
    print("Saved to", C.DATA_DIR)