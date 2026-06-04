"""Backtesting and performance analytics (log returns, monthly)."""
from __future__ import annotations
import numpy as np
import pandas as pd

from . import config as C


def backtest(target_weights: pd.DataFrame, returns: pd.DataFrame, tc: float) -> pd.Series:
    """Rebalance to target weights each period; charge ``tc`` per unit turnover."""
    idx = target_weights.index.intersection(returns.index)
    tw = target_weights.loc[idx].div(target_weights.loc[idx].sum(axis=1), axis=0)
    rets = returns.loc[idx]
    if len(tw) < 2:
        return pd.Series(dtype=float)

    out, dates = [], []
    w_prev = tw.iloc[0].values
    for t in range(1, len(tw)):
        r = rets.iloc[t].values
        r_port = float(w_prev @ r)
        drift = w_prev * np.exp(r); drift /= drift.sum()
        w_tgt = tw.iloc[t].values
        turnover = 0.5 * np.abs(w_tgt - drift).sum()
        out.append(r_port - tc * turnover)
        dates.append(tw.index[t])
        w_prev = w_tgt
    return pd.Series(out, index=dates)


def perf_stats(r: pd.Series, ppy: int = C.PERIODS_PER_YEAR) -> dict:
    mu = r.mean() * ppy
    sigma = r.std(ddof=0) * np.sqrt(ppy)
    cum = np.exp(r.cumsum())
    mdd = (cum / cum.cummax() - 1.0).min()
    return {"Ann. Return": mu, "Ann. Vol": sigma,
            "Sharpe": mu / sigma if sigma > 0 else np.nan, "Max Drawdown": mdd}


def window_stats(r: pd.Series, start: str, end: str) -> dict:
    rw = r.loc[start:end]
    if rw.empty:
        return {"CumReturn": np.nan, "MaxDD": np.nan}
    cum = np.exp(rw.cumsum())
    return {"CumReturn": cum.iloc[-1] - 1.0, "MaxDD": (cum / cum.cummax() - 1.0).min()}


def turnover(weights: pd.DataFrame) -> dict:
    monthly = 0.5 * weights.diff().abs().sum(axis=1).mean()
    return {"monthly": monthly, "annual": monthly * 12}


def barbell_targets(index, assets=C.ASSETS) -> pd.DataFrame:
    w = np.array([C.BARBELL_WEIGHTS[a] for a in assets]); w = w / w.sum()
    return pd.DataFrame(np.tile(w, (len(index), 1)), index=index, columns=assets)
