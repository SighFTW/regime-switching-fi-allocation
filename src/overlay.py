"""Macro overlay (Yahoo-proxy version).

Applies an inflation tilt, a VIX-driven risk-off tilt, a regime-driven target
"safe share" (Bills + Tail), and a dynamic gold tail-hedge floor on top of the
base allocation. Uses only signals available from Yahoo (inflation proxy + VIX),
so it never depends on FRED.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from . import config as C


def _z(s: pd.Series) -> pd.Series:
    """Z-score that returns zeros (not NaN) for missing/degenerate signals."""
    s = s.astype(float)
    if s.notna().sum() < 2:
        return pd.Series(0.0, index=s.index)
    sd = s.std(ddof=0)
    if not sd or np.isnan(sd):
        return pd.Series(0.0, index=s.index)
    return ((s - s.mean()) / sd).fillna(0.0)


def apply_overlay(W_base: pd.DataFrame, macro: pd.DataFrame, post: pd.DataFrame,
                  labels: dict) -> pd.DataFrame:
    idx = W_base.index
    a = C.ASSETS
    i = {n: a.index(n) for n in a}
    amin, amax = np.array(C.ASSET_MIN), np.array(C.ASSET_MAX)

    m = macro.reindex(idx).ffill().bfill()
    z_infl = _z(m["Infl_Proxy"]) if "Infl_Proxy" in m else pd.Series(0.0, index=idx)
    z_vix = _z(m["VIX"]) if "VIX" in m else pd.Series(0.0, index=idx)
    infl_risk = np.clip(z_infl, 0, None)
    riskoff = np.clip(z_vix, 0, None)

    safe_by_regime = np.array([C.REGIME_SAFE_TARGET.get(labels[c], 0.45)
                               for c in post.columns])

    W = np.zeros_like(W_base.values)
    for t, date in enumerate(idx):
        w = W_base.values[t].copy()
        safe_target = float(np.clip(post.values[t] @ safe_by_regime, 0.20, 0.80))

        # inflation: Rates -> ILB (0.7) + Tail (0.3)
        shift = min(float(np.clip(C.TILT_INFL * infl_risk.loc[date], 0, 0.06)),
                    w[i["Rates_10Y"]])
        if shift > 0:
            w[i["Rates_10Y"]] -= shift
            w[i["Infl_Linked"]] += 0.7 * shift
            w[i["Tail_Hedge"]] += 0.3 * shift

        # risk-off (VIX): HY (0.7) + Rates (0.3) -> Bills (0.6) + Tail (0.4)
        tilt = float(np.clip(C.TILT_RISK * riskoff.loc[date], 0, 0.10))
        if tilt > 0:
            f_hy = min(0.7 * tilt, w[i["HY_Credit"]])
            f_rt = min(0.3 * tilt, w[i["Rates_10Y"]])
            tot = f_hy + f_rt
            if tot > 0:
                w[i["HY_Credit"]] -= f_hy
                w[i["Rates_10Y"]] -= f_rt
                w[i["Bills_3M"]] += 0.6 * tot
                w[i["Tail_Hedge"]] += 0.4 * tot

        # enforce target safe share (Bills + Tail)
        risky = [i["Rates_10Y"], i["IG_Credit"], i["HY_Credit"], i["Infl_Linked"]]
        diff = safe_target - (w[i["Bills_3M"]] + w[i["Tail_Hedge"]])
        if diff > 0:
            rw = w[risky]; rs = rw.sum()
            if rs > 0:
                move = min(diff, rs); frac = rw / rs
                w[risky] -= move * frac
                w[i["Bills_3M"]] += 0.7 * move
                w[i["Tail_Hedge"]] += 0.3 * move
        elif diff < 0:
            sw = np.array([w[i["Bills_3M"]], w[i["Tail_Hedge"]]]); ss = sw.sum()
            need = min(-diff, ss)
            if need > 0:
                fs = sw / ss if ss > 0 else np.array([0.5, 0.5])
                w[i["Bills_3M"]] -= need * fs[0]
                w[i["Tail_Hedge"]] -= need * fs[1]
                rw = np.clip(w[risky], 0, None); rs = rw.sum()
                fr = rw / rs if rs > 0 else np.ones(len(risky)) / len(risky)
                w[risky] += need * fr

        # dynamic tail-hedge floor, scaled by VIX stress
        floor = float(np.clip(0.05 + 0.03 * max(float(z_vix.loc[date]), 0.0), 0.05, 0.20))
        if w[i["Tail_Hedge"]] < floor:
            extra = floor - w[i["Tail_Hedge"]]
            take = min(extra, w[i["Bills_3M"]]); w[i["Bills_3M"]] -= take; extra -= take
            if extra > 0 and w[i["HY_Credit"]] > 0:
                take = min(extra, w[i["HY_Credit"]]); w[i["HY_Credit"]] -= take
            w[i["Tail_Hedge"]] = floor

        # respect bounds and renormalise
        w = np.clip(np.minimum(np.maximum(w, amin), amax), 0, None)
        w = np.ones(len(a)) / len(a) if w.sum() == 0 else w / w.sum()
        W[t] = w

    return pd.DataFrame(W, index=idx, columns=a)