"""Regime detection via a Gaussian Hidden Markov Model.

- Fits a diagonal-covariance GaussianHMM on standardised risk features.
- Selects the number of states by BIC over config.HMM_N_STATES_GRID.
- Labels states economically by a transparent "stress score" so that the
  defensiveness ordering (and hence regime risk-aversion) is reproducible.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from . import config as C


def fit_regimes(macro: pd.DataFrame):
    """Fit the HMM and return (model, posteriors, labels, feature_frame).

    posteriors : DataFrame [T x K] of smoothed state probabilities (State_0..)
    labels     : dict {"State k": economic label}
    """
    from hmmlearn.hmm import GaussianHMM
    X = macro[C.HMM_FEATURES].dropna()
    if len(X) == 0:
        raise ValueError(
            "No macro feature rows available — the Yahoo Finance download likely "
            "failed or returned empty. Re-run `python run_pipeline.py --rebuild`; "
            "if it persists, check connectivity and that yfinance is up to date."
        )
    Xs = StandardScaler().fit_transform(X.values)
    T, d = Xs.shape

    best = {"bic": np.inf}
    for n in C.HMM_N_STATES_GRID:
        model = GaussianHMM(n_components=n, covariance_type="diag",
                            n_iter=500, random_state=C.HMM_RANDOM_STATE)
        model.fit(Xs)
        logL = model.score(Xs)
        # free params: init (n-1) + transitions n(n-1) + means n*d + diag covs n*d
        k = (n - 1) + n * (n - 1) + 2 * n * d
        bic = k * np.log(T) - 2 * logL
        if bic < best["bic"]:
            best = {"bic": bic, "model": model, "n": n}

    model, n = best["model"], best["n"]
    post = pd.DataFrame(model.predict_proba(Xs),
                        index=X.index, columns=[f"State_{i}" for i in range(n)])
    labels = _label_states(X, post, n)
    return model, post, labels, X


def _label_states(X: pd.DataFrame, post: pd.DataFrame, n: int) -> dict:
    """Rank states by a stress score and map to economic labels.

    Stress rises with vol/spreads and falls with curve steepness. The least
    stressed state is 'Carry-Friendly'; the most stressed is 'Capital-Protection'.
    Uses the first ``n`` labels from config.REGIME_LABELS.
    """
    z = (X - X.mean()) / X.std(ddof=0)
    stress = pd.DataFrame(index=range(n))
    for i in range(n):
        w = post[f"State_{i}"].values
        w = w / w.sum()
        m = (z.mul(w, axis=0)).sum(axis=0)
        # higher vol / credit-stress => more stress; steeper slope => less.
        # Name-agnostic: every feature adds to stress except curve-slope features.
        score = sum((-m[f] if "Slope" in f else m[f]) for f in C.HMM_FEATURES)
        stress.loc[i, "score"] = score
    order = stress.sort_values("score").index.tolist()  # benign -> stressed
    labels_avail = C.REGIME_LABELS[:n] if n <= len(C.REGIME_LABELS) else \
        C.REGIME_LABELS + [f"Regime_{j}" for j in range(len(C.REGIME_LABELS), n)]
    return {f"State_{state}": labels_avail[rank] for rank, state in enumerate(order)}


def smooth_posteriors(post: pd.DataFrame, span: int = 3) -> pd.DataFrame:
    """Light EWMA smoothing of state probabilities, re-normalised to sum to 1."""
    sm = post.ewm(span=span, adjust=False).mean()
    return sm.div(sm.sum(axis=1), axis=0)