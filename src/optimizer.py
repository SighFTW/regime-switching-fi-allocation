"""Regime-conditional mean-variance optimisation.

For each regime we estimate a posterior-weighted mean vector and a Ledoit-Wolf
shrinkage covariance, then solve the unconstrained MV solution w = Sigma^-1 mu / gamma,
apply long-only + IPS bounds, and normalise. The per-period base allocation is the
posterior-probability mixture of the regime-structural portfolios.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from . import config as C


def regime_moments(returns: pd.DataFrame, post: pd.DataFrame):
    """Posterior-weighted mean and Ledoit-Wolf covariance per regime."""
    R = returns[C.ASSETS]
    K = post.shape[1]
    means, covs = [], []
    for k in range(K):
        w = post.iloc[:, k].values
        s = w.sum()
        if s <= 0:
            means.append(np.zeros(len(C.ASSETS)))
            covs.append(np.eye(len(C.ASSETS)))
            continue
        w = w / s
        mu = (R.mul(w, axis=0)).sum(axis=0).values
        Xc = R.values - mu[None, :]
        Xw = Xc * np.sqrt(w)[:, None]
        covs.append(LedoitWolf().fit(Xw).covariance_)
        means.append(mu)
    return np.array(means), np.array(covs)


def structural_weights(means, covs, labels: dict) -> np.ndarray:
    """Long-only, IPS-bounded MV weights for each regime (K x N)."""
    amin, amax = np.array(C.ASSET_MIN), np.array(C.ASSET_MAX)
    K = means.shape[0]
    out = []
    for k in range(K):
        gamma = C.REGIME_GAMMA.get(labels[f"State_{k}"], 5.0)
        mu, Sigma = means[k], covs[k]
        try:
            w = np.linalg.solve(Sigma, mu) / gamma
        except np.linalg.LinAlgError:
            w = np.linalg.pinv(Sigma) @ mu / gamma
        w = np.clip(w, 0, None)
        if w.sum() == 0:
            w = np.ones(len(C.ASSETS))
        w = np.minimum(np.maximum(w, amin), amax)
        w = np.ones(len(C.ASSETS)) / len(C.ASSETS) if w.sum() <= 0 else w / w.sum()
        out.append(w)
    return np.array(out)


def base_mixture(post: pd.DataFrame, state_w: np.ndarray) -> pd.DataFrame:
    """Per-period base allocation = posterior mixture of regime portfolios."""
    W = post.values @ state_w
    return pd.DataFrame(W, index=post.index, columns=C.ASSETS)
