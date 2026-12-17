"""Combinaison des signaux (FR-COMB-02) : ridge, puis moyenne-variance avec shrinkage.

Fonctions pures sur des tableaux alignés :
- ``ridge`` : prévision du rendement futur à partir des signaux (z-scores), pénalité L2 ;
- ``mean_variance`` : poids des stratégies-signaux ∝ Σ⁻¹μ, Σ estimée avec le shrinkage de
  Ledoit-Wolf, normalisés à une exposition brute de 1 ;
- ``walk_forward`` : réestime les poids sur chaque pli (apprentissage seul), applique au
  test, et garde l'historique des poids. Aucune donnée de test n'entre dans un poids.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.covariance import ledoit_wolf

from quant.lab.walkforward import Fold


def ridge(x: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Coefficients ridge sans constante (signaux centrés) : (XᵀX + αnI)⁻¹Xᵀy."""
    ok = np.isfinite(x).all(axis=1) & np.isfinite(y)
    xs, ys = x[ok], y[ok]
    if len(ys) == 0:
        return np.zeros(x.shape[1])
    k = xs.shape[1]
    return np.linalg.solve(xs.T @ xs + alpha * len(ys) * np.eye(k), xs.T @ ys)


def mean_variance(returns: np.ndarray) -> np.ndarray:
    """Poids ∝ Σ⁻¹μ (Σ de Ledoit-Wolf), somme des |poids| = 1 ; zéros si aucun signal."""
    r = returns[np.isfinite(returns).all(axis=1)]
    k = returns.shape[1]
    if len(r) < 2:
        return np.zeros(k)
    cov, _ = ledoit_wolf(r)
    w = np.linalg.solve(cov, r.mean(axis=0))
    s = np.abs(w).sum()
    return w / s if s > 0 else np.zeros(k)


@dataclass(frozen=True)
class Combination:
    forecast: pd.Series  # prévision combinée, NaN hors blocs de test
    weights: pd.DataFrame  # un rang par pli : poids de chaque signal


def walk_forward(
    signals: pd.DataFrame,
    target: pd.Series,
    folds: Iterable[Fold],
    fit: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> Combination:
    """Poids estimés sur l'apprentissage de chaque pli, prévision sur son test."""
    fit = fit or ridge
    x = signals.to_numpy(dtype="float64")
    y = target.reindex(signals.index).to_numpy(dtype="float64")
    out = np.full(len(x), np.nan)
    rows = []
    for f in folds:
        w = fit(x[f.train], y[f.train])
        out[f.test] = x[f.test] @ w
        rows.append(
            {"k": f.k, "test_start": f.test_start, **dict(zip(signals.columns, w, strict=True))}
        )
    return Combination(pd.Series(out, index=signals.index, name="forecast"), pd.DataFrame(rows))
