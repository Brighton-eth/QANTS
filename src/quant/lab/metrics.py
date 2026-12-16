"""Métriques de validation (FR-LAB-06).

Références : Bailey et López de Prado, « The Sharpe Ratio Efficient Frontier » (2012) pour
le PSR et le MinTRL, et « The Deflated Sharpe Ratio » (2014) pour le DSR.
Les Sharpe passés à psr, dsr et min_trl sont PAR PÉRIODE (non annualisés).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

EULER_GAMMA = 0.5772156649015329


def sharpe(r: np.ndarray | pd.Series) -> float:
    x = np.asarray(r, dtype="float64")
    x = x[np.isfinite(x)]
    sd = x.std(ddof=1)
    return float(x.mean() / sd) if sd > 0 else 0.0


def _sr_std_term(sr: float, g3: float, g4: float) -> float:
    """1 − γ3·SR + (γ4 − 1)/4·SR², γ4 = kurtosis non centrée (3 pour une loi normale)."""
    return 1 - g3 * sr + (g4 - 1) / 4 * sr**2


def psr(sr: float, n: int, g3: float = 0.0, g4: float = 3.0, sr_star: float = 0.0) -> float:
    """Probabilité que le vrai Sharpe dépasse sr_star (Probabilistic Sharpe Ratio)."""
    if n < 2:
        return float("nan")
    return float(norm.cdf((sr - sr_star) * np.sqrt(n - 1) / np.sqrt(_sr_std_term(sr, g3, g4))))


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """Sharpe maximal attendu parmi N essais sans talent (seuil SR0 du DSR)."""
    if n_trials < 2:
        return 0.0
    n = n_trials
    return float(
        np.sqrt(sr_variance)
        * ((1 - EULER_GAMMA) * norm.ppf(1 - 1 / n) + EULER_GAMMA * norm.ppf(1 - 1 / (n * np.e)))
    )


def dsr(
    sr: float,
    n: int,
    n_trials: int,
    g3: float = 0.0,
    g4: float = 3.0,
    sr_variance: float | None = None,
) -> float:
    """Deflated Sharpe Ratio : PSR au seuil du meilleur Sharpe attendu par hasard.

    ``sr_variance`` : variance des Sharpe (par période) des essais. À défaut, variance
    d'estimation d'un Sharpe sous l'hypothèse nulle, (1 − γ3·SR + (γ4−1)/4·SR²)/(n − 1).
    """
    if sr_variance is None:
        sr_variance = _sr_std_term(0.0, g3, g4) / (n - 1)
    return psr(sr, n, g3, g4, expected_max_sharpe(n_trials, sr_variance))


def min_trl(
    sr: float, g3: float = 0.0, g4: float = 3.0, sr_star: float = 0.0, alpha: float = 0.05
) -> float:
    """Nombre minimal d'observations pour que PSR(sr_star) ≥ 1 − alpha."""
    if sr <= sr_star:
        return float("inf")
    return float(1 + _sr_std_term(sr, g3, g4) * (norm.ppf(1 - alpha) / (sr - sr_star)) ** 2)


def max_drawdown(r: np.ndarray | pd.Series) -> float:
    """Perte maximale depuis un sommet, rendements simples, en fraction positive."""
    eq = np.cumprod(1 + np.nan_to_num(np.asarray(r, dtype="float64")))
    peak = np.maximum.accumulate(np.r_[1.0, eq])[1:]
    return float(np.max(1 - eq / peak)) if len(eq) else 0.0


@dataclass(frozen=True)
class Report:
    n_obs: int
    sharpe: float
    sharpe_annual: float
    skew: float
    kurtosis: float
    psr: float
    dsr: float
    n_trials: int
    min_trl: float
    max_drawdown: float
    n_trades: int
    turnover: float

    def to_dict(self) -> dict[str, float | int]:
        return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def evaluate(
    returns: pd.Series,
    periods_per_year: float,
    n_trials: int,
    positions: pd.Series | None = None,
    sr_variance: float | None = None,
) -> Report:
    """Toutes les métriques d'une série de rendements NETS de coûts."""
    x = returns.dropna().to_numpy(dtype="float64")
    sr = sharpe(x)
    g3 = float(skew(x)) if len(x) > 2 else 0.0
    g4 = float(kurtosis(x, fisher=False)) if len(x) > 3 else 3.0
    if positions is not None:
        dp = positions.fillna(0).diff().fillna(positions.fillna(0))
        n_trades = int((dp != 0).sum())
        turnover = float(dp.abs().sum() / max(len(positions), 1) * periods_per_year)
    else:
        n_trades, turnover = 0, 0.0
    return Report(
        n_obs=len(x),
        sharpe=sr,
        sharpe_annual=sr * float(np.sqrt(periods_per_year)),
        skew=g3,
        kurtosis=g4,
        psr=psr(sr, len(x), g3, g4),
        dsr=dsr(sr, len(x), n_trials, g3, g4, sr_variance),
        n_trials=n_trials,
        min_trl=min_trl(sr, g3, g4),
        max_drawdown=max_drawdown(x),
        n_trades=n_trades,
        turnover=turnover,
    )
