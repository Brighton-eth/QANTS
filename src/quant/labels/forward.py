"""Rendements futurs (cibles de l'IC). Seul paquet autorisé à lire l'avenir (CLAUDE.md)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def forward_return(close: pd.Series, h: int) -> pd.Series:
    """Rendement log de t à t + h minutes ; NaN si un trou de données coupe l'horizon."""
    if h < 1:
        raise ValueError("horizon h >= 1 minute")
    idx = pd.DatetimeIndex(close.index)
    fut = close.shift(-h)
    gap = pd.Series(idx, index=close.index).shift(-h) - pd.Series(idx, index=close.index)
    out = np.log(fut / close).where(gap == pd.Timedelta(minutes=h))
    return out.rename(f"fwd_{h}")
