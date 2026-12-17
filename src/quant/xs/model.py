"""Modèle unique sur panel : empilement, plis walk-forward purgés, prédictions (FR-COMB-05)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import pandas as pd


class Regressor(Protocol):
    def fit(self, X: Any, y: Any) -> Any: ...
    def predict(self, X: Any) -> Any: ...


def stack(features: dict[str, pd.DataFrame], times: pd.DatetimeIndex) -> pd.DataFrame:
    """Tableaux larges -> lignes (ts, symbole) aux heures demandées, une colonne par feature."""
    cols = {n: f.loc[times].stack(future_stack=True) for n, f in features.items()}
    X = pd.DataFrame(cols)
    X.index.names = ["ts", "symbol"]
    return X


@dataclass(frozen=True)
class Fold:
    test_start: pd.Timestamp
    test_end: pd.Timestamp  # exclu


def quarterly_folds(first_test: pd.Timestamp, end: pd.Timestamp, months: int = 3) -> list[Fold]:
    """Plis de test consécutifs de ``months`` mois, de ``first_test`` à ``end`` (exclu)."""
    out = []
    s = first_test
    while s < end:
        e = min(s + pd.DateOffset(months=months), end)
        out.append(Fold(s, e))
        s = e
    return out


def walk_forward(
    X: pd.DataFrame,
    y: pd.Series,
    folds: list[Fold],
    horizon_h: int,
    make_model: Callable[[], Regressor],
    train_start: pd.Timestamp | None = None,
) -> pd.Series:
    """Fenêtre croissante ; purge : une ligne d'apprentissage n'entre que si son étiquette
    (qui court jusqu'à ts + 1 + h heures) est entièrement connue avant le début du pli."""
    ts = X.index.get_level_values("ts")
    preds = []
    for f in folds:
        cutoff = f.test_start - pd.Timedelta(hours=horizon_h + 2)
        tr = (ts <= cutoff) & y.notna().to_numpy()
        if train_start is not None:
            tr &= ts >= train_start
        te = (ts >= f.test_start) & (ts < f.test_end)
        if tr.sum() < 1000 or te.sum() == 0:
            continue
        m = make_model()
        m.fit(X[tr].to_numpy(), y[tr].to_numpy())
        preds.append(pd.Series(m.predict(X[te].to_numpy()), index=X.index[te]))
    return pd.concat(preds).rename("pred") if preds else pd.Series(dtype="float64", name="pred")


def rank_ic(pred: pd.Series, y: pd.Series) -> pd.Series:
    """IC de Spearman par heure (coupe transversale)."""
    df = pd.DataFrame({"p": pred, "y": y}).dropna()
    g = df.groupby(level=0)
    out = g.apply(lambda d: d["p"].rank().corr(d["y"].rank()) if len(d) >= 5 else np.nan)
    return out.dropna().rename("ic")
