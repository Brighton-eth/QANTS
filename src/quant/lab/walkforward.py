"""Validation walk-forward purgée avec embargo (FR-LAB-05, T-3.4).

La partie recherche est coupée en ``n_folds + 1`` blocs contigus de même durée. Le pli k
teste sur le bloc k et apprend sur tout ce qui précède (fenêtre croissante), moins :

- la purge : toute observation dont l'étiquette se termine au début du test ou après
  (fin d'étiquette = t + horizon, ou ``label_end`` pour la triple barrière) ;
- l'embargo : une marge supplémentaire avant le début du test, contre l'autocorrélation.

Le découpage refuse toute donnée du bloc final : il ne s'applique qu'à la partie recherche.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant.lab import split


@dataclass(frozen=True)
class Fold:
    k: int
    train: np.ndarray  # masque booléen sur l'index
    test: np.ndarray
    train_end: pd.Timestamp | None  # dernière observation d'apprentissage gardée
    test_start: pd.Timestamp
    test_end: pd.Timestamp

    @property
    def n_train(self) -> int:
        return int(self.train.sum())

    @property
    def n_test(self) -> int:
        return int(self.test.sum())

    def to_dict(self) -> dict[str, object]:
        return {
            "k": self.k,
            "train_end": str(self.train_end) if self.train_end is not None else None,
            "test_start": str(self.test_start),
            "test_end": str(self.test_end),
            "n_train": self.n_train,
            "n_test": self.n_test,
        }


class FinalBlockLeak(RuntimeError):
    """Le découpage a reçu des données du bloc final."""


def folds(
    index: pd.DatetimeIndex,
    n_folds: int = 5,
    horizon: pd.Timedelta | str = "60min",
    embargo: pd.Timedelta | str = "60min",
    label_end: pd.Series | None = None,
    boundary: pd.Timestamp | None = None,
) -> Iterator[Fold]:
    """Plis walk-forward purgés ; ``index`` trié, partie recherche uniquement."""
    if n_folds < 1:
        raise ValueError("n_folds doit être >= 1")
    if len(index) == 0:
        return
    if not index.is_monotonic_increasing:
        raise ValueError("index non trié")
    limit = boundary if boundary is not None else split.final_block_start()
    if index[-1] >= limit:
        raise FinalBlockLeak(f"données à partir du {limit.date()} : bloc final verrouillé")
    h = pd.Timedelta(horizon)
    emb = pd.Timedelta(embargo)
    if h < pd.Timedelta(0) or emb < pd.Timedelta(0):
        raise ValueError("horizon et embargo doivent être positifs")

    if label_end is not None:
        ends = pd.DatetimeIndex(label_end.reindex(index))
        # étiquette inconnue : prudence, on la considère comme ouverte jusqu'à la fin
        ends = ends.where(~np.asarray(ends.isna()), index[-1] + pd.Timedelta(1, "ns"))
    else:
        ends = index + h
    ends_emb = ends + emb

    edges = pd.date_range(index[0], index[-1], periods=n_folds + 2)
    for k in range(1, n_folds + 1):
        lo, hi = edges[k], edges[k + 1]
        test = np.asarray((index >= lo) & ((index <= hi) if k == n_folds else (index < hi)))
        if not test.any():
            continue
        test_start = index[test][0]
        train = np.asarray((index < test_start) & (ends_emb < test_start))
        yield Fold(
            k=k,
            train=train,
            test=test,
            train_end=index[train][-1] if train.any() else None,
            test_start=test_start,
            test_end=index[test][-1],
        )
