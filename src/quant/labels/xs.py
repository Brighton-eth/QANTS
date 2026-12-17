"""Étiquettes du panel : rendement futur relatif au panel éligible (FR-COMB-05).

Seul paquet autorisé à lire l'avenir. Décision à la clôture de la barre t (connue à
t + 1 h), exécution à la clôture de la barre t + 1 : la cible couvre les barres
t + 2 à t + 1 + h, soit log(close[t + 1 + h] / close[t + 1]).
"""

from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd


def forward_relative(
    close: pd.DataFrame,
    mask: pd.DataFrame,
    h: int,
    funding_events: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Rendement log futur sur h heures, moins sa moyenne parmi les éligibles à t.

    Avec ``funding_events`` (taux payés, rangés par barre), la cible est nette du funding
    qu'un long paierait sur les barres t + 2 à t + 1 + h : c'est ce que le portefeuille
    encaisse réellement. Un contrat retiré de la cote pendant l'horizon garde son dernier
    prix (règlement). NaN hors univers ou si le contrat n'a pas de prix à t + 1.
    """
    if h < 1:
        raise ValueError("horizon h >= 1 heure")
    entry = close.shift(-1)
    exit_ = close.ffill().shift(-(1 + h))
    fwd = cast(pd.DataFrame, np.log(exit_ / entry))
    if funding_events is not None:
        cum = funding_events.reindex_like(close).fillna(0.0).cumsum()
        fwd = fwd - (cum.shift(-(1 + h)) - cum.shift(-1))
    fwd = fwd.where(mask)
    return fwd.sub(fwd.mean(axis=1), axis=0)
