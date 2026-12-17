"""Univers éligible à chaque heure, calculé avec le seul passé (FR-FEAT-04)."""

from __future__ import annotations

import pandas as pd

# Contrats sans risque de prix propre (stablecoins) ou indices : exclus de l'univers.
EXCLUDED = frozenset(
    {"USDCUSDT", "BUSDUSDT", "TUSDUSDT", "FDUSDUSDT", "USDPUSDT", "BTCDOMUSDT", "DEFIUSDT"}
)


def eligible(
    close: pd.DataFrame,
    quote_volume: pd.DataFrame,
    top: int = 50,
    min_history_h: int = 720,
    liquidity_window_h: int = 720,
) -> pd.DataFrame:
    """Masque booléen (ts × symbole) : coté à t, historique suffisant, top N en liquidité.

    Liquidité = volume en USDT des ``liquidity_window_h`` dernières heures (jusqu'à t
    inclus). Un contrat retiré de la cote sort de l'univers dès sa première heure sans barre.
    """
    cols = [c for c in close.columns if c not in EXCLUDED]
    c, qv = close[cols], quote_volume[cols]
    listed = c.notna()
    history = listed.cumsum() >= min_history_h
    liq = qv.fillna(0).rolling(liquidity_window_h, min_periods=1).sum()
    ok = listed & history
    rank = liq.where(ok).rank(axis=1, ascending=False, method="first")
    out = ok & (rank <= top)
    return out.reindex(columns=close.columns, fill_value=False)
