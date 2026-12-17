"""Données d'un backtest : barres d'exécution, coûts et funding de la venue (T-4.3).

Une position en perpétuel paie ou reçoit le funding : le backtest refuse de tourner si
l'historique de funding ne couvre pas la période ou présente un trou (paiement manquant),
plutôt que de supposer un funding nul.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from quant.backtest.costs import CostModel
from quant.backtest.vectorized import BacktestRefused
from quant.data import store

MAX_GAP_FACTOR = 1.5  # écart toléré entre deux paiements, en multiples de l'intervalle


@dataclass(frozen=True)
class Market:
    symbol: str
    venue: str
    bars: pd.DataFrame  # open, high, low, close, volume ; index ts (début de barre, UTC)
    cost: CostModel
    funding: pd.DataFrame | None  # ts, funding_rate (venues à funding seulement)


def check_funding(funding: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> None:
    """Refuse un funding qui ne couvre pas [start, end] ou dont un paiement manque."""
    f = funding.sort_values("ts")
    f = f[(f["ts"] >= start - pd.Timedelta("1D")) & (f["ts"] <= end + pd.Timedelta("1D"))]
    if f.empty:
        raise BacktestRefused("aucun paiement de funding sur la période du backtest")
    step = (
        pd.to_timedelta(f["interval_h"], unit="h")
        if "interval_h" in f
        else pd.Series(pd.Timedelta("8h"), index=f.index)
    )
    if f["ts"].iloc[0] > start + step.iloc[0] or f["ts"].iloc[-1] < end - step.iloc[-1]:
        raise BacktestRefused(
            f"funding de {f['ts'].iloc[0]:%Y-%m-%d} à {f['ts'].iloc[-1]:%Y-%m-%d} : "
            f"ne couvre pas {start:%Y-%m-%d} -> {end:%Y-%m-%d}"
        )
    gaps = f["ts"].diff().iloc[1:]
    bad = gaps > step.iloc[1:] * MAX_GAP_FACTOR
    if bad.any():
        at = f["ts"].iloc[1:][bad].iloc[0]
        raise BacktestRefused(f"trou dans le funding avant {at:%Y-%m-%d %H:%M} UTC")


def load(
    symbol: str,
    venue: str = "binance_spot",
    start: str | None = None,
    end: str | None = None,
    root: Path | None = None,
) -> Market:
    """Barres de la venue d'exécution, son modèle de coûts et, s'il le faut, son funding."""
    cost = CostModel.for_venue(venue)
    bars = store.read_bars(
        symbol, ["ts", "open", "high", "low", "close", "volume"], venue, start, end, root
    ).set_index("ts")
    funding = None
    if cost.funding:
        if not store.has_funding(symbol, root):
            raise BacktestRefused(f"{symbol} [{venue}] : funding absent (quant data binance)")
        funding = store.read_funding(symbol, root)
        idx = pd.DatetimeIndex(bars.index)
        check_funding(funding, idx[0], idx[-1])
    return Market(symbol, venue, bars, cost, funding)
