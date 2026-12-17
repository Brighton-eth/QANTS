"""Backtest événementiel (FR-BT-01, 03, 04 ; T-4.2).

Barre par barre, avec de vrais ordres :

- marché : envoyé à la clôture de t (décision), rempli à l'ouverture de t+lag au prix
  d'ouverture, coût taker (frais + demi-spread + glissement) ;
- limite : prix = clôture de la décision, décalé de ``offset_bp`` du côté passif. Un achat
  n'est rempli que si le prix passe STRICTEMENT sous la limite (plus bas < limite), une
  vente que si le plus haut dépasse strictement la limite. Option file d'attente :
  ``penetration_bp`` exige de traverser la limite d'autant. Ouverture au-delà de la limite :
  remplissage à l'ouverture (meilleur prix). Coût maker. Durée de vie ``ttl`` barres, puis
  annulation, ou ordre au marché à l'ouverture suivante si ``fallback_market`` (ou, avec
  ``fallback_exit``, seulement pour une sortie : une position n'est jamais laissée ouverte).

Le P&L suit la convention du mode vectorisé (fraction du capital, référence = clôture
précédente) : avec des ordres au marché, les deux modes donnent le même résultat.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from quant.backtest.costs import BP, CostModel
from quant.backtest.vectorized import BacktestRefused, Result, funding_by_bar


@dataclass(frozen=True)
class OrderPolicy:
    kind: Literal["market", "limit"] = "market"
    offset_bp: float = 0.0
    ttl: int = 1
    penetration_bp: float = 0.0
    fallback_market: bool = False
    fallback_exit: bool = False  # sortie (réduction vers 0) non remplie : marché à l'expiration

    def __post_init__(self) -> None:
        if self.ttl < 1 or self.offset_bp < 0 or self.penetration_bp < 0:
            raise ValueError("ttl >= 1, offset_bp >= 0, penetration_bp >= 0")


@dataclass(frozen=True)
class EventResult(Result):
    fills: pd.DataFrame = field(default_factory=pd.DataFrame)
    cancelled: int = 0


def run(
    bars: pd.DataFrame,
    target: pd.Series,
    cost: CostModel,
    *,
    policy: OrderPolicy | None = None,
    funding: pd.DataFrame | None = None,
    lag: int = 1,
    max_leverage: float | None = None,
) -> EventResult:
    """Backtest événementiel ; ``bars`` : open, high, low, close indexés par début de barre."""
    if not isinstance(cost, CostModel):
        raise BacktestRefused("pas de backtest sans coûts (config/costs.yaml)")
    if lag < 1:
        raise BacktestRefused("décision à la clôture de t, exécution au plus tôt à t+1 (lag >= 1)")
    pol = policy or OrderPolicy()
    tgt = target.reindex(bars.index).fillna(0.0).to_numpy(dtype="float64")
    if max_leverage is not None and len(tgt) and np.abs(tgt).max() > max_leverage:
        raise BacktestRefused(f"position au-delà du levier maximal {max_leverage}")
    o = bars["open"].to_numpy(dtype="float64")
    c = bars["close"].to_numpy(dtype="float64")
    hi = bars["high"].to_numpy(dtype="float64") if "high" in bars else np.maximum(o, c)
    lo = bars["low"].to_numpy(dtype="float64") if "low" in bars else np.minimum(o, c)
    n = len(c)
    held = np.zeros(n)
    gross = np.zeros(n)
    costs = np.zeros(n)
    taker, maker = cost.rate("taker"), cost.rate("maker")
    pen = pol.penetration_bp * BP
    fills: list[tuple[pd.Timestamp, float, float, float, str]] = []
    cancelled = 0
    h = 0.0
    pending: tuple[float, float, int, bool] | None = None  # (désiré, limite, expire, marché)
    last_wanted = 0.0
    for k in range(n):
        ref = c[k - 1] if k else o[k]
        if k >= lag:
            want = tgt[k - lag]
            if want != last_wanted:
                last_wanted = want
                pending = None
                if want != h:
                    if pol.kind == "market":
                        pending = (want, np.nan, k, True)
                    else:
                        side = 1.0 if want > h else -1.0
                        px = c[k - lag] * (1 - side * pol.offset_bp * BP)
                        pending = (want, px, k + pol.ttl - 1, False)
        fill_px = np.nan
        rate = 0.0
        if pending is not None:
            want, px, expires, is_market = pending
            if is_market:
                fill_px, rate = o[k], taker
            else:
                side = 1.0 if want > h else -1.0
                trig = px * (1 - side * pen)
                if side > 0 and o[k] < trig:
                    fill_px = o[k]
                elif side > 0 and lo[k] < trig:
                    fill_px = px
                elif side < 0 and o[k] > trig:
                    fill_px = o[k]
                elif side < 0 and hi[k] > trig:
                    fill_px = px
                rate = maker
            if np.isfinite(fill_px):
                gross[k] = (h * (fill_px - ref) + want * (c[k] - fill_px)) / ref
                costs[k] = abs(want - h) * rate
                fills.append(
                    (bars.index[k], h, want, float(fill_px), "taker" if is_market else "maker")
                )
                h = want
                pending = None
            else:
                gross[k] = h * (c[k] - ref) / ref
                if k >= expires:
                    cancelled += 1
                    exit_ = abs(want) < abs(h)
                    to_market = pol.fallback_market or (pol.fallback_exit and exit_)
                    pending = (want, np.nan, k + 1, True) if to_market else None
        else:
            gross[k] = h * (c[k] - ref) / ref
        held[k] = h
    idx = bars.index
    held_s = pd.Series(held, index=idx, name="held")
    fund = funding_by_bar(held_s, cost, funding)
    gross_s = pd.Series(gross, index=idx, name="gross")
    costs_s = pd.Series(costs, index=idx, name="costs")
    return EventResult(
        held=held_s,
        gross=gross_s,
        costs=costs_s,
        funding=fund,
        net=(gross_s - costs_s - fund).rename("net"),
        fills=pd.DataFrame(fills, columns=["ts", "from", "to", "price", "liquidity"]),
        cancelled=cancelled,
    )
