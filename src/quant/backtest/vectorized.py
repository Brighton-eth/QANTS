"""Backtest vectorisé (FR-BT-01, FR-BT-02, FR-BT-04 ; T-4.1).

Conventions (identiques au mode événementiel) :

- ``target`` : position voulue, décidée à la clôture de la barre t, en fraction du capital
  (1 = 100 % long, -0,5 = 50 % court). NaN = à plat.
- Exécution au plus tôt à l'ouverture de la barre t + ``lag`` (lag >= 1, règle 3).
- P&L en fraction du capital, sans capitalisation, prix de référence = clôture précédente :
  la barre k rapporte [held_{k-1}·(open_k − close_{k-1}) + held_k·(close_k − open_k)] / close_{k-1}.
  À position constante, c'est exactement le rendement de clôture à clôture.
- Coûts obligatoires : |held_k − held_{k−1}| × taux de la venue au moment du remplissage.
- Funding (venues perpétuelles) obligatoire : imputé à la barre qui contient le paiement,
  sur la position détenue juste avant (CostModel.funding_cost).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant.backtest.costs import CostModel, Liquidity


class BacktestRefused(ValueError):
    """Backtest impossible : coûts, funding ou levier non conformes."""


@dataclass(frozen=True)
class Result:
    held: pd.Series  # position détenue pendant chaque barre (après remplissage à l'ouverture)
    gross: pd.Series  # P&L brut par barre
    costs: pd.Series  # coûts de transaction par barre (positifs)
    funding: pd.Series  # funding payé (positif) ou reçu (négatif) par barre
    net: pd.Series  # gross − costs − funding

    @property
    def n_trades(self) -> int:
        d = self.held.diff().fillna(self.held)
        return int((d != 0).sum())

    @property
    def turnover(self) -> float:
        """Somme des variations absolues de position (en capital)."""
        return float(self.held.diff().fillna(self.held).abs().sum())

    def summary(self) -> dict[str, float]:
        return {
            "gross": float(self.gross.sum()),
            "costs": float(self.costs.sum()),
            "funding": float(self.funding.sum()),
            "net": float(self.net.sum()),
            "n_trades": self.n_trades,
            "turnover": self.turnover,
        }


def held_positions(target: pd.Series, lag: int = 1) -> pd.Series:
    """Position détenue pendant chaque barre : décision à t, remplie à l'ouverture de t+lag."""
    if lag < 1:
        raise BacktestRefused("décision à la clôture de t, exécution au plus tôt à t+1 (lag >= 1)")
    return target.fillna(0.0).shift(lag).fillna(0.0).rename("held")


def funding_by_bar(held: pd.Series, cost: CostModel, funding: pd.DataFrame | None) -> pd.Series:
    """Funding imputé à la barre qui contient chaque paiement (0 hors venues à funding)."""
    zero = pd.Series(0.0, index=held.index, name="funding")
    if not cost.funding:
        return zero
    if funding is None:
        raise BacktestRefused(f"{cost.venue} : funding obligatoire pour une position en perpétuel")
    idx = pd.DatetimeIndex(held.index)
    f = funding[(funding["ts"] > idx[0]) & (funding["ts"] <= idx[-1])]
    paid = cost.funding_cost(held, f)
    if paid.empty:
        return zero
    bar = idx.searchsorted(pd.DatetimeIndex(paid.index), side="right") - 1
    out = np.zeros(len(idx))
    np.add.at(out, bar, paid.to_numpy())
    return pd.Series(out, index=held.index, name="funding")


def run(
    bars: pd.DataFrame,
    target: pd.Series,
    cost: CostModel,
    *,
    funding: pd.DataFrame | None = None,
    liquidity: Liquidity = "taker",
    lag: int = 1,
    max_leverage: float | None = None,
) -> Result:
    """Backtest vectorisé ; ``bars`` : open, close indexés par le début de barre (UTC)."""
    if not isinstance(cost, CostModel):
        raise BacktestRefused("pas de backtest sans coûts (config/costs.yaml)")
    tgt = target.reindex(bars.index)
    if max_leverage is not None and float(tgt.abs().max(skipna=True) or 0.0) > max_leverage:
        raise BacktestRefused(f"position au-delà du levier maximal {max_leverage}")
    held = held_positions(tgt, lag)
    o = bars["open"].to_numpy(dtype="float64")
    c = bars["close"].to_numpy(dtype="float64")
    h = held.to_numpy()
    prev_h = np.r_[0.0, h[:-1]]
    prev_c = np.r_[o[0], c[:-1]]
    gross = (prev_h * (o - prev_c) + h * (c - o)) / prev_c
    costs = np.abs(h - prev_h) * cost.rate(liquidity)
    fund = funding_by_bar(held, cost, funding)
    gross_s = pd.Series(gross, index=bars.index, name="gross")
    costs_s = pd.Series(costs, index=bars.index, name="costs")
    net = (gross_s - costs_s - fund).rename("net")
    return Result(held=held, gross=gross_s, costs=costs_s, funding=fund, net=net)
