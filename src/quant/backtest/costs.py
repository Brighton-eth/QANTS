"""Modèle de coûts par venue (FR-BT-02). Règle 2 de CLAUDE.md : pas de backtest sans coûts.

Coût d'une transaction, en fraction du notionnel échangé :
    frais (maker ou taker) + demi-spread + glissement
Le funding des perpétuels est un flux séparé : une position longue paie un taux positif,
une position courte le reçoit.

``estimate_half_spread_bp`` estime le demi-spread effectif à partir des barres OHLC
(Abdi et Ranaldo, 2017) pour calibrer ``half_spread_bp`` dans config/costs.yaml.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from quant import settings

BP = 1e-4
Liquidity = Literal["maker", "taker"]


@dataclass(frozen=True)
class CostModel:
    """Coûts d'une venue ; se construit uniquement depuis config/costs.yaml."""

    venue: str
    maker_bp: float
    taker_bp: float
    half_spread_bp: float
    slippage_bp: float
    funding: bool

    @classmethod
    def for_venue(cls, venue: str, cfg: settings.CostsConfig | None = None) -> CostModel:
        cfg = cfg or settings.load_costs()
        if venue not in cfg.venues:
            raise KeyError(f"aucun coût défini pour {venue} dans config/costs.yaml")
        return cls(venue=venue, **cfg.venues[venue].model_dump())

    def rate(self, liquidity: Liquidity = "taker") -> float:
        """Coût d'une transaction en fraction du notionnel.

        Un ordre limite exécuté (maker) ne paie ni spread ni glissement.
        """
        if liquidity == "maker":
            return self.maker_bp * BP
        return (self.taker_bp + self.half_spread_bp + self.slippage_bp) * BP

    def trading_cost(self, positions: pd.Series, liquidity: Liquidity = "taker") -> pd.Series:
        """Coût de chaque changement de position (en fraction du capital, positions en levier).

        La première position est comptée depuis 0.
        """
        turnover = positions.diff().abs()
        turnover.iloc[0] = abs(positions.iloc[0])
        return turnover * self.rate(liquidity)

    def funding_cost(self, positions: pd.Series, funding: pd.DataFrame) -> pd.Series:
        """Funding payé (positif) ou reçu (négatif) à chaque paiement, en fraction du capital.

        ``positions`` est indexé par le début de barre ; la position retenue est celle de la
        barre qui précède strictement l'horodatage du paiement.
        """
        ts = pd.DatetimeIndex(funding["ts"])
        if not self.funding:
            return pd.Series(0.0, index=ts, name="funding")
        pos = positions.sort_index()
        i = pd.DatetimeIndex(pos.index).searchsorted(ts, side="left") - 1
        held = np.where(i >= 0, pos.to_numpy()[np.maximum(i, 0)], 0.0)
        return pd.Series(held * funding["funding_rate"].to_numpy(), index=ts, name="funding")


def estimate_half_spread_bp(bars: pd.DataFrame) -> float:
    """Demi-spread effectif moyen en pb, estimateur d'Abdi-Ranaldo (2017) sur barres OHLC.

    s² = 4 · E[(c_t − η_t)(c_t − η_{t+1})], η = moyenne des log high et log low.
    Les covariances négatives (bruit) sont ramenées à 0, comme dans l'article.
    Diagnostic de calibration (lit t+1) : ne sert jamais de feature.
    """
    c = np.log(bars["close"].to_numpy())
    eta = (np.log(bars["high"].to_numpy()) + np.log(bars["low"].to_numpy())) / 2
    prod = (c[:-1] - eta[:-1]) * (c[:-1] - eta[1:])
    s2 = max(4 * float(np.nanmean(prod)), 0.0)
    return float(np.sqrt(s2) / 2 / BP)


def calibration_report(bars: pd.DataFrame, venue: str) -> dict[str, object]:
    """Demi-spread estimé par mois et sur les 90 derniers jours, comparé à la config."""
    model = CostModel.for_venue(venue)
    month = bars["ts"].dt.strftime("%Y-%m")
    monthly = {str(m): round(estimate_half_spread_bp(g), 3) for m, g in bars.groupby(month)}
    recent = bars[bars["ts"] >= bars["ts"].iloc[-1] - pd.Timedelta(days=90)]
    est = estimate_half_spread_bp(recent)
    return {
        "venue": venue,
        "half_spread_bp_90d": round(est, 3),
        "half_spread_bp_config": model.half_spread_bp,
        "config_prudent": model.half_spread_bp >= est,
        "taker_round_trip_bp": round(2 * model.rate("taker") / BP, 2),
        "monthly_half_spread_bp": monthly,
    }
