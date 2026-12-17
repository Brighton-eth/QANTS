"""Dimensionnement des positions (FR-RISK-01).

Ciblage de volatilité plafonné par le quart de Kelly, le risque par trade et le levier.
Toutes les grandeurs sont des fractions du capital (1,0 = 100 % du capital).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant.settings import RiskConfig

Z_99 = 2.326  # quantile 99 % d'une loi normale


def target_daily_vol(cfg: RiskConfig) -> float:
    """Volatilité journalière visée : la perte du jour à 99 % égale la limite journalière."""
    return cfg.daily_loss_limit / Z_99


def trade_fraction(
    cfg: RiskConfig, stop_frac: float, edge: float | None = None, var: float | None = None
) -> float:
    """Exposition d'un trade (fraction du capital).

    ``stop_frac`` : perte relative du prix au stop (ex. 0,02 pour un stop à 2 %). Le risque
    du trade (exposition x stop) ne dépasse pas ``risk_per_trade``. Si l'espérance ``edge``
    et la variance ``var`` du rendement du trade sont connues, l'exposition est aussi
    plafonnée à ``kelly_fraction`` x Kelly (edge / var). Jamais plus que le levier maximal.
    """
    if stop_frac <= 0:
        raise ValueError("stop_frac doit être positif")
    caps = [cfg.risk_per_trade / stop_frac, cfg.max_leverage]
    if edge is not None and var is not None:
        if var <= 0:
            raise ValueError("variance nulle")
        caps.append(max(cfg.kelly_fraction * edge / var, 0.0))
    return float(min(caps))


def vol_target_scale(
    returns: pd.Series, cfg: RiskConfig, halflife: float = 20.0, min_obs: int = 10
) -> pd.Series:
    """Multiplicateur d'exposition causal : volatilité visée / volatilité EWMA observée
    jusqu'à la veille (décalage d'une période), plafonné au levier maximal."""
    vol = returns.ewm(halflife=halflife, min_periods=min_obs).std().shift(1)
    scale = target_daily_vol(cfg) / vol
    return scale.clip(upper=cfg.max_leverage).fillna(0.0).replace([np.inf], cfg.max_leverage)
