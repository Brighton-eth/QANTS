"""Features du panel, rangées entre instruments à chaque heure (FR-FEAT-04).

Chaque fonction ne lit que des barres d'horodatage <= t. Les barres sont horaires,
indexées par l'heure d'ouverture : la valeur à t utilise la clôture de la barre t, connue
à t + 1 h ; la décision est prise à ce moment et exécutée au plus tôt à la barre suivante.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import numpy as np
import pandas as pd

Panel = dict[str, pd.DataFrame]  # champ -> tableau large (ts × symbole)
FeatureFn = Callable[[Panel], pd.DataFrame]

RET_HORIZONS = (1, 4, 12, 24, 72, 168, 336)
LEAD = "BTCUSDT"


def _ln(x: pd.DataFrame) -> pd.DataFrame:
    return cast(pd.DataFrame, np.log(x))


def _ln1p(x: pd.DataFrame) -> pd.DataFrame:
    return cast(pd.DataFrame, np.log1p(x))


def _logret(close: pd.DataFrame, h: int) -> pd.DataFrame:
    return _ln(close / close.shift(h))


def _market(r: pd.DataFrame, mask: pd.DataFrame | None) -> pd.Series:
    return (r if mask is None else r.where(mask)).mean(axis=1)


def build_features(p: Panel, mask: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Toutes les features brutes : nom -> tableau large.

    ``mask`` (univers éligible, causal) sert à la moyenne de marché des résidus ;
    sans masque, moyenne sur tous les contrats cotés.
    """
    close, high, low = p["close"], p["high"], p["low"]
    qv, vol, tb = p["quote_volume"], p["volume"], p["taker_buy_base"]
    r1 = _logret(close, 1)
    out: dict[str, pd.DataFrame] = {}
    for h in RET_HORIZONS:
        rh = _logret(close, h)
        out[f"ret_{h}h"] = rh
        out[f"resid_{h}h"] = rh.sub(_market(rh, mask), axis=0)
    for w in (24, 168):
        out[f"vol_{w}h"] = r1.rolling(w, min_periods=w // 2).std()
        out[f"range_{w}h"] = _ln(high / low).rolling(w, min_periods=w // 2).mean()
    out["sharpe_168h"] = out["ret_168h"] / (out["vol_168h"] * float(np.sqrt(168)))
    out["sharpe_24h"] = out["ret_24h"] / (out["vol_24h"] * float(np.sqrt(24)))
    out["skew_168h"] = r1.rolling(168, min_periods=84).skew()
    out["max_168h"] = close / close.rolling(168, min_periods=84).max() - 1
    out["min_168h"] = close / close.rolling(168, min_periods=84).min() - 1
    out["max_720h"] = close / close.rolling(720, min_periods=360).max() - 1
    # bêta et corrélation au leader (BTC) sur 14 jours
    if LEAD in close.columns:
        lead = r1[LEAD]
        cov = r1.rolling(336, min_periods=168).cov(lead)
        var = lead.rolling(336, min_periods=168).var()
        out["beta_btc"] = cov.div(var, axis=0)
        out["corr_btc"] = r1.rolling(336, min_periods=168).corr(lead)
    # volumes et flux
    qv24 = qv.rolling(24, min_periods=12).sum()
    out["dollar_vol_720h"] = _ln1p(qv.rolling(720, min_periods=360).sum())
    out["vol_surge_24h"] = _ln1p(qv24) - _ln1p(qv.rolling(168, min_periods=84).sum() / 7)
    out["vol_surge_4h"] = _ln1p(qv.rolling(4, min_periods=2).sum() * 6) - _ln1p(qv24)
    for w in (4, 24, 168):
        b = tb.rolling(w, min_periods=max(1, w // 2)).sum()
        v = vol.rolling(w, min_periods=max(1, w // 2)).sum()
        out[f"taker_buy_{w}h"] = (b / v.where(v > 0)) - 0.5
    if "trades" in p:
        tr = p["trades"].rolling(24, min_periods=12).sum()
        out["trade_size_24h"] = _ln1p(qv24) - _ln1p(tr)
    out["illiq_168h"] = (r1.abs() / _ln1p(qv)).rolling(168, min_periods=84).mean()
    # funding (dernier taux publié <= t)
    if "funding" in p:
        f = p["funding"]
        out["funding"] = f
        out["funding_72h"] = f.rolling(72, min_periods=24).mean()
        out["funding_chg_24h"] = f - f.shift(24)
    if "oi" in p:  # positionnement (H-021) : intérêt ouvert et ratios long/court
        out.update(positioning_features(p))
    return out


def _z(x: pd.DataFrame, w: int = 720) -> pd.DataFrame:
    m = x.rolling(w, min_periods=w // 4)
    return (x - m.mean()) / m.std()


def positioning_features(p: Panel) -> dict[str, pd.DataFrame]:
    """Carburant des squeezes : intérêt ouvert qui monte, foule courte, flux preneurs.
    Valeurs publiées <= t seulement (voir quant.data.xs_metrics)."""
    oi = p["oi"].where(p["oi"] > 0)
    qv24 = p["quote_volume"].rolling(24, min_periods=12).sum()
    out = {
        "oi_chg_24h": _ln(oi / oi.shift(24)),
        "oi_chg_72h": _ln(oi / oi.shift(72)),
        "oi_to_volume": _ln(p["oi_usd"].where(p["oi_usd"] > 0) / qv24.where(qv24 > 0)),
        "ls_accounts_z": _z(_ln(p["ls_accounts"])),
        "ls_top_positions_z": _z(_ln(p["ls_top_positions"])),
        "taker_ratio_24h": _ln(p["taker_ratio"]).rolling(24, min_periods=12).mean(),
    }
    return out


def xs_rank(x: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    """Rang centré dans [-0,5 ; 0,5] parmi les instruments éligibles à chaque heure.

    Valeurs manquantes d'un instrument éligible : 0 (milieu du classement).
    """
    xm = x.where(mask)
    n = xm.notna().sum(axis=1)
    r = xm.rank(axis=1, method="average")
    centered = (r.sub(1).div((n - 1).where(n > 1), axis=0)) - 0.5
    return centered.where(mask).fillna(0).where(mask)


def asof_funding(index: pd.DatetimeIndex, funding: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Dernier taux de funding publié à chaque heure (horodatage <= t), par symbole."""
    cols = {}
    left = pd.DataFrame({"ts": index})
    for sym, f in funding.items():
        if f.empty:
            continue
        g = f[["ts", "funding_rate"]].sort_values("ts")
        g = g.assign(ts=g["ts"].astype(left["ts"].dtype))
        m = pd.merge_asof(left, g, on="ts", direction="backward")
        cols[sym] = m["funding_rate"].to_numpy()
    return pd.DataFrame(cols, index=index)
