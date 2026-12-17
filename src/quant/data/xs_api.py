"""Panel horaire en direct depuis l'API publique des perpétuels (paper trading, T-10.6).

Même schéma que les archives (quant.data.xs) : barres 1 h normalisées, funding par
symbole. Seules les barres CLOSES sont gardées. Hôte : fapi.binance.com (données de
marché publiques, sans clé).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pandas as pd
import requests

from quant.data import binance
from quant.xs.universe import EXCLUDED

REST = "https://fapi.binance.com/fapi/v1"


# ---------------------------------------------------------------- fonctions pures


def perpetual_usdt(exchange_info: dict[str, Any]) -> list[str]:
    return sorted(
        s["symbol"]
        for s in exchange_info.get("symbols", [])
        if s.get("contractType") == "PERPETUAL"
        and s.get("quoteAsset") == "USDT"
        and s.get("status") == "TRADING"
        and s["symbol"] not in EXCLUDED
    )


def top_by_volume(tickers: list[dict[str, Any]], allowed: list[str], n: int) -> list[str]:
    vol = {t["symbol"]: float(t.get("quoteVolume") or 0) for t in tickers}
    return sorted((s for s in allowed if s in vol), key=lambda s: -vol[s])[:n]


def klines_frame(rows: list[list[Any]], now: pd.Timestamp) -> pd.DataFrame:
    """Réponse /klines -> barres normalisées, sans la barre en cours."""
    if not rows:
        return pd.DataFrame(columns=binance.BAR_COLS)
    df = binance.normalize_klines(pd.DataFrame(rows), "binance_um")
    return df[df["ts"] + pd.Timedelta(hours=1) <= now].reset_index(drop=True)


def funding_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["ts", "interval_h", "funding_rate"])
    df = pd.DataFrame(rows)
    out = pd.DataFrame(
        {
            "ts": binance.to_utc(df["fundingTime"]),
            "interval_h": float("nan"),
            "funding_rate": df["fundingRate"].astype("float64"),
        }
    )
    return out.sort_values("ts").reset_index(drop=True)


# ---------------------------------------------------------------- entrées-sorties


def _get(path: str, params: dict[str, Any] | None = None) -> Any:
    r = requests.get(f"{REST}/{path}", params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def candidates(n: int = 120) -> list[str]:
    """Contrats USDT cotés, les ``n`` plus liquides sur 24 h (pré-filtre de l'univers)."""
    allowed = perpetual_usdt(_get("exchangeInfo"))
    return top_by_volume(_get("ticker/24hr"), allowed, n)


def fetch(
    symbols: list[str], now: pd.Timestamp, hours: int = 1000
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Barres 1 h closes (``hours`` dernières) et funding des 30 derniers jours."""

    def one(sym: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        k = _get("klines", {"symbol": sym, "interval": "1h", "limit": min(hours, 1500)})
        f = _get("fundingRate", {"symbol": sym, "limit": 1000})
        return klines_frame(k, now), funding_frame(f)

    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, symbols))
    bars = {s: b for s, (b, _) in zip(symbols, res, strict=True) if len(b)}
    fund = {s: f for s, (_, f) in zip(symbols, res, strict=True) if len(f)}
    return bars, fund


def last_prices(symbols: list[str]) -> dict[str, float]:
    rows = _get("ticker/price")
    want = set(symbols)
    return {r["symbol"]: float(r["price"]) for r in rows if r["symbol"] in want}
