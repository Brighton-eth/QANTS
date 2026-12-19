"""Historique de funding des perpétuels Hyperliquid (H-027).

API publique ``POST https://api.hyperliquid.xyz/info``, type ``fundingHistory`` : au plus
500 règlements par réponse, on avance depuis le dernier horodatage. Chaque ligne est un
règlement payé à son horodatage (toutes les 8 h au lancement en 2023, toutes les heures
ensuite) : le moteur somme les règlements, comme pour Binance.
Stockage : data/xs/hl_funding/instrument=<COIN>/data.parquet.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from quant.data.xs import XS

INFO_URL = "https://api.hyperliquid.xyz/info"
COINS = ("BTC", "ETH")
PAGE = 500

Post = Callable[[dict[str, Any]], list[dict[str, Any]]]


def _http_post(session: requests.Session) -> Post:
    def post(body: dict[str, Any]) -> list[dict[str, Any]]:
        for attempt in range(5):
            r = session.post(INFO_URL, json=body, timeout=30)
            if r.status_code == 429:
                time.sleep(2 * (attempt + 1))
                continue
            r.raise_for_status()
            out: list[dict[str, Any]] = r.json()
            return out
        raise RuntimeError("Hyperliquid : trop de requêtes")

    return post


def funding_history(coin: str, start_ms: int, end_ms: int, post: Post) -> pd.DataFrame:
    """Tous les règlements entre ``start_ms`` et ``end_ms``, sans doublon."""
    rows: list[dict[str, Any]] = []
    s = start_ms
    while s < end_ms:
        page = post({"type": "fundingHistory", "coin": coin, "startTime": s, "endTime": end_ms})
        if not page:
            break
        rows.extend(page)
        last = max(int(p["time"]) for p in page)
        if len(page) < PAGE or last < s:
            break
        s = last + 1
    df = pd.DataFrame(
        {
            "ts": pd.to_datetime([int(p["time"]) for p in rows], unit="ms", utc=True),
            "funding_rate": [float(p["fundingRate"]) for p in rows],
            "premium": [float(p["premium"]) for p in rows],
        }
    )
    return df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def path(coin: str, root: Path | None = None) -> Path:
    return (root or XS) / "hl_funding" / f"instrument={coin}" / "data.parquet"


def ingest(
    coins: tuple[str, ...] = COINS,
    start: str = "2023-01-01",
    end: str | None = None,
    root: Path | None = None,
    post: Post | None = None,
    progress: Callable[[str], None] = print,
) -> dict[str, int]:
    post = post or _http_post(requests.Session())
    s = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    e = int((pd.Timestamp(end, tz="UTC") if end else pd.Timestamp.now(tz="UTC")).timestamp() * 1000)
    done = {}
    for c in coins:
        df = funding_history(c, s, e, post)
        p = path(c, root)
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(p, index=False)
        done[c] = len(df)
        if len(df):
            a, b = df["ts"].min(), df["ts"].max()
            progress(f"{c} : {len(df)} règlements, {a:%Y-%m-%d} -> {b:%Y-%m-%d}")
    return done


def read(coins: tuple[str, ...] = COINS, root: Path | None = None) -> dict[str, pd.DataFrame]:
    return {c: pd.read_parquet(path(c, root)) for c in coins if path(c, root).exists()}
