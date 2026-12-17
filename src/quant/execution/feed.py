"""Flux temps réel (FR-ING-06) : barres 1 min par WebSocket, positionnement par REST.

Les barres viennent du flux kline du compte démo (mêmes prix que les ordres) ; une barre
n'est utilisée qu'une fois close (champ ``x``). Le ratio long/court des comptes vient de
l'API publique des perpétuels (lecture seule, sans clé), pris tel que reçu.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import pandas as pd

DEMO_WS = "wss://demo-fstream.binance.com/stream"
PUBLIC_REST = "https://fapi.binance.com"
LS_PATH = "/futures/data/globalLongShortAccountRatio"


@dataclass(frozen=True)
class Bar:
    symbol: str
    ts: pd.Timestamp  # début de la minute (convention des archives)
    open: float
    high: float
    low: float
    close: float
    volume: float


def is_kline(msg: dict[str, Any]) -> bool:
    """Message kline, barre close ou non : une donnée de prix fraîche pour le coupe-circuit."""
    data = msg.get("data", msg)
    return data.get("e") == "kline" and bool(data.get("k"))


def parse_kline(msg: dict[str, Any]) -> Bar | None:
    """Message combiné ``{"stream":…, "data":{"e":"kline","k":{…}}}`` -> barre close."""
    data = msg.get("data", msg)
    k = data.get("k") if data.get("e") == "kline" else None
    if not k or not k.get("x"):
        return None
    return Bar(
        str(k["s"]),
        pd.Timestamp(int(k["t"]), unit="ms", tz="UTC"),
        float(k["o"]),
        float(k["h"]),
        float(k["l"]),
        float(k["c"]),
        float(k["v"]),
    )


class BarBook:
    """Dernières barres closes par instrument ; signale les minutes manquantes."""

    def __init__(self) -> None:
        self.last: dict[str, Bar] = {}
        self.gaps: list[tuple[str, pd.Timestamp, int]] = []

    def add(self, bar: Bar) -> bool:
        """True si la barre est nouvelle (doublons et retards ignorés)."""
        prev = self.last.get(bar.symbol)
        if prev is not None and bar.ts <= prev.ts:
            return False
        if prev is not None and (missing := int((bar.ts - prev.ts) / pd.Timedelta("1min")) - 1):
            self.gaps.append((bar.symbol, bar.ts, missing))
        self.last[bar.symbol] = bar
        return True


def stream_url(symbols: list[str], base: str = DEMO_WS) -> str:
    return base + "?streams=" + "/".join(f"{s.lower()}@kline_1m" for s in symbols)


async def stream_bars(
    symbols: list[str],
    on_bar: Callable[[Bar], Awaitable[None]],
    on_alive: Callable[[pd.Timestamp], None],
    stop: asyncio.Event,
    url: str | None = None,
    on_data: Callable[[pd.Timestamp], None] | None = None,
) -> None:
    """Boucle WebSocket avec reconnexion ; ``on_alive`` à chaque message (battement)."""
    import websockets

    while not stop.is_set():
        try:
            async with websockets.connect(url or stream_url(symbols), ping_interval=15) as ws:
                async for raw in ws:
                    now = pd.Timestamp.now(tz="UTC")
                    on_alive(now)
                    msg = json.loads(raw)
                    if on_data is not None and is_kline(msg):
                        on_data(now)  # chaque mise à jour de prix, close ou non
                    bar = parse_kline(msg)
                    if bar is not None:
                        await on_bar(bar)
                    if stop.is_set():
                        return
        except (OSError, websockets.WebSocketException):
            # reconnexion après 2 s ; le coupe-circuit surveille l'absence de données
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=2)


def parse_ls(rows: list[dict[str, Any]]) -> pd.Series:
    """Réponse REST du ratio long/court des comptes -> série horodatée."""
    if not rows:
        return pd.Series(dtype="float64")
    ts = pd.to_datetime([int(r["timestamp"]) for r in rows], unit="ms", utc=True)
    return pd.Series([float(r["longShortRatio"]) for r in rows], index=ts).sort_index()


def fetch_ls(symbol: str, limit: int = 500) -> pd.Series:
    import requests

    r = requests.get(
        PUBLIC_REST + LS_PATH,
        params={"symbol": symbol, "period": "5m", "limit": str(limit)},
        timeout=10,
    )
    r.raise_for_status()
    return parse_ls(r.json())
