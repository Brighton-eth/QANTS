"""Ingestion forex 1 min Dukascopy, prix BID (FR-ING-03).

Fichier jour : LZMA, enregistrements de 24 octets big-endian (secondes depuis minuit UTC,
open, close, low, high en entiers, volume en float). Dans l'URL, les mois vont de 00 à 11.
Débit limité : un fil, pause de 0,5 s, attente exponentielle sur 429, reprise depuis le cache.
"""

from __future__ import annotations

import lzma
import random
import struct
import time
from collections.abc import Iterator
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

from quant import settings

REC = struct.Struct(">5if")
PAUSE_S = 0.5


def trading_days(start: str, end: str) -> Iterator[date]:
    """Jours du mois start au mois end inclus, samedis exclus."""
    y, m = map(int, start.split("-"))
    ye, me = map(int, end.split("-"))
    d = date(y, m, 1)
    last = date(ye + (me == 12), me % 12 + 1, 1) - timedelta(days=1)
    while d <= last:
        if d.weekday() != 5:
            yield d
        d += timedelta(days=1)


def day_url(base: str, pair: str, d: date) -> str:
    return f"{base}/{pair}/{d.year}/{d.month - 1:02d}/{d.day:02d}/BID_candles_min_1.bi5"


def parse_day(d: date, blob: bytes, price_factor: float) -> pd.DataFrame | None:
    """Décode un fichier .bi5 jour en barres 1 min."""
    if not blob:
        return None
    raw = lzma.decompress(blob)
    arr = np.array(list(REC.iter_unpack(raw)), dtype="float64")
    if arr.size == 0:
        return None
    base = pd.Timestamp(d, tz="UTC")
    return pd.DataFrame(
        {
            "ts": base + pd.to_timedelta(arr[:, 0], unit="s"),
            "open": arr[:, 1] / price_factor,
            "high": arr[:, 4] / price_factor,
            "low": arr[:, 3] / price_factor,
            "close": arr[:, 2] / price_factor,
            "volume": arr[:, 5],
        }
    )


def drop_closed(df: pd.DataFrame) -> pd.DataFrame:
    """Dukascopy remplit les heures fermées de barres plates à volume nul : on les retire."""
    closed = (df["volume"] == 0) & (df["high"] == df["low"])
    return df[~closed].reset_index(drop=True)


def _fetch_day(pair: str, d: date, session: requests.Session) -> bytes:
    dest = settings.RAW / "dukascopy" / pair / f"{d.isoformat()}.bi5"
    if dest.exists():
        return dest.read_bytes()
    url = day_url(settings.instruments().sources.dukascopy, pair, d)
    for attempt in range(8):
        time.sleep(PAUSE_S)
        try:
            r = session.get(url, timeout=60)
        except requests.RequestException:
            time.sleep(min(60, 2 * 2**attempt))
            continue
        if r.status_code in (200, 404):
            content = r.content if r.status_code == 200 else b""
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
            return content
        time.sleep(min(30, 1.5 * 2**attempt) + random.random())
    raise RuntimeError(f"échec {url}")


def bars(pair: str, price_factor: float, start: str, end: str) -> pd.DataFrame:
    s = requests.Session()
    frames = []
    for d in trading_days(start, end):
        f = parse_day(d, _fetch_day(pair, d, s), price_factor)
        if f is not None:
            frames.append(f)
    df = pd.concat(frames, ignore_index=True).sort_values("ts").reset_index(drop=True)
    return drop_closed(df)
