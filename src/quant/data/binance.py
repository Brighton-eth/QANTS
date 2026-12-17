"""Ingestion Binance (FR-ING-01, FR-ING-04).

Deux sources pour les barres spot 1 min, au même schéma :
- ``archive`` : archives mensuelles data.binance.vision (zip CSV), source de référence ;
- ``api`` : API publique data-api.binance.vision (/klines), utile quand les archives
  sont inaccessibles. Le funding des perpétuels n'est disponible que par les archives.

Horodatages en UTC, début de barre. Binance publie en microsecondes pour le spot
depuis janvier 2025 : ``to_utc`` détecte l'unité valeur par valeur.
"""

from __future__ import annotations

import io
import time
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from quant import settings

KLINE_COLS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trades",
    "taker_buy_base",
    "taker_buy_quote",
    "ignore",
]
VENUES: dict[str, str] = {"binance_spot": "spot", "binance_um": "futures/um"}
BAR_COLS = [
    "ts",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "trades",
    "taker_buy_base",
    "venue",
]
FLOAT_COLS = ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base"]
US_THRESHOLD = 10**14  # au-delà : microsecondes (10**14 ms = an 5138)
MINUTE_MS = 60_000


# ---------------------------------------------------------------- fonctions pures


def to_utc(ts: pd.Series) -> pd.Series:
    """Entiers Binance (ms ou µs) vers horodatages UTC."""
    ts = ts.astype("int64")
    ms = ts.where(ts <= US_THRESHOLD, ts // 1000)
    return pd.to_datetime(ms, unit="ms", utc=True)


def read_zip_csv(raw_zip: bytes, names: list[str] | None = None) -> pd.DataFrame:
    """Lit le CSV d'une archive Binance, avec ou sans ligne d'en-tête."""
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as z:
        raw = z.read(z.namelist()[0])
    first = raw.split(b"\n", 1)[0].decode(errors="ignore")
    has_header = any(c.isalpha() for c in first)
    return pd.read_csv(
        io.BytesIO(raw), header=0 if has_header else None, names=None if has_header else names
    )


def normalize_klines(df: pd.DataFrame, venue: str = "binance_spot") -> pd.DataFrame:
    """Colonnes Binance brutes vers le schéma des barres (spot et USDⓈ-M identiques)."""
    if venue not in VENUES:
        raise ValueError(f"venue inconnue : {venue}")
    df = df.copy()
    df.columns = KLINE_COLS[: len(df.columns)]
    df["ts"] = to_utc(df["open_time"])
    df["venue"] = venue
    out = df[BAR_COLS].astype({c: "float64" for c in FLOAT_COLS})
    out["trades"] = out["trades"].astype("int64")
    return out.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)


def normalize_funding(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(
        columns={
            "calc_time": "ts",
            "last_funding_rate": "funding_rate",
            "funding_interval_hours": "interval_h",
        }
    )
    df["ts"] = to_utc(df["ts"])
    return df[["ts", "interval_h", "funding_rate"]].sort_values("ts").reset_index(drop=True)


def concat_bars(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Assemble des barres déjà normalisées : tri, dédoublonnage par ts."""
    df = pd.concat(frames, ignore_index=True)
    return df.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)


def month_bounds_ms(month: str) -> tuple[int, int]:
    """Premier et dernier open_time (ms) des barres 1 min d'un mois 'YYYY-MM'."""
    start = pd.Timestamp(f"{month}-01", tz="UTC")
    end = start + pd.offsets.MonthBegin(1)
    return int(start.value // 1_000_000), int(end.value // 1_000_000) - MINUTE_MS


# ---------------------------------------------------------------- entrées-sorties


def _fetch(url: str, dest: Path, session: requests.Session) -> bool:
    """Télécharge url vers dest si absent ; vrai si le fichier existe ensuite."""
    if dest.exists() and dest.stat().st_size > 0:
        return True
    r = session.get(url, timeout=60)
    if r.status_code != 200:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(r.content)
    return True


def _archive_months(urls: list[str], dests: list[Path]) -> list[bool]:
    s = requests.Session()
    with ThreadPoolExecutor(8) as ex:
        return list(ex.map(lambda a: _fetch(a[0], a[1], s), zip(urls, dests, strict=True)))


def klines_archive(
    symbol: str, months: list[str], venue: str = "binance_spot"
) -> tuple[pd.DataFrame, list[str]]:
    """Barres 1 min depuis les archives mensuelles (spot ou perpétuels USDⓈ-M)."""
    base = settings.instruments().sources.binance_archive
    market = VENUES[venue]
    urls = [f"{base}/{market}/monthly/klines/{symbol}/1m/{symbol}-1m-{m}.zip" for m in months]
    folder = "klines" if venue == "binance_spot" else "um_klines"
    dests = [settings.RAW / "binance" / folder / symbol / f"{symbol}-1m-{m}.zip" for m in months]
    ok = _archive_months(urls, dests)
    frames = [
        normalize_klines(read_zip_csv(d.read_bytes(), KLINE_COLS), venue)
        for d, g in zip(dests, ok, strict=True)
        if g
    ]
    missing = [m for m, g in zip(months, ok, strict=True) if not g]
    if not frames:
        raise RuntimeError(f"{symbol} ({venue}) : aucune archive téléchargée")
    return concat_bars(frames), missing


def _get_json(session: requests.Session, url: str, params: dict[str, str | int]) -> list[list[Any]]:
    """GET avec relances : erreurs réseau, 429 et 418 traités par attente exponentielle."""
    for attempt in range(8):
        try:
            r = session.get(url, params=params, timeout=30)
        except requests.RequestException:
            r = None
        if r is not None and r.status_code == 200:
            data: list[list[Any]] = r.json()
            return data
        time.sleep(min(60, 2**attempt))
    raise RuntimeError(f"échec après 8 tentatives : {url} {params}")


def _api_range(
    symbol: str, start: int, last: int, session: requests.Session, venue: str = "binance_spot"
) -> pd.DataFrame:
    """Barres 1 min d'open_time start à last (ms inclus) via /klines."""
    src = settings.instruments().sources
    base = src.binance_api if venue == "binance_spot" else src.binance_um_api
    rows: list[list[object]] = []
    while start <= last:
        params: dict[str, str | int] = {
            "symbol": symbol,
            "interval": "1m",
            "startTime": start,
            "endTime": last,
            "limit": 1000,
        }
        batch = _get_json(session, f"{base}/klines", params)
        if not batch:
            break
        rows.extend(batch)
        start = int(batch[-1][0]) + MINUTE_MS
    if not rows:
        return pd.DataFrame(columns=BAR_COLS)
    df = pd.DataFrame(rows, columns=KLINE_COLS[: len(rows[0])])
    for c in ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base"]:
        df[c] = pd.to_numeric(df[c])
    df["trades"] = df["trades"].astype("int64")
    return normalize_klines(df, venue)


def _api_month(
    symbol: str, month: str, session: requests.Session, venue: str = "binance_spot"
) -> pd.DataFrame:
    """Un mois de barres via /klines, mis en cache en Parquet dans data/raw."""
    folder = "api_klines" if venue == "binance_spot" else "api_um_klines"
    dest = settings.RAW / "binance" / folder / symbol / f"{symbol}-1m-{month}.parquet"
    if dest.exists():
        cached = pd.read_parquet(dest)
        if "venue" not in cached.columns:  # caches antérieurs à T-1.1
            cached["venue"] = venue
        return cached
    start, last = month_bounds_ms(month)
    out = _api_range(symbol, start, last, session, venue)
    current = pd.Timestamp.now(tz="UTC").strftime("%Y-%m")
    if month < current:  # ne pas figer un mois incomplet
        dest.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(dest, index=False)
    return out


def klines_day_api(symbol: str, day: date, venue: str = "binance_spot") -> pd.DataFrame:
    """Une journée UTC complète via l'API (mise à jour quotidienne, FR-ING-05)."""
    start = int(pd.Timestamp(day, tz="UTC").value // 1_000_000)
    return _api_range(
        symbol, start, start + 1440 * MINUTE_MS - MINUTE_MS, requests.Session(), venue
    )


def klines_day_archive(symbol: str, day: date, venue: str = "binance_spot") -> pd.DataFrame | None:
    """Une journée via les archives journalières ; None si pas encore publiée."""
    base = settings.instruments().sources.binance_archive
    d = day.isoformat()
    url = f"{base}/{VENUES[venue]}/daily/klines/{symbol}/1m/{symbol}-1m-{d}.zip"
    folder = "daily_klines" if venue == "binance_spot" else "daily_um_klines"
    dest = settings.RAW / "binance" / folder / symbol / f"{symbol}-1m-{d}.zip"
    if not _fetch(url, dest, requests.Session()):
        return None
    return normalize_klines(read_zip_csv(dest.read_bytes(), KLINE_COLS), venue)


def klines_api(
    symbol: str,
    months: list[str],
    progress: Callable[[str], None] | None = None,
    venue: str = "binance_spot",
) -> tuple[pd.DataFrame, list[str]]:
    s = requests.Session()
    frames: list[pd.DataFrame] = []
    missing: list[str] = []
    for m in months:
        df = _api_month(symbol, m, s, venue)
        if len(df):
            frames.append(df)
        else:
            missing.append(m)
        if progress:
            progress(f"{symbol} {m} : {len(df):,} barres")
    return concat_bars(frames), missing


def funding_archive(symbol: str, months: list[str]) -> pd.DataFrame:
    base = settings.instruments().sources.binance_archive
    urls = [
        f"{base}/futures/um/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{m}.zip"
        for m in months
    ]
    dests = [
        settings.RAW / "binance" / "funding" / symbol / f"{symbol}-fundingRate-{m}.zip"
        for m in months
    ]
    ok = _archive_months(urls, dests)
    frames = [read_zip_csv(d.read_bytes()) for d, g in zip(dests, ok, strict=True) if g]
    if not frames:
        raise RuntimeError(f"{symbol} : aucune archive de funding téléchargée")
    return normalize_funding(pd.concat(frames, ignore_index=True))


# ------------------------------------------------- positionnement (metrics, 5 min)

METRICS_COLS = {
    "create_time": "ts",
    "sum_open_interest": "oi",
    "sum_open_interest_value": "oi_usd",
    "count_toptrader_long_short_ratio": "ls_top_accounts",
    "sum_toptrader_long_short_ratio": "ls_top_positions",
    "count_long_short_ratio": "ls_accounts",
    "sum_taker_long_short_vol_ratio": "taker_ratio",
}


def normalize_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Instantanés 5 min des perpétuels : intérêt ouvert, ratios long/court, flux preneurs."""
    df = df.rename(columns=METRICS_COLS)[list(METRICS_COLS.values())]
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    for c in df.columns[1:]:
        v = pd.to_numeric(df[c], errors="coerce")
        df[c] = v.where(v > 0)  # zéros publiés = valeur manquante (jamais un ratio nul)
    return df.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)


def metrics_archive(symbol: str, days: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Archives journalières data.binance.vision (futures/um/daily/metrics)."""
    base = settings.instruments().sources.binance_archive
    urls = [f"{base}/futures/um/daily/metrics/{symbol}/{symbol}-metrics-{d}.zip" for d in days]
    dests = [
        settings.RAW / "binance" / "metrics" / symbol / f"{symbol}-metrics-{d}.zip" for d in days
    ]
    ok = _archive_months(urls, dests)
    frames = [read_zip_csv(d.read_bytes()) for d, g in zip(dests, ok, strict=True) if g]
    missing = [d for d, g in zip(days, ok, strict=True) if not g]
    if not frames:
        raise RuntimeError(f"{symbol} : aucune archive de metrics téléchargée")
    return normalize_metrics(pd.concat(frames, ignore_index=True)), missing
