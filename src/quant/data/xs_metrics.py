"""Positionnement du panel (FR-ING-07) : intérêt ouvert et ratios long/court par contrat.

Source gratuite : archives journalières data.binance.vision (futures/um/daily/metrics,
instantanés 5 min). Binance ne publie pas l'historique des liquidations : il faudrait une
source payante (Coinglass, Kaiko). Stockage : une valeur par heure (dernier instantané
de l'heure), data/xs/metrics_1h/instrument=<SYM>/data.parquet.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from quant import settings
from quant.data import binance
from quant.data.xs import XS, _retry, _write


def hourly(m: pd.DataFrame) -> pd.DataFrame:
    """Dernier instantané de chaque heure, horodaté à la FIN de l'heure (publié <= t)."""
    if m.empty:
        return m
    out = m.set_index("ts").resample("1h", label="right", closed="left").last()
    return out.dropna(how="all").reset_index()


def metrics_path(symbol: str, root: Path | None = None) -> Path:
    return (root or XS) / "metrics_1h" / f"instrument={symbol}" / "data.parquet"


def ingest_symbol(symbol: str, days: list[str], s: requests.Session) -> int:
    base = settings.instruments().sources.binance_archive
    frames = []
    for d in days:
        url = f"{base}/futures/um/daily/metrics/{symbol}/{symbol}-metrics-{d}.zip"
        dest = settings.RAW / "binance" / "metrics" / symbol / f"{symbol}-metrics-{d}.zip"

        def fetch(url: str = url, dest: Path = dest) -> bool:
            return binance._fetch(url, dest, s)

        if _retry(fetch):
            frames.append(binance.read_zip_csv(dest.read_bytes()))
    if not frames:
        return 0
    h = hourly(binance.normalize_metrics(pd.concat(frames, ignore_index=True)))
    _write(metrics_path(symbol), h)
    return len(h)


def ingest(
    days_by_symbol: dict[str, list[str]],
    workers: int = 24,
    progress: Callable[[str], None] = print,
) -> list[str]:
    done: list[str] = []
    s = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_maxsize=workers * 2)
    s.mount("https://", adapter)

    def one(item: tuple[str, list[str]]) -> int:
        sym, days = item
        try:
            return ingest_symbol(sym, days, s)
        except requests.RequestException as e:
            progress(f"{sym} : échec réseau ({type(e).__name__})")
            return 0

    items = list(days_by_symbol.items())
    with ThreadPoolExecutor(workers) as ex:
        for (sym, _), n in zip(items, ex.map(one, items), strict=True):
            if n:
                done.append(sym)
            progress(f"{sym} : {n:,} heures de positionnement")
    return done


def read(symbols: list[str] | None = None, root: Path | None = None) -> dict[str, pd.DataFrame]:
    base = (root or XS) / "metrics_1h"
    out = {}
    for path in sorted(base.glob("instrument=*/data.parquet")):
        sym = path.parent.name.removeprefix("instrument=")
        if symbols is None or sym in symbols:
            out[sym] = pd.read_parquet(path)
    return out
