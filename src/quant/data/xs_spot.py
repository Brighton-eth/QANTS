"""Barres 1 h du comptant pour la jambe longue du carry (H-019).

Seuls les contrats perpétuels qui ont une paire comptant de même nom (BTCUSDT ↔ BTCUSDT)
sont couverts : les contrats à multiplicateur (1000PEPEUSDT) n'ont pas de paire au même
prix et restent hors du carry. Stockage : data/xs/spot_1h/instrument=<SYM>/data.parquet.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from quant import settings
from quant.data import binance
from quant.data.xs import INTERVAL, XS, _download, _write

SPOT_PREFIX = "data/spot/monthly/klines/"


def spot_symbol(perp: str) -> str | None:
    """Paire comptant au même prix que le perpétuel, ou None (multiplicateur)."""
    if perp[:1].isdigit() and perp.startswith(("1000", "1M")):
        return None
    return perp


def spot_path(symbol: str, root: Path | None = None) -> Path:
    return (root or XS) / f"spot_{INTERVAL}" / f"instrument={symbol}" / "data.parquet"


def ingest_symbol(symbol: str, months: tuple[str, str]) -> int:
    s = requests.Session()
    zips = _download(
        symbol, f"{SPOT_PREFIX}{symbol}/{INTERVAL}/", f"spot_klines_{INTERVAL}", months, s
    )
    if not zips:
        return 0
    frames = [
        binance.normalize_klines(
            binance.read_zip_csv(z.read_bytes(), binance.KLINE_COLS), "binance_spot"
        )
        for z in zips
    ]
    bars = binance.concat_bars(frames)
    _write(spot_path(symbol), bars)
    return len(bars)


def ingest(
    perps: list[str],
    months: tuple[str, str] | None = None,
    workers: int = 8,
    progress: Callable[[str], None] = print,
) -> list[str]:
    p = settings.instruments().period
    months = months or (p.start, p.end)
    syms = [s for s in (spot_symbol(x) for x in perps) if s]
    done: list[str] = []

    def one(sym: str) -> int:
        try:
            return ingest_symbol(sym, months)
        except requests.RequestException as e:
            progress(f"{sym} : échec réseau ({type(e).__name__})")
            return 0

    with ThreadPoolExecutor(workers) as ex:
        for sym, n in zip(syms, ex.map(one, syms), strict=True):
            if n:
                done.append(sym)
                progress(f"{sym} : {n:,} barres comptant")
            else:
                progress(f"{sym} : pas de paire comptant")
    return done


def read(symbols: list[str] | None = None, root: Path | None = None) -> dict[str, pd.DataFrame]:
    base = (root or XS) / f"spot_{INTERVAL}"
    out = {}
    for path in sorted(base.glob("instrument=*/data.parquet")):
        sym = path.parent.name.removeprefix("instrument=")
        if symbols is None or sym in symbols:
            out[sym] = pd.read_parquet(path)
    return out
