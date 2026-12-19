"""Futures trimestriels USDⓈ-M (BTCUSDT_250328, …) pour la base du carry (H-023).

Barres 1 h depuis data.binance.vision (futures/um/monthly/klines). Échéance : le jour codé
dans le nom, 08:00 UTC. Stockage : data/xs/quarterly_1h/instrument=<SYM>/data.parquet.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import requests

from quant.data import binance
from quant.data.xs import INTERVAL, KLINES_PREFIX, XS, _download, _list, _write

ROOT_ASSETS = ("BTCUSDT", "ETHUSDT")


def expiry(contract: str) -> pd.Timestamp:
    """BTCUSDT_250328 -> 2025-03-28 08:00 UTC."""
    code = contract.rsplit("_", 1)[1]
    return pd.Timestamp(f"20{code[:2]}-{code[2:4]}-{code[4:6]} 08:00", tz="UTC")


def contracts(root: str, session: requests.Session) -> list[str]:
    prefixes, _ = _list(f"{KLINES_PREFIX}{root}_", session)
    return sorted(p.rstrip("/").rsplit("/", 1)[-1] for p in prefixes if "_" in p.rsplit("/", 2)[-2])


def path(contract: str, root: Path | None = None) -> Path:
    return (root or XS) / f"quarterly_{INTERVAL}" / f"instrument={contract}" / "data.parquet"


def ingest(
    first: str = "220101",
    last: str = "260630",
    months: tuple[str, str] = ("2021-10", "2026-05"),
    progress: Callable[[str], None] = print,
) -> list[str]:
    s = requests.Session()
    done = []
    for root in ROOT_ASSETS:
        for c in contracts(root, s):
            code = c.rsplit("_", 1)[1]
            if not first <= code <= last:
                continue
            zips = _download(
                c, f"{KLINES_PREFIX}{c}/{INTERVAL}/", f"um_q_klines_{INTERVAL}", months, s
            )
            if not zips:
                continue
            frames = [
                binance.normalize_klines(
                    binance.read_zip_csv(z.read_bytes(), binance.KLINE_COLS), "binance_um"
                )
                for z in zips
            ]
            _write(path(c), binance.concat_bars(frames))
            done.append(c)
            progress(f"{c} : {len(zips)} mois")
    return done


def read(root: Path | None = None) -> dict[str, pd.DataFrame]:
    base = (root or XS) / f"quarterly_{INTERVAL}"
    return {
        p.parent.name.removeprefix("instrument="): pd.read_parquet(p)
        for p in sorted(base.glob("instrument=*/data.parquet"))
    }
