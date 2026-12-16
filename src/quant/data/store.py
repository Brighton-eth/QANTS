"""Stockage Parquet. Format de la phase 1 : un fichier par instrument.

Le partitionnement par mois et DuckDB arrivent en T-1.4 ; le reste du code ne lit
et n'écrit que par ces fonctions, pour que ce changement reste local.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from quant import settings

SUFFIX = {"binance_spot": "", "dukascopy": "", "binance_um": "_um"}


def bars_path(symbol: str, store: Path | None = None, venue: str = "binance_spot") -> Path:
    """Spot et forex : <SYMBOL>_1m.parquet ; perpétuels : <SYMBOL>_um_1m.parquet."""
    return (store or settings.STORE) / f"{symbol}{SUFFIX[venue]}_1m.parquet"


def funding_path(symbol: str, store: Path | None = None) -> Path:
    return (store or settings.STORE) / f"{symbol}_funding.parquet"


def read_bars(
    symbol: str, columns: list[str] | None = None, venue: str = "binance_spot"
) -> pd.DataFrame:
    return pd.read_parquet(bars_path(symbol, venue=venue), columns=columns)


def read_funding(symbol: str) -> pd.DataFrame:
    return pd.read_parquet(funding_path(symbol))


def write_bars(symbol: str, df: pd.DataFrame, venue: str = "binance_spot") -> Path:
    p = bars_path(symbol, venue=venue)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p, index=False)
    return p


def write_funding(symbol: str, df: pd.DataFrame) -> Path:
    p = funding_path(symbol)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p, index=False)
    return p


def has_bars(symbol: str, venue: str = "binance_spot") -> bool:
    return bars_path(symbol, venue=venue).exists()
