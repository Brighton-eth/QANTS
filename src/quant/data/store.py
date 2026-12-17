"""Stockage Parquet partitionné et requêtes DuckDB (T-1.4).

Barres 1 min : data/bars/venue=<venue>/instrument=<SYMBOL>/month=YYYY-MM/data.parquet
Funding     : data/funding/instrument=<SYMBOL>/data.parquet
Metrics     : data/metrics/instrument=<SYMBOL>/data.parquet (positionnement 5 min)
Horodatages UTC, début de barre. Tout accès aux données passe par ce module.

Écriture idempotente : un mois n'est réécrit que si son contenu change, donc relancer
une commande ne modifie aucun fichier (FR-ING-01).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import get_args

import duckdb
import pandas as pd

from quant import settings

VENUES: tuple[str, ...] = get_args(settings.Venue)


def _root(kind: str, root: Path | None) -> Path:
    return (root or settings.DATA) / kind


def instrument_dir(symbol: str, venue: str = "binance_spot", root: Path | None = None) -> Path:
    if venue not in VENUES:
        raise ValueError(f"venue inconnue : {venue}")
    return _root("bars", root) / f"venue={venue}" / f"instrument={symbol}"


def month_path(symbol: str, venue: str, month: str, root: Path | None = None) -> Path:
    return instrument_dir(symbol, venue, root) / f"month={month}" / "data.parquet"


def funding_path(symbol: str, root: Path | None = None) -> Path:
    return _root("funding", root) / f"instrument={symbol}" / "data.parquet"


def metrics_path(symbol: str, root: Path | None = None) -> Path:
    return _root("metrics", root) / f"instrument={symbol}" / "data.parquet"


def months_present(symbol: str, venue: str = "binance_spot", root: Path | None = None) -> list[str]:
    d = instrument_dir(symbol, venue, root)
    if not d.exists():
        return []
    return sorted(p.parent.name.removeprefix("month=") for p in d.glob("month=*/data.parquet"))


def has_bars(symbol: str, venue: str = "binance_spot", root: Path | None = None) -> bool:
    return bool(months_present(symbol, venue, root))


def has_funding(symbol: str, root: Path | None = None) -> bool:
    return funding_path(symbol, root).exists()


def has_metrics(symbol: str, root: Path | None = None) -> bool:
    return metrics_path(symbol, root).exists()


def _same(path: Path, df: pd.DataFrame) -> bool:
    if not path.exists():
        return False
    old = pd.read_parquet(path)
    return list(old.columns) == list(df.columns) and old.reset_index(drop=True).equals(df)


def _write(path: Path, df: pd.DataFrame) -> bool:
    if _same(path, df):
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
    return True


def write_bars(
    symbol: str, df: pd.DataFrame, venue: str = "binance_spot", root: Path | None = None
) -> list[str]:
    """Écrit les barres par mois ; retourne les mois effectivement (ré)écrits."""
    df = df.sort_values("ts").reset_index(drop=True)
    month = df["ts"].dt.strftime("%Y-%m")
    written = []
    for m, part in df.groupby(month, sort=True):
        if _write(month_path(symbol, venue, str(m), root), part.reset_index(drop=True)):
            written.append(str(m))
    return written


def write_funding(symbol: str, df: pd.DataFrame, root: Path | None = None) -> bool:
    return _write(funding_path(symbol, root), df.sort_values("ts").reset_index(drop=True))


@contextmanager
def connect(root: Path | None = None) -> Iterator[duckdb.DuckDBPyConnection]:
    """Connexion DuckDB en mémoire avec les vues ``bars`` et ``funding`` (fuseau UTC).

    ``bars`` porte les colonnes de partition venue, instrument et month.
    """
    con = duckdb.connect()
    try:
        con.execute("SET TimeZone = 'UTC'")
        bars = _root("bars", root)
        if any(bars.glob("venue=*/instrument=*/month=*/data.parquet")):
            glob = (bars / "venue=*/instrument=*/month=*/data.parquet").as_posix()
            con.execute(
                f"CREATE VIEW bars AS SELECT * FROM read_parquet({_lit(glob)}, "
                "hive_partitioning = true, union_by_name = true)"
            )
        fund = _root("funding", root)
        if any(fund.glob("instrument=*/data.parquet")):
            glob = (fund / "instrument=*/data.parquet").as_posix()
            con.execute(
                f"CREATE VIEW funding AS SELECT * FROM read_parquet({_lit(glob)}, "
                "hive_partitioning = true)"
            )
        yield con
    finally:
        con.close()


def _utc(df: pd.DataFrame) -> pd.DataFrame:
    if "ts" in df.columns:
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df


def _lit(s: str) -> str:
    """Littéral SQL : DuckDB ne prépare pas les paramètres dans CREATE VIEW."""
    return "'" + s.replace("'", "''") + "'"


def _files(paths: list[Path]) -> str:
    return "[" + ", ".join(_lit(p.as_posix()) for p in paths) + "]"


def read_bars(
    symbol: str,
    columns: list[str] | None = None,
    venue: str = "binance_spot",
    start: str | None = None,
    end: str | None = None,
    root: Path | None = None,
) -> pd.DataFrame:
    """Barres d'un instrument, triées par ts ; start/end (inclus) au format YYYY-MM."""
    months = [
        m
        for m in months_present(symbol, venue, root)
        if (start is None or m >= start) and (end is None or m <= end)
    ]
    if not months:
        raise FileNotFoundError(f"aucune barre pour {symbol} [{venue}]")
    paths = [month_path(symbol, venue, m, root) for m in months]
    cols = ", ".join(f'"{c}"' for c in columns) if columns else "*"
    con = duckdb.connect()
    try:
        con.execute("SET TimeZone = 'UTC'")
        df = con.execute(
            f"SELECT {cols} FROM read_parquet({_files(paths)}, union_by_name = true) ORDER BY ts"
        ).df()
    finally:
        con.close()
    return _utc(df)


def write_metrics(symbol: str, df: pd.DataFrame, root: Path | None = None) -> bool:
    return _write(metrics_path(symbol, root), df.sort_values("ts").reset_index(drop=True))


def read_metrics(symbol: str, root: Path | None = None) -> pd.DataFrame:
    return _utc(pd.read_parquet(metrics_path(symbol, root)))


def read_funding(symbol: str, root: Path | None = None) -> pd.DataFrame:
    return _utc(pd.read_parquet(funding_path(symbol, root)))


def query(sql: str, root: Path | None = None) -> pd.DataFrame:
    """Requête SQL DuckDB sur les vues ``bars`` et ``funding``."""
    with connect(root) as con:
        return _utc(con.execute(sql).df())


def migrate_flat(flat_dir: Path, root: Path | None = None) -> list[str]:
    """Convertit les fichiers à plat de la phase 1 (<SYM>_1m, <SYM>_um_1m, <SYM>_funding)."""
    done = []
    kinds = {i.symbol: i for i in settings.instruments().instruments}
    for sym, inst in kinds.items():
        spot_venue = "dukascopy" if inst.kind == "forex" else "binance_spot"
        for venue, name in ((spot_venue, f"{sym}_1m"), ("binance_um", f"{sym}_um_1m")):
            p = flat_dir / f"{name}.parquet"
            if p.exists():
                df = pd.read_parquet(p)
                if "venue" not in df.columns and venue != "dukascopy":
                    df["venue"] = venue
                write_bars(sym, df, venue, root)
                done.append(f"{name} -> {venue}")
        f = flat_dir / f"{sym}_funding.parquet"
        if f.exists():
            write_funding(sym, pd.read_parquet(f), root)
            done.append(f"{sym}_funding")
    return done
