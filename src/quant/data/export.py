"""Export CSV lisible dans Excel, sans lecteur Parquet."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from quant.data import store

COLS = ["ts", "open", "high", "low", "close", "volume"]
FREQS = {"1min": None, "1h": "1h", "1d": "1D"}


def bars_between(
    symbol: str,
    start: str,
    end: str,
    venue: str = "binance_spot",
    freq: str = "1min",
    root: Path | None = None,
) -> pd.DataFrame:
    """Barres du jour ``start`` au jour ``end`` inclus (YYYY-MM-DD, UTC), rééchantillonnées."""
    if freq not in FREQS:
        raise ValueError(f"fréquence inconnue : {freq} (choix : {', '.join(FREQS)})")
    t0 = pd.Timestamp(start, tz="UTC")
    t1 = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
    if t1 <= t0:
        raise ValueError("la date de fin précède la date de début")
    df = store.read_bars(symbol, COLS, venue, t0.strftime("%Y-%m"), end[:7], root)
    df = df[(df["ts"] >= t0) & (df["ts"] < t1)]
    rule = FREQS[freq]
    if rule:
        df = (
            df.set_index("ts")
            .resample(rule, label="left", closed="left")
            .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
            .dropna(subset=["close"])
            .reset_index()
        )
    return df.reset_index(drop=True)


def to_csv(df: pd.DataFrame, path: Path, sep: str = ";", decimal: str = ",") -> Path:
    """Écrit le CSV ; par défaut séparateur « ; » et virgule décimale (Excel en français)."""
    out = df.copy()
    out["ts"] = out["ts"].dt.strftime("%Y-%m-%d %H:%M")
    out = out.rename(columns={"ts": "date_utc"})
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, sep=sep, decimal=decimal, index=False, encoding="utf-8-sig")
    return path
