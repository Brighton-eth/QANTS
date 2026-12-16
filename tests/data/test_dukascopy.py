from __future__ import annotations

import lzma
from datetime import date

import pandas as pd

from quant.data import dukascopy


def test_trading_days_skip_saturday() -> None:
    days = list(dukascopy.trading_days("2024-01", "2024-01"))
    assert len(days) == 31 - 4  # quatre samedis en janvier 2024
    assert all(d.weekday() != 5 for d in days)


def test_day_url_months_are_zero_based() -> None:
    assert dukascopy.day_url("B", "EURUSD", date(2024, 1, 2)).startswith("B/EURUSD/2024/00/02/")


def test_parse_day_roundtrip() -> None:
    recs = [(0, 110000, 110010, 109990, 110020, 1.5), (60, 110010, 110000, 109995, 110015, 2.0)]
    blob = lzma.compress(b"".join(dukascopy.REC.pack(*r) for r in recs), format=lzma.FORMAT_ALONE)
    df = dukascopy.parse_day(date(2024, 1, 2), blob, 1e5)
    assert df is not None
    assert list(df["ts"]) == [
        pd.Timestamp("2024-01-02 00:00", tz="UTC"),
        pd.Timestamp("2024-01-02 00:01", tz="UTC"),
    ]
    assert df.loc[0, "open"] == 1.1 and df.loc[0, "high"] == 1.1002 and df.loc[0, "low"] == 1.0999
    assert df.loc[0, "close"] == 1.1001
    assert dukascopy.parse_day(date(2024, 1, 2), b"", 1e5) is None


def test_drop_closed() -> None:
    df = pd.DataFrame(
        {
            "ts": [1, 2],
            "open": [1.0, 1.0],
            "high": [1.0, 1.1],
            "low": [1.0, 0.9],
            "close": [1.0, 1.0],
            "volume": [0.0, 0.0],
        }
    )
    assert len(dukascopy.drop_closed(df)) == 1
