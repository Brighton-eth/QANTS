from __future__ import annotations

import pandas as pd

from quant.quality import checks
from tests.conftest import make_bars


def test_clean_series_is_ok(bars: pd.DataFrame) -> None:
    r = checks.check_bars(bars, "X", forex=False)
    assert r["status"] == "ok"
    assert r["coverage"] == 1.0 and r["duplicates"] == 0 and r["ohlc_errors"] == 0


def test_injected_duplicate_is_blocking(bars: pd.DataFrame) -> None:
    """FR-QA-03."""
    dup = pd.concat([bars, bars.iloc[[100]]], ignore_index=True)
    r = checks.check_bars(dup, "X", forex=False)
    assert r["duplicates"] == 1 and r["status"] == "bloquant"


def test_ohlc_error_is_blocking(bars: pd.DataFrame) -> None:
    bad = bars.copy()
    bad.loc[10, "high"] = bad.loc[10, "low"] * 0.99
    assert checks.check_bars(bad, "X", forex=False)["status"] == "bloquant"


def test_gap_reduces_coverage(bars: pd.DataFrame) -> None:
    holed = bars.drop(index=range(1000, 1080)).reset_index(drop=True)
    r = checks.check_bars(holed, "X", forex=False)
    assert r["missing_minutes"] == 80 and r["gap_episodes"] == 1
    assert r["top_gaps"][0]["minutes"] == 80
    assert r["status"] == "attention"  # 80 / 4320 min : couverture < 99,9 %


def test_forex_weekends_not_counted_as_gaps() -> None:
    """FR-QA-02 : semaine forex 2024 (dimanche 22 h -> vendredi 21 h), sans trou réel."""
    frames = []
    for sunday in pd.date_range("2024-01-07 22:00", periods=8, freq="7D", tz="UTC"):
        n = int((sunday + pd.Timedelta(days=4, hours=23) - sunday) / pd.Timedelta(minutes=1))
        frames.append(make_bars(str(sunday), n))
    fx = pd.concat(frames, ignore_index=True)
    r = checks.check_bars(fx, "EURUSD", forex=True)
    assert r["gap_episodes"] == 0 and r["coverage"] == 1.0
    assert checks.check_bars(fx, "EURUSD", forex=False)["gap_episodes"] == 7


def test_funding_interval_check() -> None:
    ts = pd.date_range("2024-01-01", periods=5, freq="8h", tz="UTC").delete(3)
    f = pd.DataFrame({"ts": ts, "interval_h": 8, "funding_rate": 1e-4})
    assert checks.check_funding_df(f, "X")["abnormal_intervals"] == 1
