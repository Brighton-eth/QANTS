from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from quant.data import store
from tests.conftest import make_bars


@pytest.fixture
def two_months() -> pd.DataFrame:
    df = make_bars("2024-01-31 00:00", 2 * 1440)  # 31 janvier et 1er février
    df["venue"] = "binance_spot"
    return df


def test_partition_layout(tmp_path: Path, two_months: pd.DataFrame) -> None:
    written = store.write_bars("BTCUSDT", two_months, root=tmp_path)
    assert written == ["2024-01", "2024-02"]
    p = tmp_path / "bars/venue=binance_spot/instrument=BTCUSDT/month=2024-01/data.parquet"
    assert p.exists()
    assert store.months_present("BTCUSDT", root=tmp_path) == ["2024-01", "2024-02"]


def test_roundtrip_utc(tmp_path: Path, two_months: pd.DataFrame) -> None:
    store.write_bars("BTCUSDT", two_months, root=tmp_path)
    back = store.read_bars("BTCUSDT", root=tmp_path)
    assert str(back["ts"].dt.tz) == "UTC"
    pd.testing.assert_frame_equal(back[two_months.columns], two_months, check_dtype=False)
    feb = store.read_bars("BTCUSDT", ["ts", "close"], start="2024-02", root=tmp_path)
    assert list(feb.columns) == ["ts", "close"] and len(feb) == 1440


def test_rewrite_is_noop(tmp_path: Path, two_months: pd.DataFrame) -> None:
    """Relancer l'écriture ne modifie aucun fichier."""
    store.write_bars("BTCUSDT", two_months, root=tmp_path)
    files = sorted(tmp_path.rglob("*.parquet"))
    mtimes = [f.stat().st_mtime_ns for f in files]
    assert store.write_bars("BTCUSDT", two_months, root=tmp_path) == []
    assert [f.stat().st_mtime_ns for f in files] == mtimes


def test_append_rewrites_only_last_month(tmp_path: Path, two_months: pd.DataFrame) -> None:
    store.write_bars("BTCUSDT", two_months, root=tmp_path)
    more = make_bars("2024-02-02", 60, seed=3)
    more["venue"] = "binance_spot"
    both = pd.concat([two_months, more], ignore_index=True)
    assert store.write_bars("BTCUSDT", both, root=tmp_path) == ["2024-02"]


def test_duckdb_views(tmp_path: Path, two_months: pd.DataFrame) -> None:
    store.write_bars("BTCUSDT", two_months, root=tmp_path)
    um = two_months.assign(venue="binance_um")
    store.write_bars("BTCUSDT", um, venue="binance_um", root=tmp_path)
    f = pd.DataFrame(
        {
            "ts": pd.date_range("2024-01-31", periods=3, freq="8h", tz="UTC"),
            "interval_h": 8,
            "funding_rate": 1e-4,
        }
    )
    store.write_funding("BTCUSDT", f, root=tmp_path)
    out = store.query(
        "SELECT venue, month, count(*) AS n FROM bars GROUP BY ALL ORDER BY ALL", root=tmp_path
    )
    assert out["n"].tolist() == [1440] * 4
    assert set(out["venue"]) == {"binance_spot", "binance_um"}
    fund = store.query("SELECT instrument, count(*) AS n FROM funding GROUP BY 1", root=tmp_path)
    assert fund.iloc[0].tolist() == ["BTCUSDT", 3]


def test_unknown_venue(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        store.instrument_dir("X", "bybit", tmp_path)
    assert not store.has_bars("X", root=tmp_path)
    with pytest.raises(FileNotFoundError):
        store.read_bars("X", root=tmp_path)


def test_every_configured_venue_is_storable(tmp_path: Path) -> None:
    """Toute venue de settings.Venue doit pouvoir être écrite (oanda, histdata…)."""
    for v in ("oanda", "histdata", "dukascopy"):
        assert store.instrument_dir("EURUSD", v, tmp_path).name == "instrument=EURUSD"
