from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from quant.data import export, store
from tests.conftest import make_bars


@pytest.fixture
def root(tmp_path: Path) -> Path:
    df = make_bars("2024-01-30 00:00", 3 * 1440)  # 30 janv. au 1er févr.
    df["venue"] = "binance_spot"
    store.write_bars("BTCUSDT", df, root=tmp_path)
    return tmp_path


def test_one_day_minutes(root: Path) -> None:
    df = export.bars_between("BTCUSDT", "2024-01-31", "2024-01-31", root=root)
    assert len(df) == 1440
    assert df["ts"].iloc[0] == pd.Timestamp("2024-01-31", tz="UTC")
    assert df["ts"].iloc[-1] == pd.Timestamp("2024-01-31 23:59", tz="UTC")


def test_span_across_months_hourly(root: Path) -> None:
    df = export.bars_between("BTCUSDT", "2024-01-31", "2024-02-01", freq="1h", root=root)
    assert len(df) == 48
    raw = export.bars_between("BTCUSDT", "2024-01-31", "2024-01-31", root=root).iloc[:60]
    first = df.iloc[0]
    assert first["open"] == raw["open"].iloc[0] and first["close"] == raw["close"].iloc[-1]
    assert first["high"] == raw["high"].max() and first["volume"] == pytest.approx(
        raw["volume"].sum()
    )


def test_bad_inputs(root: Path) -> None:
    with pytest.raises(ValueError):
        export.bars_between("BTCUSDT", "2024-01-31", "2024-01-31", freq="5s", root=root)
    with pytest.raises(ValueError):
        export.bars_between("BTCUSDT", "2024-02-01", "2024-01-31", root=root)


def test_csv_is_excel_friendly(root: Path, tmp_path: Path) -> None:
    df = export.bars_between("BTCUSDT", "2024-01-31", "2024-01-31", freq="1d", root=root)
    path = export.to_csv(df, tmp_path / "x" / "out.csv")
    raw = path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")  # BOM : Excel reconnaît l'UTF-8
    lines = raw.decode("utf-8-sig").splitlines()
    assert lines[0] == "date_utc;open;high;low;close;volume"
    assert lines[1].startswith("2024-01-31 00:00;") and "," in lines[1]
