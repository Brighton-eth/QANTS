from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd

from quant.data import binance

ROW_2024 = [
    1704067200000,
    42283.58,
    42298.62,
    42283.57,
    42298.61,
    35.9,
    1704067259999,
    1518471.6,
    1327,
    17.6,
    744684.9,
    0,
]
ROW_2025 = [
    1735689600000000,
    93576.0,
    93610.93,
    93537.5,
    93610.93,
    8.2,
    1735689659999999,
    767584.3,
    1101,
    4.9,
    459713.7,
    0,
]


def _zip(text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("x.csv", text)
    return buf.getvalue()


def test_to_utc_ms_and_us() -> None:
    """FR-ING-04 : fichier 2024 en ms et fichier 2025 en µs donnent des débuts de barre UTC."""
    out = binance.to_utc(pd.Series([ROW_2024[0], ROW_2025[0]]))
    assert list(out) == [pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2025-01-01", tz="UTC")]


def test_normalize_klines_schema_and_order() -> None:
    raw = pd.DataFrame([ROW_2025, ROW_2024, ROW_2024])
    df = binance.normalize_klines(raw)
    assert list(df.columns) == binance.BAR_COLS
    assert df["ts"].is_monotonic_increasing and df["ts"].is_unique
    assert df["trades"].dtype == "int64"


def test_read_zip_csv_with_and_without_header() -> None:
    line = ",".join(map(str, ROW_2024))
    plain = binance.read_zip_csv(_zip(line + "\n"), binance.KLINE_COLS)
    header = binance.read_zip_csv(_zip(",".join(binance.KLINE_COLS) + "\n" + line + "\n"))
    assert plain.shape == header.shape == (1, 12)
    assert plain.iloc[0, 0] == header.iloc[0, 0]


def test_normalize_funding() -> None:
    raw = pd.DataFrame(
        {
            "calc_time": [1704096000000, 1704067200000],
            "funding_interval_hours": [8, 8],
            "last_funding_rate": [0.0001, 0.0002],
        }
    )
    f = binance.normalize_funding(raw)
    assert list(f.columns) == ["ts", "interval_h", "funding_rate"]
    assert f["ts"].iloc[0] == pd.Timestamp("2024-01-01", tz="UTC")


def test_month_bounds() -> None:
    start, last = binance.month_bounds_ms("2024-02")
    assert pd.Timestamp(start, unit="ms", tz="UTC") == pd.Timestamp("2024-02-01", tz="UTC")
    assert pd.Timestamp(last, unit="ms", tz="UTC") == pd.Timestamp("2024-02-29 23:59", tz="UTC")
    assert (last - start) // binance.MINUTE_MS + 1 == 29 * 1440


def test_concat_bars_keeps_schema() -> None:
    a = binance.normalize_klines(pd.DataFrame([ROW_2024]))
    b = binance.normalize_klines(pd.DataFrame([ROW_2025, ROW_2024]))
    out = binance.concat_bars([b, a])
    assert list(out.columns) == binance.BAR_COLS and len(out) == 2
    assert out["ts"].is_monotonic_increasing


def test_um_klines_same_schema_with_venue() -> None:
    """FR-ING-02 : perpétuels au même schéma que le spot, venue = binance_um."""
    spot = binance.normalize_klines(pd.DataFrame([ROW_2024]))
    um = binance.normalize_klines(pd.DataFrame([ROW_2024]), "binance_um")
    assert list(um.columns) == list(spot.columns) == binance.BAR_COLS
    assert (spot["venue"] == "binance_spot").all() and (um["venue"] == "binance_um").all()
    assert um.dtypes.equals(spot.dtypes)


def test_unknown_venue_rejected() -> None:
    import pytest

    with pytest.raises(ValueError):
        binance.normalize_klines(pd.DataFrame([ROW_2024]), "bybit")


def test_archive_urls_per_venue(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Spot et perpétuels lisent des archives distinctes ; relancer ne retélécharge rien."""
    from quant import settings

    monkeypatch.setattr(settings, "RAW", tmp_path)
    seen: list[str] = []
    line = ",".join(map(str, ROW_2024)) + "\n"

    def fake(urls: list[str], dests: list) -> list[bool]:  # type: ignore[type-arg]
        seen.extend(urls)
        for d in dests:
            d.parent.mkdir(parents=True, exist_ok=True)
            d.write_bytes(_zip(line))
        return [True] * len(urls)

    monkeypatch.setattr(binance, "_archive_months", fake)
    df, missing = binance.klines_archive("BTCUSDT", ["2024-01"], "binance_um")
    assert "/futures/um/monthly/klines/BTCUSDT/1m/" in seen[0] and missing == []
    assert df["venue"].iloc[0] == "binance_um"
    binance.klines_archive("BTCUSDT", ["2024-01"])
    assert "/spot/monthly/klines/" in seen[1]
    assert (tmp_path / "binance" / "um_klines").exists() and (
        tmp_path / "binance" / "klines"
    ).exists()


def test_fetch_skips_existing(tmp_path) -> None:  # type: ignore[no-untyped-def]
    class Boom:
        def get(self, *a: object, **k: object) -> None:
            raise AssertionError("ne doit pas retélécharger")

    dest = tmp_path / "x.zip"
    dest.write_bytes(b"data")
    assert binance._fetch("http://x", dest, Boom())  # type: ignore[arg-type]


def test_normalize_metrics() -> None:
    raw = pd.DataFrame(
        {
            "create_time": ["2024-06-01 00:05:00", "2024-06-01 00:00:00", "2024-06-01 00:05:00"],
            "symbol": ["BTCUSDT"] * 3,
            "sum_open_interest": ["1", "0", "1"],
            "sum_open_interest_value": ["5e9", "4e9", "5e9"],
            "count_toptrader_long_short_ratio": ["2.1", "2.0", "2.1"],
            "sum_toptrader_long_short_ratio": ["1.5", "1.4", "1.5"],
            "count_long_short_ratio": ["2.2", "2.0", "2.2"],
            "sum_taker_long_short_vol_ratio": ["0.9", "1.1", "0.9"],
        }
    )
    out = binance.normalize_metrics(raw)
    assert list(out.columns) == list(binance.METRICS_COLS.values())
    assert len(out) == 2 and out["ts"].is_monotonic_increasing
    assert str(out["ts"].dt.tz) == "UTC" and out["ls_accounts"].iloc[0] == 2.0
    assert np.isnan(out["oi"].iloc[0])  # un zéro publié devient manquant
