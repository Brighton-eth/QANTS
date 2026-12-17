import pandas as pd

from quant.data import xs

XML = (
    "<ListBucketResult><IsTruncated>true</IsTruncated>"
    "<CommonPrefixes><Prefix>data/futures/um/monthly/klines/BTCUSDT/</Prefix></CommonPrefixes>"
    "<CommonPrefixes><Prefix>data/futures/um/monthly/klines/BTCUSDT_230331/</Prefix></CommonPrefixes>"
    "<CommonPrefixes><Prefix>data/futures/um/monthly/klines/ETHBUSD/</Prefix></CommonPrefixes>"
    "<CommonPrefixes><Prefix>data/futures/um/monthly/klines/LUNAUSDT/</Prefix></CommonPrefixes>"
    "</ListBucketResult>"
)


def test_parse_listing_and_symbols() -> None:
    prefixes, keys, marker = xs.parse_listing(XML)
    assert len(prefixes) == 4 and keys == []
    assert marker == "data/futures/um/monthly/klines/LUNAUSDT/"
    # contrats datés et BUSD exclus, contrats retirés (LUNA) gardés
    assert xs.usdt_symbols(prefixes) == ["BTCUSDT", "LUNAUSDT"]
    assert xs.parse_listing("<IsTruncated>false</IsTruncated>")[2] is None


def test_months_in_period_only() -> None:
    keys = [
        "k/SOL-1h-2021-12.zip",
        "k/SOL-1h-2022-01.zip",
        "k/SOL-1h-2022-01.zip.CHECKSUM",
        "k/SOL-1h-2022-02.zip",
    ]
    assert xs.months_in(keys, "2022-01", "2026-11") == ["2022-01", "2022-02"]


def test_wide() -> None:
    ts = pd.date_range("2024-01-01", periods=3, freq="1h", tz="UTC")
    a = pd.DataFrame({"ts": ts, "close": [1.0, 2.0, 3.0]})
    b = pd.DataFrame({"ts": ts[1:], "close": [5.0, 6.0]})
    w = xs.wide({"A": a, "B": b}, "close")
    assert list(w.columns) == ["A", "B"] and w["B"].isna().sum() == 1
