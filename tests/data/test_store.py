from __future__ import annotations

from quant.data import store


def test_bars_path_per_venue(tmp_path) -> None:  # type: ignore[no-untyped-def]
    assert store.bars_path("BTCUSDT", tmp_path).name == "BTCUSDT_1m.parquet"
    assert store.bars_path("BTCUSDT", tmp_path, "binance_um").name == "BTCUSDT_um_1m.parquet"
