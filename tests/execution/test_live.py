from __future__ import annotations

import numpy as np
import pandas as pd

from quant.data.panel import asof_metrics
from quant.execution.feed import (
    BarBook,
    is_kline,
    parse_kline,
    parse_ls,
    stream_bars,
    stream_url,
)
from quant.execution.live import LiveCrowd
from quant.features import FeatureSpec
from quant.lab.backtest import ExtremeRule, extreme_rule


def test_live_crowd_matches_offline_feature() -> None:
    """Même z-score minute par minute que la feature du laboratoire (days=1)."""
    rng = np.random.default_rng(0)
    snaps = pd.date_range("2024-01-01", periods=1200, freq="5min", tz="UTC")
    m = pd.DataFrame(
        {
            "ts": snaps,
            "ls_accounts": np.exp(np.cumsum(rng.normal(0, 0.01, len(snaps)))) * 2,
            "ls_top_positions": 1.0,
            "oi": 1.0,
            "oi_usd": 1.0,
            "taker_ratio": 1.0,
        }
    )
    idx = pd.date_range("2024-01-01", periods=5000, freq="1min", tz="UTC")
    panel = asof_metrics(idx, m)
    panel["oi"] = 1e5
    offline = FeatureSpec.of("crowd", days=1).compute(panel).iloc[:, 0]
    live = LiveCrowd(days=1)
    for ts, v in zip(m["ts"], m["ls_accounts"], strict=True):
        live.add_snapshot(ts, v)
    got = pd.Series([live.update(t) for t in idx], index=idx)
    both = offline.notna() | got.notna()
    np.testing.assert_allclose(got[both], offline[both], rtol=1e-7, atol=1e-7)


def test_extreme_rule_step_equals_vectorised() -> None:
    z = pd.Series(np.random.default_rng(1).normal(0, 1.5, 3000))
    rule = ExtremeRule(2.0, 480)
    steps = [rule.step(v) for v in z]
    assert steps == extreme_rule(z, 2.0, 480).tolist()


def test_parse_kline_only_closed_bars() -> None:
    k = {"t": 1736157600000, "s": "BTCUSDT", "o": "1", "h": "2", "l": "0.5", "c": "1.5", "v": "3"}
    msg = {"stream": "btcusdt@kline_1m", "data": {"e": "kline", "k": {**k, "x": False}}}
    assert parse_kline(msg) is None
    msg["data"]["k"]["x"] = True
    bar = parse_kline(msg)
    assert (
        bar is not None
        and bar.close == 1.5
        and bar.ts == pd.Timestamp("2025-01-06 10:00", tz="UTC")
    )


def test_unclosed_kline_counts_as_fresh_data() -> None:
    """Le coupe-circuit (30 s) doit voir les mises à jour de prix, pas seulement les barres
    closes (une par minute) : sinon il se déclenche avant la première clôture."""
    k = {"t": 1736157600000, "s": "BTCUSDT", "o": "1", "h": "2", "l": "0.5", "c": "1.5", "v": "3"}
    assert is_kline({"stream": "x", "data": {"e": "kline", "k": {**k, "x": False}}})
    assert is_kline({"e": "kline", "k": {**k, "x": True}})
    assert not is_kline({"result": None, "id": 1})


def test_stream_reports_data_on_every_kline_message() -> None:
    import asyncio
    import json

    import websockets

    k = {"t": 1736157600000, "s": "BTCUSDT", "o": "1", "h": "2", "l": "0.5", "c": "1.5", "v": "3"}
    msgs = [{"e": "kline", "k": {**k, "x": False}}, {"e": "kline", "k": {**k, "x": True}}]
    bars: list[object] = []
    ticks: list[pd.Timestamp] = []

    async def scenario() -> None:
        stop = asyncio.Event()

        async def serve(ws: websockets.ServerConnection) -> None:
            for m in msgs:
                await ws.send(json.dumps(m))
            await ws.wait_closed()

        async def on_bar(bar: object) -> None:
            bars.append(bar)
            stop.set()

        async with websockets.serve(serve, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            await asyncio.wait_for(
                stream_bars(
                    ["BTCUSDT"],
                    on_bar,
                    lambda ts: None,
                    stop,
                    url=f"ws://127.0.0.1:{port}",
                    on_data=ticks.append,
                ),
                timeout=5,
            )

    asyncio.run(scenario())
    assert len(ticks) == 2 and len(bars) == 1


def test_bar_book_detects_gaps_and_duplicates() -> None:
    k = {"s": "BTCUSDT", "o": "1", "h": "1", "l": "1", "c": "1", "v": "1", "x": True}
    book = BarBook()
    bars = [
        parse_kline({"e": "kline", "k": {**k, "t": 1736157600000 + i * 60_000}})
        for i in (0, 1, 1, 4)
    ]
    added = [book.add(b) for b in bars if b is not None]
    assert added == [True, True, False, True] and book.gaps[0][2] == 2


def test_stream_url_and_ls_parsing() -> None:
    assert stream_url(["BTCUSDT", "ETHUSDT"]).endswith("btcusdt@kline_1m/ethusdt@kline_1m")
    assert "demo-fstream" in stream_url(["BTCUSDT"])
    s = parse_ls(
        [
            {"timestamp": 1736157900000, "longShortRatio": "1.8"},
            {"timestamp": 1736157600000, "longShortRatio": "1.7"},
        ]
    )
    assert s.iloc[0] == 1.7 and s.index.is_monotonic_increasing


def test_paper_loop_takes_the_backtest_decisions() -> None:
    """Boucle de paper trading (simulateur) : mêmes entrées que la règle du backtest."""
    from quant.execution.broker import SimBroker
    from quant.execution.feed import Bar
    from quant.execution.paper import PaperTrader, make_router

    rng = np.random.default_rng(3)
    idx = pd.date_range("2024-01-01", periods=6000, freq="1min", tz="UTC")
    close = 50_000 * np.exp(np.cumsum(rng.normal(0, 5e-4, len(idx))))
    snaps = pd.date_range("2024-01-01", periods=1300, freq="5min", tz="UTC")
    ls = np.exp(np.cumsum(rng.normal(0, 0.02, len(snaps)))) * 2
    broker = SimBroker(cash=1000.0, now=idx[0])
    broker.set_price("BTCUSDT", float(close[0]), idx[0])
    trader = PaperTrader(["BTCUSDT"], make_router(broker, idx[0], simulated=True))
    trader.crowd["BTCUSDT"] = LiveCrowd(days=1)
    for ts, v in zip(snaps, ls, strict=True):
        trader.crowd["BTCUSDT"].add_snapshot(ts, float(v))
    for ts, c in zip(idx, close, strict=True):
        trader.on_bar(Bar("BTCUSDT", ts, c, c, c, c, 1.0))
    live = [
        pd.Timestamp(e["ts"]) - pd.Timedelta("1min")
        for e in trader.events
        if e["event"] == "cible" and e["cible"] != 0 and np.isfinite(e["z"])
    ]
    m = pd.DataFrame(
        {
            "ts": snaps,
            "ls_accounts": ls,
            "ls_top_positions": 1.0,
            "oi": 1.0,
            "oi_usd": 1.0,
            "taker_ratio": 1.0,
        }
    )
    panel = asof_metrics(idx, m)
    z = FeatureSpec.of("crowd", days=1).compute(panel).iloc[:, 0]
    off = extreme_rule(z, 2.0, 480)
    entries = list(off[(off != 0) & (off.shift(fill_value=0) == 0)].index)
    assert len(entries) >= 2 and live == entries
