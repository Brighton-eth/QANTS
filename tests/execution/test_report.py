from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from quant.execution import report
from quant.execution.broker import SimBroker
from quant.execution.feed import Bar
from quant.execution.live import LiveCrowd
from quant.execution.paper import PaperTrader, flatten_leftovers, make_router

T0 = pd.Timestamp("2026-12-17 10:00", tz="UTC")


def ev(minute: int, event: str, **kw: Any) -> dict[str, Any]:
    return {"ts": (T0 + pd.Timedelta(minutes=minute)).isoformat(), "event": event, **kw}


def bars(prices: list[float]) -> list[dict[str, Any]]:
    return [ev(i, "barre", symbol="BTCUSDT", close=p) for i, p in enumerate(prices)]


def test_slippage_and_markout_signs() -> None:
    # achat attendu à 100, exécuté à 100,1 (10 pb de coût), le prix monte ensuite à 101
    events = bars([100.0, 100.0, 101.0, 101.0, 101.0, 101.0, 101.0]) + [
        ev(1, "execution", symbol="BTCUSDT", qty=1.0, prix=100.1, attendu=100.0, frais=0.02)
    ]
    ex = report.executions(sorted(events, key=lambda e: e["ts"]))
    (r,) = ex.to_dict("records")
    assert r["glissement_pb"] == pytest.approx(10.0)
    assert r["markout_1m_pb"] == pytest.approx((101 - 100.1) / 100.1 * 1e4)
    assert np.isnan(r["markout_30m_pb"])  # au-delà du journal


def test_sell_slippage_is_positive_when_filled_lower() -> None:
    events = bars([100.0, 100.0]) + [
        ev(1, "execution", symbol="BTCUSDT", qty=-1.0, prix=99.9, attendu=100.0)
    ]
    assert report.executions(events)["glissement_pb"].iloc[0] == pytest.approx(10.0)


def test_shortfall_counts_unfilled_part_at_next_price() -> None:
    # décision d'acheter 2 à 100 ; 1 seul exécuté à 100 ; entrée abandonnée à 102
    events = [
        *bars([100.0, 100.0, 101.0, 102.0]),
        ev(0, "cible", symbol="BTCUSDT", cible=0.2, prix=100.0, z=-2.5),
        ev(0, "ordre", symbol="BTCUSDT", qty=2.0, kind="limit", prix=100.0),
        ev(1, "execution", symbol="BTCUSDT", qty=1.0, prix=100.0, attendu=100.0, frais=0.0),
        ev(3, "entree_abandonnee", symbol="BTCUSDT"),
    ]
    events.sort(key=lambda e: e["ts"])
    (d,) = report.decisions(events).to_dict("records")
    assert d["taux_execution"] == 0.5 and d["abandonnee"]
    assert d["is_execution_pb"] == pytest.approx(0.0)
    assert d["is_total_pb"] == pytest.approx(1.0 * 2.0 / 200.0 * 1e4)  # 100 pb manqués


def test_paper_journal_feeds_daily_report(tmp_path: Path) -> None:
    """La boucle simulée écrit un journal par jour, sans écart de rapprochement, et le
    rapport du jour se construit à partir de ce seul fichier."""
    rng = np.random.default_rng(3)
    idx = pd.date_range("2024-01-01", periods=6000, freq="1min", tz="UTC")
    close = 50_000 * np.exp(np.cumsum(rng.normal(0, 5e-4, len(idx))))
    snaps = pd.date_range("2024-01-01", periods=1300, freq="5min", tz="UTC")
    ls = np.exp(np.cumsum(rng.normal(0, 0.02, len(snaps)))) * 2
    broker = SimBroker(cash=1000.0, now=idx[0])
    broker.set_price("BTCUSDT", float(close[0]), idx[0])
    trader = PaperTrader(
        ["BTCUSDT"], make_router(broker, idx[0], simulated=True), journal_dir=tmp_path
    )
    trader.crowd["BTCUSDT"] = LiveCrowd(days=1)
    for ts, v in zip(snaps, ls, strict=True):
        trader.crowd["BTCUSDT"].add_snapshot(ts, float(v))
    for ts, c in zip(idx, close, strict=True):
        trader.on_bar(Bar("BTCUSDT", ts, c, c, c, c, 1.0))
    assert not trader.router.kill.tripped
    assert not [e for e in trader.events if e["event"] == "ecart_rapprochement"]
    days = sorted(p.stem for p in tmp_path.glob("*.jsonl"))
    assert days == ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    fills = [e for e in trader.events if e["event"] == "execution"]
    assert fills and all("frais" in e for e in fills)
    rep = {
        d: report.build(d, tmp_path, tmp_path / "rapports") for d in days
    }  # au moins un jour avec des exécutions
    total = sum(r["executions"] for r in rep.values())
    assert total == len([e for e in fills if e["qty"]])
    some = next(r for r in rep.values() if r["executions"])
    assert some["part_maker"] > 0 and some["glissement_moyen_pb"] is not None
    saved = json.loads((tmp_path / "rapports" / f"{some['jour']}.json").read_text())
    assert saved["executions"] == some["executions"] and len(saved["detail"]) == some["executions"]


def test_leftover_positions_are_closed_at_start() -> None:
    broker = SimBroker(cash=1000.0, now=T0)
    broker.set_price("BTCUSDT", 50_000.0, T0)
    broker.place("BTCUSDT", 0.002, "market", expected=50_000.0)
    broker.poll_fills()  # session précédente
    trader = PaperTrader(["BTCUSDT"], make_router(broker, T0, simulated=True))
    flatten_leftovers(trader, T0)
    assert broker.positions() == {} and trader.router.expected_qty == {}
    assert trader.router.reconcile(T0) is None
    assert trader.events[0]["event"] == "fermeture_demarrage"
