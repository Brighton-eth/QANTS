from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from quant.execution.broker import BrokerError, DemoBroker, SimBroker, load_demo_keys
from quant.execution.router import Router
from quant.risk.killswitch import KillSwitch
from quant.risk.limits import Mode, RiskManager
from quant.settings import load_risk

T0 = pd.Timestamp("2025-01-06 10:00", tz="UTC")


def setup(kind: str = "market") -> tuple[SimBroker, Router, list[str]]:
    b = SimBroker(cash=1000.0, now=T0)
    b.set_price("BTCUSDT", 50_000.0, T0)
    alerts: list[str] = []
    r = Router(
        b,
        RiskManager(load_risk(), 1000.0, T0),
        KillSwitch(b, alerts.append, T0),
        kind=kind,  # type: ignore[arg-type]
        simulated=True,
    )
    return b, r, alerts


def test_market_rebalance_reaches_target_and_pays_fees() -> None:
    b, r, _ = setup()
    r.rebalance(T0, {"BTCUSDT": 0.2}, {"BTCUSDT": 50_000.0}, stop_frac=0.02)
    assert b.positions()["BTCUSDT"] == pytest.approx(200 / 50_000)
    assert b.equity() == pytest.approx(1000 - 200 * 0.00065)
    r.rebalance(T0, {"BTCUSDT": 0.0}, {"BTCUSDT": 50_000.0}, stop_frac=0.02)
    assert b.positions() == {}


def test_limit_order_fills_only_when_price_crosses() -> None:
    b, r, _ = setup("limit")
    r.rebalance(T0, {"BTCUSDT": 0.2}, {"BTCUSDT": 50_000.0}, stop_frac=0.02)
    assert b.positions() == {}
    b.set_price("BTCUSDT", 50_010.0, T0)
    assert b.positions() == {}
    b.set_price("BTCUSDT", 49_990.0, T0)
    assert b.positions()["BTCUSDT"] > 0 and b.fills[-1].maker


def test_risk_refusal_is_logged_and_nothing_sent() -> None:
    b, r, _ = setup()
    r.rebalance(T0, {"BTCUSDT": 0.5}, {"BTCUSDT": 50_000.0}, stop_frac=0.02)  # risque 1 %
    assert b.positions() == {} and r.journal[-1]["event"] == "refus_risque"


def test_paper_mode_blocks_orders_to_real_account() -> None:
    b, r, _ = setup()
    r.simulated = False
    r.risk.mode = Mode.PAPER
    r.rebalance(T0, {"BTCUSDT": 0.2}, {"BTCUSDT": 50_000.0}, stop_frac=0.02)
    assert b.positions() == {} and r.journal[-1]["event"] == "mode_paper"


def test_bad_fill_trips_killswitch_and_flattens() -> None:
    b, r, alerts = setup()
    r.rebalance(T0, {"BTCUSDT": 0.2}, {"BTCUSDT": 50_000.0}, stop_frac=0.02)
    r.on_fill(T0, "BTCUSDT", 0.0, 51_000.0, 50_000.0)  # 200 pb d'écart
    assert r.kill.tripped and b.positions() == {} and len(alerts) == 1
    r.rebalance(T0, {"BTCUSDT": 0.2}, {"BTCUSDT": 50_000.0}, stop_frac=0.02)
    assert b.positions() == {} and r.journal[-1]["event"] == "coupe_circuit_actif"


# --- compte démo --------------------------------------------------------------------------
class FakeExchange:
    def __init__(self, host: str = "https://demo-fapi.binance.com") -> None:
        self.urls = {"api": {"fapiPublic": f"{host}/fapi/v1", "fapiPrivate": f"{host}/fapi/v1"}}
        self.calls: list[tuple[Any, ...]] = []
        self.pos = [{"contracts": 0.004, "side": "long", "info": {"symbol": "BTCUSDT"}}]
        self.trades: list[dict[str, Any]] = []
        self.n = 0

    def fetch_positions(self) -> list[dict[str, Any]]:
        return self.pos

    def fetch_balance(self) -> dict[str, Any]:
        return {"total": {"USDT": 1000.0}}

    def create_order(self, *args: Any) -> dict[str, Any]:
        self.calls.append(("create", *args))
        self.n += 1
        return {"id": f"o{self.n}", "status": "open"}

    def fetch_my_trades(self, market: str, since: int) -> list[dict[str, Any]]:
        return [t for t in self.trades if t["symbol"] == market]

    def cancel_all_orders(self, market: str) -> None:
        self.calls.append(("cancel", market))


def test_demo_broker_refuses_real_endpoints() -> None:
    with pytest.raises(BrokerError):
        DemoBroker(FakeExchange("https://fapi.binance.com"))


def test_demo_broker_orders_and_close_all() -> None:
    ex = FakeExchange()
    b = DemoBroker(ex)
    assert b.positions() == {"BTCUSDT": 0.004} and b.equity() == 1000.0
    assert b.place("BTCUSDT", -0.002, "limit", expected=50_000.0, price=50_000.0) is None
    assert ex.calls[-1] == (
        "create",
        "BTC/USDT:USDT",
        "limit",
        "sell",
        0.002,
        50_000.0,
        {"timeInForce": "GTX"},
    )
    b.close_all()
    assert ex.calls[-2] == ("cancel", "BTC/USDT:USDT")
    assert ex.calls[-1][1:4] == ("BTC/USDT:USDT", "market", "sell")
    assert ex.calls[-1][-1] == {"reduceOnly": True}


def test_real_ccxt_client_is_demo_only() -> None:
    b = DemoBroker(keys=("cle-factice", "secret-factice"))
    assert all("demo-fapi" in str(v) for k, v in b.ex.urls["api"].items() if k.startswith("fapi"))


def test_demo_keys_from_dotenv(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(
        "BINANCE_DEMO_API_KEY=abc\nexport BINANCE_DEMO_API_SECRET='def'\n"
    )
    assert load_demo_keys(tmp_path, env={}) == ("abc", "def")
    with pytest.raises(BrokerError):
        load_demo_keys(tmp_path / "vide", env={})


def test_demo_fills_come_from_account_trades_once() -> None:
    ex = FakeExchange()
    b = DemoBroker(ex)
    b.place("BTCUSDT", -0.002, "limit", expected=50_000.0, price=50_000.0)
    assert b.poll_fills() == []
    ex.trades.append(
        {
            "id": "t1",
            "order": "o1",
            "symbol": "BTC/USDT:USDT",
            "side": "sell",
            "amount": 0.002,
            "price": 49_990.0,
            "timestamp": 1736157600000,
            "takerOrMaker": "maker",
            "fee": {"cost": 0.02},
        }
    )
    (f,) = b.poll_fills()
    assert (f.qty, f.price, f.expected, f.maker, f.fee) == (-0.002, 49_990.0, 50_000.0, True, 0.02)
    assert b.poll_fills() == []  # chaque exécution remontée une seule fois


def test_router_tracks_fills_and_reconciles() -> None:
    b, r, _ = setup()
    r.rebalance(T0, {"BTCUSDT": 0.2}, {"BTCUSDT": 50_000.0}, stop_frac=0.02)
    assert r.expected_qty["BTCUSDT"] == pytest.approx(b.positions()["BTCUSDT"])
    assert r.reconcile(T0) is None and r.strikes == 0


def test_two_reconcile_mismatches_trip_killswitch() -> None:
    b, r, alerts = setup()
    r.rebalance(T0, {"BTCUSDT": 0.2}, {"BTCUSDT": 50_000.0}, stop_frac=0.02)
    r.expected_qty["BTCUSDT"] *= 2  # une exécution manquée
    assert r.reconcile(T0) is not None and not r.kill.tripped
    assert r.reconcile(T0 + pd.Timedelta("1min")) is not None
    assert r.kill.tripped and "rapprochement" in (r.kill.reason or "") and b.positions() == {}
    assert len(alerts) == 1


def test_reconcile_strikes_reset_after_a_clean_check() -> None:
    _, r, _ = setup()
    r.rebalance(T0, {"BTCUSDT": 0.2}, {"BTCUSDT": 50_000.0}, stop_frac=0.02)
    q = r.expected_qty["BTCUSDT"]
    r.expected_qty["BTCUSDT"] = 2 * q
    r.reconcile(T0)
    r.expected_qty["BTCUSDT"] = q
    assert r.reconcile(T0) is None and r.strikes == 0
