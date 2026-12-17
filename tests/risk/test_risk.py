from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant.risk import sizing
from quant.risk.killswitch import KillConfig, KillSwitch
from quant.risk.limits import Mode, Order, RiskManager
from quant.settings import load_risk

CFG = load_risk()
T0 = pd.Timestamp("2025-01-06 10:00", tz="UTC")


# --- FR-RISK-01 : dimensionnement ---------------------------------------------------------
def test_trade_fraction_respects_risk_per_trade_and_leverage() -> None:
    assert sizing.trade_fraction(CFG, stop_frac=0.02) == pytest.approx(CFG.risk_per_trade / 0.02)
    assert sizing.trade_fraction(CFG, stop_frac=1e-5) == CFG.max_leverage


def test_trade_fraction_quarter_kelly_cap() -> None:
    f = sizing.trade_fraction(CFG, stop_frac=0.001, edge=0.001, var=0.0004)
    assert f == pytest.approx(CFG.kelly_fraction * 0.001 / 0.0004)
    assert sizing.trade_fraction(CFG, stop_frac=0.02, edge=-0.001, var=0.0004) == 0.0


def test_vol_target_scale_on_known_volatility() -> None:
    """Rendements de volatilité connue : l'exposition ramène la volatilité à la cible."""
    rng = np.random.default_rng(0)
    idx = pd.date_range("2024-01-01", periods=2000, freq="D")
    r = pd.Series(rng.normal(0, 0.03, len(idx)), index=idx)
    scale = sizing.vol_target_scale(r, CFG)
    assert scale.iloc[500:].median() == pytest.approx(sizing.target_daily_vol(CFG) / 0.03, rel=0.1)
    assert (r * scale).iloc[500:].std() == pytest.approx(sizing.target_daily_vol(CFG), rel=0.1)


def test_vol_target_scale_is_causal() -> None:
    idx = pd.date_range("2024-01-01", periods=300, freq="D")
    r = pd.Series(np.random.default_rng(1).normal(0, 0.01, 300), index=idx)
    base = sizing.vol_target_scale(r, CFG)
    r2 = r.copy()
    r2.iloc[200:] *= 10
    assert base.iloc[:201].equals(sizing.vol_target_scale(r2, CFG).iloc[:201])


# --- FR-RISK-02 : limites dures ----------------------------------------------------------
def rm(equity: float = 1000.0) -> RiskManager:
    return RiskManager(CFG, equity, T0)


def test_order_within_limits_is_accepted() -> None:
    d = rm().check(Order("BTCUSDT", 200.0, 0.02))  # risque 4 € = 0,4 %
    assert d.ok and not d.paper


def test_risk_per_trade_limit() -> None:
    assert not rm().check(Order("BTCUSDT", 300.0, 0.02)).ok  # 6 € = 0,6 %


def test_leverage_limit() -> None:
    m = rm()
    m.fill("BTCUSDT", 2500.0)
    assert not m.check(Order("ETHUSDT", 600.0, 0.001)).ok
    assert m.check(Order("ETHUSDT", 400.0, 0.001)).ok


def test_daily_loss_blocks_new_risk_until_next_day() -> None:
    m = rm()
    m.mark(T0 + pd.Timedelta(hours=1), 975.0)  # -2,5 % dans la journée
    assert not m.check(Order("BTCUSDT", 100.0, 0.02)).ok
    m.fill("BTCUSDT", 100.0)
    assert m.check(Order("BTCUSDT", 0.0, 0.02)).ok  # sortir reste possible
    m.mark(T0 + pd.Timedelta(days=1), 975.0)
    assert m.check(Order("BTCUSDT", 100.0, 0.02)).ok


def test_capital_capped_by_active_tier() -> None:
    m = rm(equity=50_000.0)
    assert m.capital == CFG.capital_cap_eur
    assert not m.check(Order("BTCUSDT", CFG.capital_cap_eur * 3.5, 0.0001)).ok


# --- FR-RISK-03 : paliers ----------------------------------------------------------------
def test_drawdown_tiers_are_automatic_and_logged() -> None:
    m = rm()
    days = [1000, 950, 899, 899, 890, 799]  # jour 3 : perte du jour nulle
    for i, eq in enumerate(days):
        m.mark(T0 + pd.Timedelta(days=i), float(eq))
        if i == 3:
            assert m.mode == Mode.PAPER and m.check(Order("BTCUSDT", 100.0, 0.02)).paper
    assert m.mode == Mode.ARRET
    assert not m.check(Order("BTCUSDT", 100.0, 0.02)).ok
    assert [e["event"] for e in m.journal if e["event"] != "ordre_refuse"] == [
        "retour_paper",
        "arret",
    ]
    m.resume("revue faite")
    assert m.mode == Mode.ACTIF and m.journal[-1]["event"] == "reprise_manuelle"


# --- FR-RISK-04 : coupe-circuit ----------------------------------------------------------
class FakeBroker:
    def __init__(self) -> None:
        self.positions = {"BTCUSDT": 300.0, "ETHUSDT": -200.0}
        self.closed_at: list[int] = []

    def close_all(self) -> None:
        self.positions.clear()
        self.closed_at.append(1)


def run_loop(ks: KillSwitch, seconds: int, data_until: int, hb_until: int) -> int | None:
    for s in range(seconds):
        now = T0 + pd.Timedelta(seconds=s)
        if s <= data_until:
            ks.on_data(now)
        if s <= hb_until:
            ks.on_heartbeat(now)
        if ks.tick(now):
            return s
    return None


@pytest.mark.parametrize(("data_until", "hb_until"), [(100, 10_000), (10_000, 100)])
def test_killswitch_closes_everything_within_60s(data_until: int, hb_until: int) -> None:
    b, alerts = FakeBroker(), []
    ks = KillSwitch(b, alerts.append, T0)
    s = run_loop(ks, 400, data_until, hb_until)
    assert s is not None and s - min(data_until, hb_until) < 60
    assert b.positions == {} and len(alerts) == 1 and len(b.closed_at) == 1


def test_killswitch_on_slippage_and_only_once() -> None:
    b, alerts = FakeBroker(), []
    ks = KillSwitch(b, alerts.append, T0, KillConfig(max_slippage_bp=50))
    ks.on_fill(T0, expected=100.0, executed=100.3)
    assert not ks.tripped
    ks.on_fill(T0, expected=100.0, executed=101.0)
    ks.on_fill(T0, expected=100.0, executed=102.0)
    assert ks.tripped and len(alerts) == 1 and "100 pb" in alerts[0]


def test_killswitch_quiet_when_all_is_well() -> None:
    b, alerts = FakeBroker(), []
    assert run_loop(KillSwitch(b, alerts.append, T0), 300, 10_000, 10_000) is None
    assert b.positions and not alerts


def test_simulation_switches_to_paper_on_drawdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from quant import settings
    from quant.risk import simulate

    monkeypatch.setattr(settings, "REPORTS", tmp_path)
    idx = pd.date_range("2024-01-01", periods=200, freq="D", tz="UTC")
    rng = np.random.default_rng(2)
    r = pd.Series(rng.normal(0.0005, 0.004, 200), index=idx)
    r.iloc[100:130] = -0.006  # longue série de pertes
    out = simulate.run("H-TEST", r)
    events = [e["event"] for e in out["evenements"]]
    assert events and events[0] == "retour_paper"
    i = out["courbe"]["mode"].index("paper")
    assert len(set(out["courbe"]["reel"][i + 1 :])) == 1  # capital réel figé en paper
