from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from quant import settings


def test_repo_configs_are_valid() -> None:
    i = settings.load_instruments()
    assert [x.symbol for x in i.of_kind("crypto")] == ["BTCUSDT", "ETHUSDT"]
    assert len(i.of_kind("forex")) == 3
    assert set(settings.load_costs().venues) == {
        "binance_spot",
        "binance_um",
        "dukascopy",
        "oanda",
        "histdata",
        "hyperliquid",
    }
    r = settings.load_risk()
    assert r.mode == "paper"
    assert r.capital_cap_eur == 1000


def test_months_inclusive_across_year() -> None:
    p = settings.Period(start="2025-11", end="2026-02")
    assert p.months() == ["2025-11", "2025-12", "2026-01", "2026-02"]
    assert len(settings.Period(start="2022-01", end="2026-11").months()) == 59


def test_period_rejects_reversed() -> None:
    with pytest.raises(ValidationError):
        settings.Period(start="2026-01", end="2025-01")


def _risk(tmp_path: Path, **override: object) -> Path:
    base = yaml.safe_load((settings.CONFIG / "risk.yaml").read_text())
    base.update(override)
    p = tmp_path / "risk.yaml"
    p.write_text(yaml.safe_dump(base))
    return p


@pytest.mark.parametrize(
    "override",
    [
        {"max_leverage": 4.0},
        {"risk_per_trade": 0.01},
        {"daily_loss_limit": 0.05},
        {"kelly_fraction": 0.5},
        {"capital_tiers_eur": [1000, 2500, 10000]},
        {"capital_tiers_eur": [2500, 1000]},
        {"active_tier": 3},
        {"drawdown_to_paper": 0.25},
        {"mode": "real"},
        {"unknown_key": 1},
    ],
)
def test_risk_limits_enforced(tmp_path: Path, override: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        settings.load_risk(_risk(tmp_path, **override))


def test_forex_requires_price_factor() -> None:
    with pytest.raises(ValidationError):
        settings.Instrument(symbol="EURUSD", kind="forex", venue="dukascopy")


def test_negative_cost_rejected() -> None:
    with pytest.raises(ValidationError):
        settings.VenueCosts(maker_bp=-1, taker_bp=1, half_spread_bp=0, slippage_bp=0, funding=False)


def test_macro_calendar_is_valid_and_sorted() -> None:
    ev = settings.load_macro().events
    ts = [e.ts for e in ev]
    assert len(ev) >= 79 and ts == sorted(ts)
    assert {e.type for e in ev} == {"fomc", "cpi"}
