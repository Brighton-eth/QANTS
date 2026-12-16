from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant import settings
from quant.backtest import costs
from quant.backtest.costs import BP, CostModel


def test_every_configured_venue_has_costs() -> None:
    for inst in settings.load_instruments().instruments:
        CostModel.for_venue(inst.venue)
        if inst.perp:
            assert CostModel.for_venue("binance_um").funding


def test_unknown_venue_refused() -> None:
    """Pas de backtest sans coûts : une venue absente de costs.yaml lève une erreur."""
    with pytest.raises(KeyError):
        CostModel.for_venue("bybit")


def test_rates() -> None:
    um = CostModel.for_venue("binance_um")
    assert um.rate("taker") == pytest.approx((5 + 0.5 + 1) * BP)
    assert um.rate("maker") == pytest.approx(2 * BP)
    spot = CostModel.for_venue("binance_spot")
    assert spot.rate("taker") > um.rate("taker")


def test_trading_cost_counts_turnover() -> None:
    m = CostModel("x", maker_bp=1, taker_bp=10, half_spread_bp=0, slippage_bp=0, funding=False)
    pos = pd.Series([1.0, 1.0, -1.0, 0.0])
    np.testing.assert_allclose(m.trading_cost(pos).to_numpy(), [1e-3, 0, 2e-3, 1e-3])


def test_funding_long_pays_short_receives() -> None:
    m = CostModel("x", 0, 0, 0, 0, funding=True)
    idx = pd.date_range("2024-01-01 07:58", periods=4, freq="1min", tz="UTC")
    pos = pd.Series([2.0, 2.0, -1.0, -1.0], index=idx)  # bascule à 08:00
    f = pd.DataFrame({"ts": [pd.Timestamp("2024-01-01 08:00", tz="UTC")], "funding_rate": [1e-4]})
    # paiement à 08:00 : position de la barre 07:59, soit 2 (longue) -> paie
    assert m.funding_cost(pos, f).iloc[0] == pytest.approx(2e-4)
    f2 = f.assign(ts=[pd.Timestamp("2024-01-01 08:01:30", tz="UTC")])
    assert m.funding_cost(pos, f2).iloc[0] == pytest.approx(-1e-4)  # courte -> reçoit


def test_funding_ignored_without_perp() -> None:
    m = CostModel("x", 0, 0, 0, 0, funding=False)
    f = pd.DataFrame(
        {
            "ts": pd.date_range("2024-01-01", periods=2, freq="8h", tz="UTC"),
            "funding_rate": [1e-4, 1e-4],
        }
    )
    assert (m.funding_cost(pd.Series([1.0]), f) == 0).all()


def _bars_with_spread(half_spread: float, n: int = 200_000, seed: int = 0) -> pd.DataFrame:
    """Prix efficient en marche aléatoire, transactions au bid ou à l'ask (modèle de Roll)."""
    rng = np.random.default_rng(seed)
    steps = 20
    m = np.cumsum(rng.normal(0, 2e-5, n * steps))
    trades = m + half_spread * rng.choice([-1, 1], n * steps)
    t = trades.reshape(n, steps)
    px = np.exp(t)
    return pd.DataFrame(
        {
            "ts": pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC"),
            "high": px.max(1),
            "low": px.min(1),
            "close": px[:, -1],
        }
    )


def test_spread_estimator_recovers_known_spread() -> None:
    est = costs.estimate_half_spread_bp(_bars_with_spread(2 * BP))
    assert est == pytest.approx(2.0, rel=0.25)


def test_spread_estimator_zero_spread_near_zero() -> None:
    assert costs.estimate_half_spread_bp(_bars_with_spread(0.0)) < 0.3
