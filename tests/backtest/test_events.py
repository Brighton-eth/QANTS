from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.backtest import events as eb
from quant.backtest import vectorized as vb
from quant.backtest.costs import CostModel

SPOT = CostModel("binance_spot", 10.0, 10.0, 0.5, 1.0, funding=False)
UM = CostModel("binance_um", 2.0, 5.0, 0.5, 1.0, funding=True)


def walk(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, n)))
    o = np.r_[100.0, c[:-1]] * np.exp(rng.normal(0, 2e-4, n))
    hi = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 3e-4, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 3e-4, n)))
    idx = pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC")
    return pd.DataFrame({"open": o, "high": hi, "low": lo, "close": c}, index=idx)


def reference_signal(b: pd.DataFrame) -> pd.Series:
    """Signal simple de référence : retour à la moyenne sur 30 min, ±1 ou à plat."""
    z = np.log(b["close"]).diff(30)
    return -np.sign(z).where(z.abs() > 0.003, 0.0)


def test_market_orders_agree_with_vectorized_within_0_1pct() -> None:
    b = walk(20_000)
    s = reference_signal(b)
    v = vb.run(b, s, SPOT)
    e = eb.run(b, s, SPOT)
    assert v.n_trades > 100
    assert e.gross.sum() == pytest.approx(v.gross.sum(), rel=1e-3)  # critère EPIC-4
    assert np.allclose(e.gross, v.gross, atol=1e-12) and np.allclose(e.costs, v.costs)
    pd.testing.assert_series_equal(e.held, v.held)
    assert len(e.fills) == v.n_trades and set(e.fills["liquidity"]) == {"taker"}


def _one_bar(o: float, h: float, lo: float, c: float) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=2, freq="1min", tz="UTC")
    return pd.DataFrame(
        {"open": [100, o], "high": [100, h], "low": [100, lo], "close": [100, c]}, index=idx
    )


def test_bid_never_filled_unless_price_trades_below() -> None:
    lim = eb.OrderPolicy("limit")
    buy = pd.Series([1.0, 1.0], index=_one_bar(100, 101, 100, 100.5).index)
    touch = eb.run(_one_bar(100.2, 101, 100.0, 100.5), buy, SPOT, policy=lim)
    assert touch.fills.empty and touch.held.iloc[-1] == 0  # touche 100 sans passer dessous
    through = eb.run(_one_bar(100.2, 101, 99.9, 100.5), buy, SPOT, policy=lim)
    assert through.fills["price"].tolist() == [100.0]
    assert through.costs.iloc[-1] == pytest.approx(10e-4)  # maker : frais seuls
    gap = eb.run(_one_bar(99.5, 101, 99.4, 100.5), buy, SPOT, policy=lim)
    assert gap.fills["price"].tolist() == [99.5]  # ouverture sous la limite
    queue = eb.OrderPolicy("limit", penetration_bp=20)
    assert eb.run(_one_bar(100.2, 101, 99.9, 100.5), buy, SPOT, policy=queue).fills.empty
    sell = -buy
    assert eb.run(_one_bar(99.8, 100.0, 99, 99.5), sell, SPOT, policy=lim).fills.empty
    assert len(eb.run(_one_bar(99.8, 100.1, 99, 99.5), sell, SPOT, policy=lim).fills) == 1


def test_limit_expiry_cancel_or_fallback_market() -> None:
    idx = pd.date_range("2024-01-01", periods=5, freq="1min", tz="UTC")
    flat = pd.DataFrame({"open": 100.0, "high": 100.5, "low": 100.0, "close": 100.0}, index=idx)
    t = pd.Series(1.0, index=idx)
    r = eb.run(flat, t, SPOT, policy=eb.OrderPolicy("limit", ttl=2))
    assert r.fills.empty and r.cancelled == 1
    fb = eb.run(flat, t, SPOT, policy=eb.OrderPolicy("limit", ttl=2, fallback_market=True))
    assert fb.fills["ts"].tolist() == [idx[3]] and fb.fills["liquidity"].tolist() == ["taker"]


def test_fallback_exit_never_leaves_a_position_open() -> None:
    idx = pd.date_range("2024-01-01", periods=8, freq="1min", tz="UTC")
    c = [100.0, 100.0, 99.0, 98.0, 98.0, 98.0, 98.0, 98.0]
    bars = pd.DataFrame(
        {"open": c, "high": [x + 0.05 for x in c], "low": [x - 1.5 for x in c], "close": c},
        index=idx,
    )
    t = pd.Series([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], index=idx)
    stuck = eb.run(bars, t, SPOT, policy=eb.OrderPolicy("limit", ttl=2))
    assert stuck.held.iloc[-1] == 1.0  # sortie limite jamais remplie : position bloquée
    pol = eb.OrderPolicy("limit", ttl=2, fallback_exit=True)
    out = eb.run(bars, t, SPOT, policy=pol)
    assert out.held.iloc[-1] == 0.0
    assert out.fills["liquidity"].tolist() == ["maker", "taker"]


def test_no_lookahead_and_refusals() -> None:
    b = walk(600, seed=3)
    s = reference_signal(b)
    pol = eb.OrderPolicy("limit", offset_bp=2, ttl=3)
    base = eb.run(b, s, SPOT, policy=pol).net
    b2, s2 = b.copy(), s.copy()
    b2.iloc[400:] *= 0.7
    s2.iloc[400:] = -s2.iloc[400:]
    pd.testing.assert_series_equal(base.iloc[:400], eb.run(b2, s2, SPOT, policy=pol).net.iloc[:400])
    with pytest.raises(vb.BacktestRefused):
        eb.run(b, s, SPOT, lag=0)
    with pytest.raises(vb.BacktestRefused):
        eb.run(b, s, UM)
    with pytest.raises(vb.BacktestRefused):
        eb.run(b, s * 5, SPOT, max_leverage=3)
