from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant.backtest import events as eb
from quant.backtest import market
from quant.backtest import vectorized as vb
from quant.backtest.costs import CostModel
from quant.data import store

UM = CostModel("binance_um", 2.0, 5.0, 0.5, 1.0, funding=True)


def flat_bars(days: int = 3) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=days * 1440, freq="1min", tz="UTC")
    return pd.DataFrame(
        {"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 1.0}, index=idx
    )


def funding8h(days: int = 3, rate: float = 1e-4) -> pd.DataFrame:
    ts = pd.date_range("2024-01-01", periods=days * 3 + 1, freq="8h", tz="UTC")
    return pd.DataFrame({"ts": ts, "interval_h": 8, "funding_rate": rate})


def test_long_pays_short_receives_same_in_both_modes() -> None:
    b, f = flat_bars(), funding8h()
    for sign in (1.0, -1.0):
        t = pd.Series(sign, index=b.index)
        v = vb.run(b, t, UM, funding=f)
        e = eb.run(b, t, UM, funding=f)
        # paiements à 08:00, 16:00, 00:00… ; le premier (00:00 du jour 1) précède la position
        assert v.funding.sum() == pytest.approx(sign * 8 * 1e-4)
        pd.testing.assert_series_equal(v.funding, e.funding)
        assert v.net.sum() == pytest.approx(-v.costs.sum() - sign * 8e-4)


def test_check_funding_refuses_gaps_and_short_history() -> None:
    b = flat_bars()
    s, e = b.index[0], b.index[-1]
    market.check_funding(funding8h(), s, e)
    holed = funding8h().drop(index=4)
    with pytest.raises(vb.BacktestRefused, match="trou"):
        market.check_funding(holed, s, e)
    with pytest.raises(vb.BacktestRefused, match="couvre pas"):
        market.check_funding(funding8h(1), s, e)


def test_load_perp_market_requires_funding(tmp_path: Path) -> None:
    b = flat_bars(2).reset_index(names="ts")
    store.write_bars("BTCUSDT", b, "binance_um", tmp_path)
    with pytest.raises(vb.BacktestRefused, match="funding absent"):
        market.load("BTCUSDT", "binance_um", root=tmp_path)
    store.write_funding("BTCUSDT", funding8h(2), tmp_path)
    m = market.load("BTCUSDT", "binance_um", root=tmp_path)
    assert m.funding is not None and m.cost.funding and len(m.bars) == 2 * 1440
    store.write_bars("BTCUSDT", b, "binance_spot", tmp_path)
    spot = market.load("BTCUSDT", "binance_spot", root=tmp_path)
    assert spot.funding is None and not spot.cost.funding
    assert np.isclose(spot.cost.rate("taker"), (10 + 0.5 + 1) * 1e-4)
