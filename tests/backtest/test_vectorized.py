from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.backtest import vectorized as vb
from quant.backtest.costs import CostModel

SPOT = CostModel("binance_spot", 10.0, 10.0, 0.5, 1.0, funding=False)
UM = CostModel("binance_um", 2.0, 5.0, 0.5, 1.0, funding=True)


def bars(closes: list[float], opens: list[float] | None = None) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=len(closes), freq="1min", tz="UTC")
    o = opens if opens is not None else [closes[0], *closes[:-1]]
    return pd.DataFrame({"open": o, "close": closes}, index=idx)


def test_execution_at_next_open_and_exact_pnl() -> None:
    b = bars([100, 101, 103, 102], opens=[100, 100.5, 102, 103])
    tgt = pd.Series([1.0, 1.0, 0.0, 0.0], index=b.index)  # décidé à la clôture de la barre 0
    r = vb.run(b, tgt, SPOT)
    assert r.held.tolist() == [0.0, 1.0, 1.0, 0.0]
    # barre 1 : remplie à l'ouverture 100,5 -> 101 (réf. 100) ; barre 2 : 101 -> 103
    # barre 3 : sortie à l'ouverture
    assert r.gross.iloc[1] == pytest.approx((101 - 100.5) / 100)
    assert r.gross.iloc[2] == pytest.approx(103 / 101 - 1)
    assert r.gross.iloc[3] == pytest.approx(103 / 103 - 1)  # sortie à l'ouverture de la barre 3
    rate = (10 + 0.5 + 1) * 1e-4
    assert r.costs.tolist() == pytest.approx([0, rate, 0, rate])
    assert r.n_trades == 2 and r.turnover == 2.0
    assert r.net.sum() == pytest.approx(r.gross.sum() - 2 * rate)


def test_no_lookahead_future_perturbation() -> None:
    rng = np.random.default_rng(0)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, 500)))
    b = bars(list(c))
    tgt = pd.Series(np.sign(rng.normal(size=500)), index=b.index)
    base = vb.run(b, tgt, SPOT).net
    b2 = b.copy()
    b2.iloc[300:, :] *= 1.5  # on change le futur à partir de la barre 300
    tgt2 = tgt.copy()
    tgt2.iloc[300:] = -tgt2.iloc[300:]
    pert = vb.run(b2, tgt2, SPOT).net
    pd.testing.assert_series_equal(base.iloc[:300], pert.iloc[:300])


def test_costs_mandatory_lag_and_leverage() -> None:
    b = bars([100, 101, 102])
    t = pd.Series(1.0, index=b.index)
    with pytest.raises(vb.BacktestRefused):
        vb.run(b, t, None)  # type: ignore[arg-type]
    with pytest.raises(vb.BacktestRefused):
        vb.run(b, t, SPOT, lag=0)
    with pytest.raises(vb.BacktestRefused):
        vb.run(b, t * 4, SPOT, max_leverage=3.0)
    with pytest.raises(vb.BacktestRefused, match="funding"):
        vb.run(b, t, UM)  # perpétuel sans funding


def test_maker_cheaper_and_nan_is_flat() -> None:
    b = bars([100, 101, 102, 103])
    t = pd.Series([1.0, np.nan, 1.0, 1.0], index=b.index)
    taker = vb.run(b, t, SPOT)
    assert taker.held.tolist() == [0.0, 1.0, 0.0, 1.0]
    maker = vb.run(b, t, SPOT, liquidity="maker")
    assert maker.costs.sum() < taker.costs.sum()


def test_funding_charged_on_position_held_before_payment() -> None:
    b = bars([100.0] * 10)
    t = pd.Series([1.0] * 5 + [-1.0] * 5, index=b.index)
    f = pd.DataFrame(
        {"ts": [b.index[3] + pd.Timedelta("30s"), b.index[8]], "funding_rate": [1e-4, 2e-4]}
    )
    r = vb.run(b, t, UM, funding=f)
    # paiement 1 pendant la barre 3 : long -> paie ; paiement 2 à 8:00 pile : détenu avant = court
    assert r.funding.iloc[3] == pytest.approx(1e-4)
    assert r.funding.iloc[8] == pytest.approx(-2e-4)
    assert r.funding.sum() == pytest.approx(-1e-4)
