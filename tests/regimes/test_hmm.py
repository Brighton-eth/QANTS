from __future__ import annotations

import numpy as np
import pandas as pd

from quant.regimes import hmm


def test_fit_orders_states_by_volatility() -> None:
    rng = np.random.default_rng(3)
    parts = [rng.normal(0, s, 400) for s in (0.2, 1.5, 0.5, 0.2, 1.5, 0.5)]
    p = hmm.fit(np.concatenate(parts))
    assert np.all(np.diff(p.sd) > 0)
    np.testing.assert_allclose(p.trans.sum(axis=1), 1.0)


def test_hourly_returns() -> None:
    ts = pd.date_range("2024-01-01", periods=180, freq="1min", tz="UTC")
    close = pd.Series(np.r_[np.full(60, 100.0), np.full(60, 110.0), np.full(60, 99.0)], index=ts)
    r = hmm.hourly_returns(close)
    np.testing.assert_allclose(r.to_numpy(), [np.log(1.1), np.log(0.9)])
