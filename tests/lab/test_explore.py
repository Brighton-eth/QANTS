from __future__ import annotations

import numpy as np
import pandas as pd

from quant.lab import explore
from tests.conftest import make_bars


def test_variance_ratio_random_walk_near_one() -> None:
    r = np.random.default_rng(4).normal(0, 1, 50_000)
    vr, z = explore.variance_ratio(r, 15)
    assert abs(vr - 1) < 0.05 and abs(z) < 3


def test_variance_ratio_detects_mean_reversion() -> None:
    e = np.random.default_rng(5).normal(0, 1, 50_001)
    vr, z = explore.variance_ratio(np.diff(e), 5)  # MA(1) négatif : forte réversion
    assert vr < 0.5 and z < -10


def test_explore_crypto_shapes() -> None:
    bars = make_bars("2024-01-01", 30 * 1440)
    f = pd.DataFrame(
        {
            "ts": pd.date_range("2024-01-01", periods=90, freq="8h", tz="UTC"),
            "interval_h": 8,
            "funding_rate": 1e-4,
        }
    )
    out = explore.explore_crypto("X", bars, f)
    assert len(out["hour_vol_ratio"]) == 24 and len(out["dow_vol_ratio"]) == 7
    assert out["funding"]["share_positive"] == 1.0
    assert out["funding"]["mean_annual_pct"] == 10.95
