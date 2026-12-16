from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def make_bars(start: str, minutes: int, seed: int = 0) -> pd.DataFrame:
    """Barres 1 min synthétiques cohérentes (OHLC valides, volume positif)."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, periods=minutes, freq="1min", tz="UTC")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 1e-4, minutes)))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 5e-5, minutes))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 5e-5, minutes))
    vol = rng.uniform(1, 10, minutes)
    return pd.DataFrame(
        {"ts": ts, "open": open_, "high": high, "low": low, "close": close, "volume": vol}
    )


@pytest.fixture
def bars() -> pd.DataFrame:
    return make_bars("2024-01-01", 3 * 1440)
