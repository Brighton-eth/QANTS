"""Les étiquettes lisent le futur, mais seulement jusqu'à t+h (NFR-1)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant.labels import triple_barrier, vol_scaled_return

H = 30


def test_labels_ignore_data_beyond_horizon() -> None:
    rng = np.random.default_rng(2)
    n = 2000
    idx = pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC")
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 1e-3, n))), index=idx)
    sigma = pd.Series(1e-3, index=idx)
    base = triple_barrier(close, sigma, H)
    base_y = vol_scaled_return(close, sigma, H)
    for t in (100, 999, 1500):
        moved = close.copy()
        moved.iloc[t + H + 1 :] *= rng.uniform(0.5, 2, n - t - H - 1)
        pd.testing.assert_frame_equal(
            triple_barrier(moved, sigma, H).iloc[: t + 1], base.iloc[: t + 1]
        )
        pd.testing.assert_series_equal(
            vol_scaled_return(moved, sigma, H).iloc[: t + 1], base_y.iloc[: t + 1]
        )
