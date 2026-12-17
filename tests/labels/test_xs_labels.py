import numpy as np
import pandas as pd

from quant.labels.xs import forward_relative


def test_forward_relative_timing_and_demeaning() -> None:
    idx = pd.date_range("2024-01-01", periods=10, freq="1h", tz="UTC")
    close = pd.DataFrame({"A": np.exp(np.arange(10.0)), "B": np.ones(10)}, index=idx)
    mask = pd.DataFrame(True, index=idx, columns=close.columns)
    y = forward_relative(close, mask, h=2)
    # A : log(close[t+3]/close[t+1]) = 2 ; B : 0 ; moyenne 1 -> +1 / -1
    assert y["A"].iloc[0] == 1.0 and y["B"].iloc[0] == -1.0
    assert y.iloc[-3:].isna().all().all()  # pas de prix de sortie


def test_forward_relative_ignores_data_beyond_horizon() -> None:
    idx = pd.date_range("2024-01-01", periods=20, freq="1h", tz="UTC")
    rng = np.random.default_rng(0)
    close = pd.DataFrame(np.exp(rng.normal(0, 0.01, (20, 3)).cumsum(0)), idx, list("ABC"))
    mask = pd.DataFrame(True, index=idx, columns=close.columns)
    base = forward_relative(close, mask, h=3).iloc[5]
    c2 = close.copy()
    c2.iloc[10:] *= 5  # t = 5, h = 3 : la cible lit close[6] et close[9], rien après
    pd.testing.assert_series_equal(forward_relative(c2, mask, h=3).iloc[5], base)


def test_delisted_contract_settles_at_last_price() -> None:
    idx = pd.date_range("2024-01-01", periods=8, freq="1h", tz="UTC")
    close = pd.DataFrame(
        {"A": [1, 1, 2, np.nan, np.nan, np.nan, np.nan, np.nan], "B": [1.0] * 8}, idx
    )
    mask = pd.DataFrame(True, index=idx, columns=close.columns)
    y = forward_relative(close.astype(float), mask, h=3)
    assert np.isclose(y["A"].iloc[0], np.log(2) / 2)
