import numpy as np
import pandas as pd
import pytest

from quant.xs import portfolio
from quant.xs.trades import attribution, episodes, position_pnl


def _panel() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    idx = pd.date_range("2024-01-01", periods=12, freq="1h", tz="UTC")
    close = pd.DataFrame(
        {"A": 100 * np.cumprod(1 + np.full(12, 0.01)), "B": 50 * np.cumprod(1 - np.full(12, 0.02))},
        index=idx,
    )
    target = pd.DataFrame(0.0, index=idx, columns=["A", "B"])
    target.loc[idx[1], ["A", "B"]] = [0.5, -0.5]
    target.loc[idx[6], ["A", "B"]] = [0.0, 0.3]  # A fermé, B retourné
    fe = pd.DataFrame(0.0, index=idx, columns=["A", "B"])
    fe.loc[idx[5], "B"] = -0.001  # les courts paient
    return close, target.loc[[idx[1], idx[6]]], fe


def test_sums_match_portfolio_simulate() -> None:
    close, target, fe = _panel()
    pp = position_pnl(target, close, fe, 10.0)
    sim = portfolio.simulate(target, close, fe, 10.0)
    np.testing.assert_allclose(pp.net.sum(axis=1), sim["net"], atol=1e-12)


def test_episodes_split_on_sign_change_and_conserve_pnl() -> None:
    close, target, fe = _panel()
    pp = position_pnl(target, close, fe, 10.0)
    ep = episodes(pp)
    assert list(zip(ep["symbol"], ep["side"], strict=True)) == [
        ("A", "long"),
        ("B", "court"),
        ("B", "long"),
    ]
    a = ep.iloc[0]
    assert a["start"] == close.index[3] and a["end"] == close.index[7]  # t+2 (règle 3)
    assert a["gross"] == pytest.approx(0.5 * 0.01 * 5)
    assert ep["net"].sum() == pytest.approx(float(pp.net.to_numpy().sum()))
    short = ep.iloc[1]
    assert short["gross"] > 0 and short["funding"] < 0


def test_attribution_points_to_the_feature_used() -> None:
    class Lin:
        def predict(self, x: np.ndarray) -> np.ndarray:
            return 2.0 * x[:, 0]

    contrib = attribution(Lin(), np.array([0.4, 0.0]))
    assert contrib[0] == pytest.approx(0.8) and contrib[1] == 0.0
