"""T-6.1 : combinaison ridge et moyenne-variance, en walk-forward sans fuite."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.combine import model
from quant.lab import walkforward


def _data(n: int = 6000, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=n, freq="1h", tz="UTC")
    x = pd.DataFrame(rng.normal(size=(n, 3)), index=idx, columns=["a", "b", "bruit"])
    y = 0.10 * x["a"] - 0.07 * x["b"] + rng.normal(0, 1, n)
    return x, y


def test_ridge_recovers_signs_and_shrinks() -> None:
    x, y = _data()
    w = model.ridge(x.to_numpy(), y.to_numpy(), alpha=0.0)
    assert w[0] > 0 and w[1] < 0 and abs(w[2]) < abs(w[0])
    w_big = model.ridge(x.to_numpy(), y.to_numpy(), alpha=10.0)
    assert np.abs(w_big).sum() < np.abs(w).sum()


def test_ridge_ignores_missing_rows() -> None:
    x, y = _data(500)
    xx = x.to_numpy().copy()
    xx[:100, 0] = np.nan
    assert np.isfinite(model.ridge(xx, y.to_numpy())).all()


def test_mean_variance_prefers_better_and_diversifies() -> None:
    rng = np.random.default_rng(1)
    n = 20000
    common = rng.normal(0, 1, n)
    r = np.c_[
        0.05 + common + rng.normal(0, 1, n),
        0.01 + common + rng.normal(0, 1, n),
        0.05 + rng.normal(0, 1.4, n),
    ]
    w = model.mean_variance(r)
    assert np.isclose(np.abs(w).sum(), 1.0)
    assert w[0] > w[1] and w[2] > 0


def test_walk_forward_uses_only_training_data() -> None:
    x, y = _data()
    folds = list(walkforward.folds(pd.DatetimeIndex(x.index), horizon="1h", embargo="1D"))
    base = model.walk_forward(x, y, folds)
    assert base.forecast.notna().sum() == sum(f.n_test for f in folds)
    assert len(base.weights) == len(folds)
    # changer la cible d'un bloc de test ne change pas les poids de ce pli
    f = folds[2]
    y2 = y.copy()
    y2[f.test] = y2[f.test] * -50
    w1 = base.weights.iloc[2][["a", "b", "bruit"]].to_numpy(dtype=float)
    w2 = model.walk_forward(x, y2, folds).weights.iloc[2][["a", "b", "bruit"]].to_numpy(dtype=float)
    assert np.allclose(w1, w2)


def test_walk_forward_forecast_correlates_out_of_sample() -> None:
    x, y = _data(15000)
    folds = list(walkforward.folds(pd.DatetimeIndex(x.index), horizon="1h", embargo="1D"))
    fc = model.walk_forward(x, y, folds).forecast
    m = fc.notna()
    assert np.corrcoef(fc[m], y[m])[0, 1] > 0.08


@pytest.mark.parametrize("bad", [np.zeros((1, 2)), np.full((5, 2), np.nan)])
def test_mean_variance_degenerate(bad: np.ndarray) -> None:
    assert (model.mean_variance(bad) == 0).all()
