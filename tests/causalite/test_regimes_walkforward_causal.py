"""FR-REG-02/03 : en walk-forward, la probabilité à t ne dépend d'aucune donnée après t."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant.regimes.walkforward import WalkForwardConfig, walk_forward

CFG = WalkForwardConfig(train_days=60, min_train_days=40, refit_days=15, warmup_h=48)


def regime_returns(n: int = 24 * 120, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    sd = np.repeat(rng.choice([0.002, 0.005, 0.015], n // 48 + 1), 48)[:n]
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    return pd.Series(rng.normal(0, sd), index=idx)


def test_walk_forward_probabilities_are_causal() -> None:
    r = regime_returns()
    base, _ = walk_forward(r, CFG)
    rng = np.random.default_rng(5)
    for t in (r.index[24 * 50], r.index[24 * 80 + 7]):
        moved = r.copy()
        after = moved.index > t
        moved[after] = moved[after] * rng.uniform(0.2, 5, after.sum())
        probs, _ = walk_forward(moved, CFG)
        pd.testing.assert_frame_equal(probs.loc[:t], base.loc[:t])
