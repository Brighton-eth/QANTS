from __future__ import annotations

import numpy as np
import pandas as pd

from quant.regimes.walkforward import WalkForwardConfig, refit_dates, walk_forward
from tests.causalite.test_regimes_walkforward_causal import CFG, regime_returns


def test_refit_dates_respect_min_train() -> None:
    idx = pd.date_range("2024-01-01", "2024-06-30", freq="1h", tz="UTC")
    d = refit_dates(idx, CFG)
    assert d[0] == pd.Timestamp("2024-02-10", tz="UTC")
    assert all(b - a == pd.Timedelta(days=15) for a, b in zip(d, d[1:], strict=False))


def test_output_versioned_and_dated() -> None:
    r = regime_returns()
    probs, params = walk_forward(r, CFG)
    assert probs.index[0] == pd.Timestamp("2024-02-10", tz="UTC")
    assert probs["model_version"].nunique() == len(params) >= 4
    np.testing.assert_allclose(probs[["Calme", "Actif", "Stress"]].sum(axis=1), 1.0)
    for p in params:
        assert pd.Timestamp(p["train_end"]) == pd.Timestamp(p["model_version"])
        assert pd.Timestamp(p["train_end"]) - pd.Timestamp(p["train_start"]) == pd.Timedelta(
            days=60
        )
        assert p["sd"] == sorted(p["sd"])


def test_detects_volatility_regimes() -> None:
    r = regime_returns()
    probs, _ = walk_forward(r, CFG)
    calm_hours = r.abs().rolling(48).mean().reindex(probs.index) < 0.002
    assert probs.loc[calm_hours, "Calme"].mean() > 0.5


def test_version_depends_on_config() -> None:
    assert WalkForwardConfig().version == WalkForwardConfig().version
    assert WalkForwardConfig().version != WalkForwardConfig(refit_days=7).version
