"""Perturbation du futur sur le panel (FR-FEAT-04) : univers, features, rangs, funding."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.xs.features import asof_funding, build_features, xs_rank
from quant.xs.universe import eligible
from tests.xs.helpers import synthetic

CUTS = (400, 899, 1100)


def perturbed(p: dict[str, pd.DataFrame], t: int) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(t)
    out = {}
    for k, v in p.items():
        w = v.copy()
        w.iloc[t + 1 :] = w.iloc[t + 1 :].to_numpy() * rng.uniform(0.5, 2.0, w.iloc[t + 1 :].shape)
        out[k] = w
    return out


def truncated(p: dict[str, pd.DataFrame], t: int) -> dict[str, pd.DataFrame]:
    return {k: v.iloc[: t + 1] for k, v in p.items()}


def _mask(p: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return eligible(p["close"], p["quote_volume"], top=5, min_history_h=100, liquidity_window_h=50)


@pytest.mark.parametrize("t", CUTS)
def test_universe_causal(t: int) -> None:
    p = synthetic()
    base = _mask(p).iloc[: t + 1]
    pd.testing.assert_frame_equal(_mask(perturbed(p, t)).iloc[: t + 1], base)
    pd.testing.assert_frame_equal(_mask(truncated(p, t)), base)


FEATURES = sorted(build_features(synthetic(n=50)))


@pytest.mark.parametrize("t", CUTS)
@pytest.mark.parametrize("name", FEATURES)
def test_every_xs_feature_causal(name: str, t: int) -> None:
    p = synthetic()
    base = build_features(p)[name].iloc[: t + 1]
    assert base.notna().any().any(), f"{name} vide : test sans objet"
    for q in (perturbed(p, t), truncated(p, t)):
        got = build_features(q)[name].iloc[: t + 1]
        pd.testing.assert_frame_equal(got, base, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("t", CUTS)
def test_xs_rank_causal(t: int) -> None:
    p = synthetic()
    f = build_features(p)["ret_24h"]
    base = xs_rank(f, _mask(p)).iloc[: t + 1]
    q = perturbed(p, t)
    got = xs_rank(build_features(q)["ret_24h"], _mask(q)).iloc[: t + 1]
    pd.testing.assert_frame_equal(got, base)


def test_asof_funding_never_uses_next_payment() -> None:
    idx = pd.date_range("2024-01-01", periods=10, freq="1h", tz="UTC")
    f = pd.DataFrame(
        {
            "ts": pd.to_datetime(["2024-01-01 00:00", "2024-01-01 08:00"], utc=True),
            "funding_rate": [0.1, 0.2],
        }
    )
    out = asof_funding(idx, {"A": f})["A"]
    assert (out.iloc[:8] == 0.1).all() and out.iloc[8] == 0.2


@pytest.mark.parametrize("t", CUTS)
def test_engine_signals_causal(t: int) -> None:
    """H-018/H-019 : scores de tendance, volatilité, poids et état du carry."""
    from quant.xs import engines

    p = synthetic(n=50)
    q = perturbed(p, t)
    for src in (p, q):
        src["fund_h"] = src["close"].pct_change(fill_method=None) * 1e-3
    out = []
    for src in (p, q):
        m = _mask(src)
        s = engines.trend_scores(src["close"], m)
        w = engines.trend_weights(s, engines.realized_vol(src["close"]))
        st = engines.carry_state(src["fund_h"], 2e-6, 1e-6)
        out.append((s.iloc[: t + 1], w.iloc[: t + 1], st.iloc[: t + 1]))
    for a, b in zip(out[0], out[1], strict=True):
        pd.testing.assert_frame_equal(a, b)
