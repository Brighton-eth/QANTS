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
    # H-027 : écart de funding entre deux plateformes (deux colonnes du même panel)
    sp = []
    for src in (p, q):
        f = src["fund_h"]
        sp.append(engines.venue_spread_state(f.iloc[:, 0], f.iloc[:, 1], 8, 1e-3, 5e-4))
    pd.testing.assert_series_equal(sp[0].iloc[: t + 1], sp[1].iloc[: t + 1])


@pytest.mark.parametrize("t", CUTS)
def test_listing_shorts_causal(t: int) -> None:
    """H-029 : ventes des nouvelles cotations (entrée, stop, retrait de la cote, plafond)."""
    from quant.xs import engines

    p = synthetic()
    after = p["close"].index[1]
    base = engines.listing_shorts(p["close"], after, delay_h=48, hold_h=600, stop_up=0.05)
    assert (base.iloc[: t + 1] != 0).any().any(), "aucune position : test sans objet"
    for q in (perturbed(p, t), truncated(p, t)):
        got = engines.listing_shorts(q["close"], after, delay_h=48, hold_h=600, stop_up=0.05)
        pd.testing.assert_frame_equal(got.iloc[: t + 1], base.iloc[: t + 1])


def _with_positioning(p: dict[str, pd.DataFrame], seed: int = 3) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    q = dict(p)
    shape = p["close"].shape
    q["oi"] = pd.DataFrame(
        np.exp(np.cumsum(rng.normal(0, 0.01, shape), axis=0)), p["close"].index, p["close"].columns
    ).where(p["close"].notna())
    q["oi_usd"] = q["oi"] * p["close"]
    for f in ("ls_accounts", "ls_top_positions", "taker_ratio"):
        q[f] = pd.DataFrame(rng.uniform(0.5, 2.0, shape), p["close"].index, p["close"].columns)
    return q


@pytest.mark.parametrize("t", CUTS)
def test_positioning_features_and_squeeze_risk_causal(t: int) -> None:
    """H-021 : features de positionnement et filtre anti-squeeze."""
    from quant.reports.xs_model import squeeze_risk

    p = _with_positioning(synthetic(n=1200))
    q = perturbed(p, t)
    fp, fq = build_features(p), build_features(q)
    for name in ("oi_chg_24h", "oi_chg_72h", "oi_to_volume", "ls_accounts_z", "taker_ratio_24h"):
        pd.testing.assert_frame_equal(fp[name].iloc[: t + 1], fq[name].iloc[: t + 1])
    pd.testing.assert_frame_equal(squeeze_risk(fp).iloc[: t + 1], squeeze_risk(fq).iloc[: t + 1])


@pytest.mark.parametrize("t", CUTS)
def test_listing_positions_causal(t: int) -> None:
    """H-031 : poids tenus à t n'utilisent que les barres < t ; rendement de t, la barre t."""
    from quant.xs import engines

    p = synthetic()
    after = p["close"].index[1]
    kw = {"delay_h": 48, "hold_h": 600, "stop_up": 0.05, "gross_max": 1.0}
    held, ret = engines.listing_positions(p["close"], p["high"], p["close"], after, **kw)
    assert (held.iloc[: t + 1] != 0).any().any(), "aucune position : test sans objet"
    for q, m in ((perturbed(p, t), t + 2), (truncated(p, t), t + 1)):
        h2, r2 = engines.listing_positions(q["close"], q["high"], q["close"], after, **kw)
        pd.testing.assert_frame_equal(h2.iloc[:m], held.iloc[:m])  # tenu en t+1 : barres <= t
        pd.testing.assert_frame_equal(r2.iloc[: t + 1], ret.iloc[: t + 1])
