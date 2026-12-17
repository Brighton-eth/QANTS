from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.data.panel import asof_funding, asof_metrics, macro_age
from quant.features import DEFAULT_SET, FeatureSpec, specs_hash
from tests.causalite.test_features_causal import synthetic_panel


def test_ret_matches_definition() -> None:
    p = synthetic_panel(100)
    out = FeatureSpec.of("ret", h=5).compute(p)
    assert list(out.columns) == ["ret_h5"]
    np.testing.assert_allclose(out.iloc[10, 0], np.log(p["close"].iloc[10] / p["close"].iloc[5]))
    assert out.iloc[:5, 0].isna().all()


def test_vol_ewma_constant_vol() -> None:
    """Rendements de volatilité connue : l'EWMA la retrouve."""
    rng = np.random.default_rng(0)
    n = 20_000
    idx = pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC")
    p = pd.DataFrame({"close": 100 * np.exp(np.cumsum(rng.normal(0, 2e-3, n)))}, index=idx)
    v = FeatureSpec.of("vol_ewma", halflife=500).compute(p).iloc[-5000:, 0]
    assert v.mean() == pytest.approx(2e-3, rel=0.1)


def test_hour_fourier_period() -> None:
    idx = pd.date_range("2024-01-01", periods=3, freq="24h", tz="UTC")
    out = FeatureSpec.of("hour_fourier", k=2).compute(pd.DataFrame({"close": 1.0}, index=idx))
    assert out.shape[1] == 4
    np.testing.assert_allclose(out.iloc[0].to_numpy(), out.iloc[2].to_numpy(), atol=1e-12)


def test_basis_and_lead() -> None:
    p = synthetic_panel(300)
    b = FeatureSpec.of("basis", window=50).compute(p)
    np.testing.assert_allclose(b.iloc[:, 0], np.log(p["perp_close"] / p["close"]))
    lr = FeatureSpec.of("lead_ret", h=3).compute(p)
    assert list(lr.columns) == ["lead_ret_h3:lead", "lead_ret_h3:gap"]


def test_spec_validation_and_hash() -> None:
    with pytest.raises(KeyError):
        FeatureSpec.of("nope")
    with pytest.raises(TypeError):
        FeatureSpec.of("ret", window=3)
    a = specs_hash([FeatureSpec.of("ret", h=1)])
    assert a == specs_hash([FeatureSpec.of("ret", h=1)])
    assert a != specs_hash([FeatureSpec.of("ret", h=2)])
    assert len({s.label for s in DEFAULT_SET}) == len(DEFAULT_SET)


def test_missing_column_is_explicit() -> None:
    p = synthetic_panel(100).drop(columns=["perp_close"])
    with pytest.raises(KeyError, match="perp_close"):
        FeatureSpec.of("basis").compute(p)


def test_asof_funding_uses_only_published_rates() -> None:
    f = pd.DataFrame(
        {
            "ts": pd.to_datetime(["2024-01-01 00:00", "2024-01-01 08:00"], utc=True),
            "funding_rate": [1e-4, 3e-4],
        }
    )
    idx = pd.DatetimeIndex(
        pd.to_datetime(["2023-12-31 23:59", "2024-01-01 07:59", "2024-01-01 08:00"], utc=True)
    )
    out = asof_funding(idx, f)
    assert np.isnan(out.iloc[0]) and out.iloc[1] == 1e-4 and out.iloc[2] == 3e-4


def test_macro_age_counts_minutes_since_last_event() -> None:
    ev = pd.DatetimeIndex(pd.to_datetime(["2024-01-01 13:30"], utc=True))
    idx = pd.date_range("2024-01-01 13:29", periods=3, freq="1min", tz="UTC")
    out = macro_age(idx, ev)
    assert np.isnan(out.iloc[0]) and out.iloc[1] == 0 and out.iloc[2] == 1


def test_macro_drift_only_at_window_after_event() -> None:
    idx = pd.date_range("2024-01-01", periods=3000, freq="1min", tz="UTC")
    rng = np.random.default_rng(3)
    p = pd.DataFrame({"close": 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, 3000)))}, index=idx)
    p["macro_age"] = macro_age(idx, pd.DatetimeIndex([idx[2500]]))
    out = FeatureSpec.of("macro_drift", window=30, days=1).compute(p).iloc[:, 0]
    assert out.notna().sum() == 1 and np.isfinite(out.iloc[2530])


def test_asof_metrics_waits_five_minutes() -> None:
    m = pd.DataFrame(
        {
            "ts": pd.to_datetime(["2024-01-01 00:00", "2024-01-01 00:05"], utc=True),
            "ls_accounts": [1.5, 2.0],
            "ls_top_positions": [1.0, 1.1],
            "oi": [1e5, 1.1e5],
            "oi_usd": [1e9, 1.1e9],
            "taker_ratio": [0.9, 1.1],
        }
    )
    idx = pd.DatetimeIndex(
        pd.to_datetime(["2024-01-01 00:04", "2024-01-01 00:05", "2024-01-01 00:09"], utc=True)
    )
    out = asof_metrics(idx, m)["ls_accounts"]
    assert np.isnan(out.iloc[0]) and out.iloc[1] == 1.5 and out.iloc[2] == 1.5


def test_taker_flow_positive_when_buyers_dominate() -> None:
    idx = pd.date_range("2024-01-01", periods=3000, freq="1min", tz="UTC")
    tr = np.where(np.arange(3000) < 2900, 1.0, 1.5) * np.exp(
        np.random.default_rng(4).normal(0, 0.05, 3000)
    )
    out = FeatureSpec.of("taker_flow", window=30, days=1).compute(
        pd.DataFrame({"taker_ratio": tr}, index=idx)
    )
    assert out.iloc[-1, 0] > 2


def test_smart_gap_is_top_minus_crowd() -> None:
    p = synthetic_panel(5000)
    p["ls_top_positions"] = p["ls_accounts"]
    out = FeatureSpec.of("smart_gap", days=1).compute(p).iloc[:, 0].dropna()
    assert len(out) > 0 and np.allclose(out, 0)


def test_oi_price_sign() -> None:
    """Hausse du prix et de l'OI : produit positif ; hausse du prix et OI en baisse : négatif."""
    idx = pd.date_range("2024-01-01", periods=3000, freq="1min", tz="UTC")
    rng = np.random.default_rng(5)
    noise = np.cumsum(rng.normal(0, 1e-3, 3000))
    up = np.r_[np.zeros(2800), np.linspace(0, 0.05, 200)]
    p = pd.DataFrame(
        {"close": 100 * np.exp(noise + up), "oi": 1e5 * np.exp(noise * 0.3 + up)}, index=idx
    )
    assert FeatureSpec.of("oi_price", h=60, days=1).compute(p).iloc[-1, 0] > 0
    p["oi"] = 1e5 * np.exp(noise * 0.3 - up)
    assert FeatureSpec.of("oi_price", h=60, days=1).compute(p).iloc[-1, 0] < 0


def test_hour_drift_finds_daily_pattern() -> None:
    """Hausse régulière entre 10 h et 14 h : le signal est positif à 10 h, pas à 20 h."""
    idx = pd.date_range("2024-01-01", periods=1440 * 20, freq="1min", tz="UTC")
    rng = np.random.default_rng(6)
    step = rng.normal(0, 1e-4, len(idx)) + np.where((idx.hour >= 10) & (idx.hour < 14), 2e-5, 0)
    p = pd.DataFrame({"close": 100 * np.exp(np.cumsum(step))}, index=idx)
    out = FeatureSpec.of("hour_drift", h=240, days=10).compute(p).iloc[:, 0]
    last = idx[-1].normalize()
    assert out[last + pd.Timedelta(hours=10)] > 3
    assert abs(out[last + pd.Timedelta(hours=20)]) < 3
