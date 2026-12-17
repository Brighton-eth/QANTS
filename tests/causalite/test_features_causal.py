"""T-2.2 · Perturbation du futur appliquée à TOUTE feature enregistrée (NFR-1).

Une nouvelle feature décorée par @feature entre automatiquement dans ce test.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from quant.features import REGISTRY, FeatureSpec

N = 4000
CUTS = (500, 2047, 3998)


def synthetic_panel(n: int = N, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-05 20:00", periods=n, freq="1min", tz="UTC")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, n)))
    lead = 200 * np.exp(np.cumsum(rng.normal(0, 1e-3, n)))
    funding = np.repeat(rng.normal(1e-4, 5e-5, n // 480 + 1), 480)[:n]
    return pd.DataFrame(
        {
            "close": close,
            "high": close * 1.0005,
            "low": close * 0.9995,
            "volume": rng.uniform(1, 5, n),
            "funding_rate": funding,
            "perp_close": close * np.exp(rng.normal(0, 2e-4, n)),
            "lead_close": lead,
            "macro_age": (np.arange(n) % 700).astype("float64"),
            "ls_accounts": np.exp(np.cumsum(rng.normal(0, 1e-3, n))) * 2,
            "oi": 1e9 * np.exp(np.cumsum(rng.normal(0, 1e-3, n))),
            "ls_top_positions": np.exp(np.cumsum(rng.normal(0, 1e-3, n))) * 1.5,
            "taker_ratio": np.exp(rng.normal(0, 0.1, n)),
        },
        index=idx,
    )


def small_params(name: str) -> dict[str, Any]:
    """Fenêtres réduites pour que la série de test contienne des valeurs non vides."""
    out: dict[str, Any] = {}
    for k, v in REGISTRY[name].defaults.items():
        if k == "days":
            out[k] = 2 if name == "hour_drift" else 1  # écart-type : 2 jours au moins
        elif k in ("window", "halflife") and isinstance(v, int):
            out[k] = min(v, 200)
    return out


def perturb_after(panel: pd.DataFrame, t: int, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    p = panel.copy()
    tail = p.iloc[t + 1 :]
    p.iloc[t + 1 :] = tail.to_numpy() * rng.uniform(0.5, 2.0, tail.shape)
    return p


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_feature_ignores_future(name: str) -> None:
    spec = FeatureSpec.of(name, **small_params(name))
    panel = synthetic_panel()
    base = spec.compute(panel)
    assert base.notna().to_numpy().any(), f"{name} : aucune valeur, test sans portée"
    for t in CUTS:
        changed = spec.compute(perturb_after(panel, t)).iloc[: t + 1]
        pd.testing.assert_frame_equal(changed, base.iloc[: t + 1], check_exact=True)
        truncated = spec.compute(panel.iloc[: t + 1])
        pd.testing.assert_frame_equal(truncated, base.iloc[: t + 1], rtol=1e-12)


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_feature_keeps_index(name: str) -> None:
    panel = synthetic_panel(600)
    out = FeatureSpec.of(name, **small_params(name)).compute(panel)
    assert out.index.equals(panel.index)


def test_registry_is_not_empty() -> None:
    assert {"ret", "vol_ewma", "ret_z", "hour_fourier", "funding", "basis", "lead_ret"} <= set(
        REGISTRY
    )
