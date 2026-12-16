from __future__ import annotations

from pathlib import Path

from quant.data import feature_cache
from quant.features import FeatureSpec
from tests.causalite.test_features_causal import synthetic_panel


def test_cache_hit_and_invalidation(tmp_path: Path) -> None:
    """FR-FEAT-03 : changer un paramètre invalide le cache."""
    p = synthetic_panel(500)
    a = [FeatureSpec.of("ret", h=1)]
    f1, hit1 = feature_cache.load_or_compute(p, a, "X", tmp_path)
    f2, hit2 = feature_cache.load_or_compute(p, a, "X", tmp_path)
    assert (hit1, hit2) == (False, True) and f1.equals(f2)
    _, hit3 = feature_cache.load_or_compute(p, [FeatureSpec.of("ret", h=2)], "X", tmp_path)
    assert not hit3
    _, hit4 = feature_cache.load_or_compute(p.iloc[:-1], a, "X", tmp_path)
    assert not hit4  # données différentes : recalcul
