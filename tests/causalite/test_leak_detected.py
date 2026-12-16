"""Le test de perturbation doit attraper une fuite volontaire (contrôle du contrôle)."""

from __future__ import annotations

import pandas as pd
import pytest

from quant.features import registry
from tests.causalite.test_features_causal import CUTS, perturb_after, synthetic_panel


@pytest.mark.parametrize("leak", ["shift", "center"])
def test_leaky_feature_is_caught(leak: str) -> None:
    def fn(p: pd.DataFrame) -> pd.DataFrame:
        c = p["close"]
        s = c.shift(-1) if leak == "shift" else c.rolling(5, center=True).mean()
        return s.to_frame("")

    d = registry.FeatureDef(f"leak_{leak}", fn, ("close",))
    registry.REGISTRY[d.name] = d
    try:
        spec = registry.FeatureSpec.of(d.name)
        panel = synthetic_panel()
        base = spec.compute(panel)
        with pytest.raises(AssertionError):
            changed = spec.compute(perturb_after(panel, CUTS[0])).iloc[: CUTS[0] + 1]
            pd.testing.assert_frame_equal(changed, base.iloc[: CUTS[0] + 1], check_exact=True)
    finally:
        del registry.REGISTRY[d.name]
