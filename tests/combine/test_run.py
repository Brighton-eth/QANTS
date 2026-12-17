"""T-6.1 : signaux du modèle combiné, orientés et standardisés sans lire le futur."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant.combine import registry
from quant.combine import run as crun


def _entry(sid: str, sign: int, instruments: list[str]) -> registry.SignalEntry:
    return registry.SignalEntry(
        id=sid,
        hypothesis_id="H-002",
        feature="ret:h=5",
        sign=sign,  # type: ignore[arg-type]
        instruments=instruments,
        statut="candidat",
        date="2026-12-17",
        trial_id="T-1",
        sharpe_net=0.5,
        dsr=0.1,
    )


def test_signal_frame_orients_filters_and_is_causal() -> None:
    n = 20000
    rng = np.random.default_rng(0)
    idx = pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC")
    p = pd.DataFrame({"close": 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, n)))}, index=idx)
    ents = [_entry("S-a", 1, ["BTCUSDT"]), _entry("S-b", -1, ["BTCUSDT"]), _entry("S-c", 1, ["X"])]
    f = crun.signal_frame(p, "BTCUSDT", ents)
    assert list(f.columns) == ["S-a", "S-b"]
    m = f.notna().all(axis=1)
    assert np.allclose(f.loc[m, "S-a"], -f.loc[m, "S-b"])
    cut = 15000
    q = p.copy()
    q.iloc[cut + 1 :] *= 1.5
    g = crun.signal_frame(q, "BTCUSDT", ents)
    pd.testing.assert_frame_equal(f.iloc[: cut + 1], g.iloc[: cut + 1])
