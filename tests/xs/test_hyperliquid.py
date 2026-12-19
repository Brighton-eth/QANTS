from typing import Any

import numpy as np
import pandas as pd

from quant.data import xs_hyperliquid as hl
from quant.xs import engines


def _fake_post(times: list[int]) -> hl.Post:
    def post(body: dict[str, Any]) -> list[dict[str, Any]]:
        sel = [t for t in times if body["startTime"] <= t <= body["endTime"]][: hl.PAGE]
        return [{"coin": "BTC", "fundingRate": "0.0001", "premium": "0", "time": t} for t in sel]

    return post


def test_pagination_collects_every_settlement() -> None:
    times = [1_000 + 3_600_000 * i for i in range(1_234)]
    df = hl.funding_history("BTC", 0, times[-1] + 1, _fake_post(times))
    assert len(df) == 1_234 and df["ts"].is_monotonic_increasing
    assert df["funding_rate"].iloc[0] == 1e-4


def test_spread_state_enters_exits_and_flips() -> None:
    idx = pd.date_range("2024-01-01", periods=60, freq="1h", tz="UTC")
    a = pd.Series(0.0, index=idx)
    b = pd.Series(0.0, index=idx)
    a.iloc[10:30] = 2e-5  # A paie ~17,5 %/an de plus : court A
    b.iloc[40:] = 3e-5  # puis B paie plus : court B
    st = engines.venue_spread_state(a, b, window_h=4, enter_ann=0.10, exit_ann=0.03)
    assert st.iloc[5] == 0 and st.iloc[15] == 1
    assert st.iloc[35] == 0
    assert st.iloc[50] == -1
    assert set(np.unique(st)) <= {-1.0, 0.0, 1.0}
