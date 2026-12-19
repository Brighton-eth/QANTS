import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant.data import fx_daily
from quant.xs import engines


def _console(tmp_path: Path) -> Path:
    daily = {
        "t": ["2024-01-05", "2024-01-08", "2024-01-09"],  # vendredi, lundi, mardi
        "c": [1.10, 1.12, 1.11],
    }
    prices = {p: {"daily": daily} for p in fx_daily.PAIRS}
    path = tmp_path / "console_data.json"
    path.write_text(json.dumps({"prices": prices}))
    return path


def test_weekends_carry_last_close(tmp_path: Path) -> None:
    c = fx_daily.closes(_console(tmp_path))
    assert list(c.columns) == list(fx_daily.PAIRS)
    assert len(c) == 5 and str(c.index.tz) == "UTC"
    assert c.loc["2024-01-06", "EURUSD"] == 1.10  # samedi = clôture du vendredi
    assert c["EURUSD"].pct_change().loc["2024-01-07"] == 0.0


def test_realized_vol_daily_annualization() -> None:
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.01, 400)
    close = pd.DataFrame({"a": 100 * np.cumprod(1 + r)})
    v = engines.realized_vol(close, 200, periods_per_year=365).iloc[-1, 0]
    assert abs(v - 0.01 * np.sqrt(365)) < 0.03
