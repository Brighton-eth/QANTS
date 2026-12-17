from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant import settings
from quant.backtest import market
from quant.backtest.costs import CostModel
from quant.data import panel as panel_mod
from quant.lab import backtest, ic, journal, trials


def test_extreme_rule_entries_exits_and_blocking() -> None:
    idx = pd.date_range("2024-01-01", periods=10, freq="1min", tz="UTC")
    z = pd.Series([0, 3, 2.5, 1, 0.5, -0.2, 0, -3, -1, -1], index=idx, dtype=float)
    t = backtest.extreme_rule(z, 2.0, hold=3)
    # entrée courte à 1, tenue 3 barres ; entrée longue à 7
    assert t.tolist() == [0, -1, -1, -1, 0, 0, 0, 1, 1, 1]
    long_hold = backtest.extreme_rule(z, 2.0, hold=10)
    assert long_hold.tolist()[:7] == [0, -1, -1, -1, -1, 0, 0]  # sortie : signal passé sous 0
    short_hold = backtest.extreme_rule(z, 2.0, hold=2)
    assert short_hold.tolist()[:5] == [0, -1, -1, 0, 0]
    trend = backtest.extreme_rule(z, 2.0, hold=3, direction="tendance")
    assert trend.iloc[1] == 1
    blocked = pd.Series(False, index=idx)
    blocked.iloc[1] = True
    assert backtest.extreme_rule(z, 2.0, 3, blocked=blocked).iloc[1] == 0
    # causalité : changer le futur ne change pas les positions passées
    z2 = z.copy()
    z2.iloc[6:] = 5.0
    assert backtest.extreme_rule(z2, 2.0, 3).iloc[:6].tolist() == t.iloc[:6].tolist()


def _fake(n_days: int, seed: int, revert: bool) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_days * 1440
    e = rng.normal(0, 2e-3, n)
    r = e - 0.6 * np.r_[0, e[:-1]] if revert else e  # retour à la moyenne injecté
    c = 100 * np.exp(np.cumsum(r))
    idx = pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC")
    o = np.r_[100.0, c[:-1]]
    return pd.DataFrame(
        {"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c, "volume": 1.0},
        index=idx,
    )


@pytest.fixture
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    hyp = tmp_path / "hyp"
    hyp.mkdir()
    shutil.copy(settings.ROOT / "research/hypotheses/H-002.yaml", hyp / "H-002.yaml")
    monkeypatch.setattr(journal, "HYPOTHESES", hyp)
    monkeypatch.setattr(trials, "TRIALS", tmp_path / "trials.parquet")
    monkeypatch.setattr(settings, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(ic, "latest_regimes", lambda sym: None)
    return tmp_path


def _wire(monkeypatch: pytest.MonkeyPatch, bars: pd.DataFrame, cost: CostModel) -> None:
    monkeypatch.setattr(panel_mod, "build_panel", lambda sym: bars.drop(columns="open"))
    monkeypatch.setattr(
        market, "load", lambda sym, venue: market.Market(sym, venue, bars, cost, None)
    )


def test_injected_edge_passes_noise_fails(lab: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    free = CostModel("binance_spot", 0.0, 0.0, 0.0, 0.0, funding=False)
    _wire(monkeypatch, _fake(60, 1, revert=True), free)
    good = backtest.run("H-002", "ret_z:h=1,window=240", 2.0, 2, symbols=["BTCUSDT"])
    assert good["oos"]["sharpe_net"] > 3 and good["oos"]["dsr"] > 0.95
    assert good["oos"]["n_trades"] > 300 and len(good["folds"]) == 5
    v = json.loads((lab / "reports/lab/H-002/verdict.json").read_text())
    assert v["backtest"]["trial_id"] == good["trial_id"] and v["verdict"] == "valide"

    spot = CostModel("binance_spot", 10.0, 10.0, 0.5, 1.0, funding=False)
    _wire(monkeypatch, _fake(60, 2, revert=False), spot)
    bad = backtest.run("H-002", "ret_z:h=1,window=240", 2.0, 2, symbols=["BTCUSDT"])
    assert bad["oos"]["sharpe_net"] < 0 and bad["oos"]["dsr"] < 0.5  # critère EPIC-3
    assert bad["oos"]["n_essais"] == 2
    v = json.loads((lab / "reports/lab/H-002/verdict.json").read_text())
    assert v["verdict"] == "rejete"
    assert trials.current()["status"].tolist() == ["done", "done"]


def test_hours_filter_blocks_entries(lab: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from quant.cli import _hours

    assert _hours("0-2,22") == [0, 1, 2, 22] and _hours(None) is None
    free = CostModel("binance_spot", 0.0, 0.0, 0.0, 0.0, funding=False)
    _wire(monkeypatch, _fake(20, 1, revert=True), free)
    every = backtest.run("H-002", "ret_z:h=1,window=240", 2.0, 2, symbols=["BTCUSDT"])
    night = backtest.run("H-002", "ret_z:h=1,window=240", 2.0, 2, symbols=["BTCUSDT"], hours=[3])
    assert night["config"]["heures_utc"] == [3]
    ratio = night["instruments"]["BTCUSDT"]["trades"] / every["instruments"]["BTCUSDT"]["trades"]
    assert 0.02 < ratio < 0.07  # une heure sur 24


def test_pick_column() -> None:
    f = pd.DataFrame({"rate": [0.1, 0.2], "z": [1.0, 2.0]})
    assert backtest.pick(f, None).name == "rate"
    assert backtest.pick(f, "z").tolist() == [1.0, 2.0]
    g = f.add_prefix("funding_days30:")
    assert backtest.pick(g, "z").name == "funding_days30:z"
    with pytest.raises(KeyError, match="colonnes"):
        backtest.pick(f, "absente")


def test_extreme_rule_side() -> None:
    sig = pd.Series([0.0, 3.0, 0.0, -3.0, 0.0, 3.0])
    both = backtest.extreme_rule(sig, 2.0, 5)
    assert both.tolist() == [0, -1, 0, 1, 0, -1]
    assert backtest.extreme_rule(sig, 2.0, 5, side="long").tolist() == [0, 0, 0, 1, 0, 0]
    assert backtest.extreme_rule(sig, 2.0, 5, side="court").tolist() == [0, -1, 0, 0, 0, -1]


def test_limit_orders_use_maker_cost(lab: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cost = CostModel("binance_um", 2.0, 5.0, 0.5, 1.0, funding=False)
    _wire(monkeypatch, _fake(30, 4, revert=True), cost)
    mkt = backtest.run("H-002", "ret_z:h=1,window=240", 2.0, 2, symbols=["BTCUSDT"])
    lim = backtest.run(
        "H-002", "ret_z:h=1,window=240", 2.0, 2, symbols=["BTCUSDT"], orders="limite"
    )
    m, li = mkt["instruments"]["BTCUSDT"], lim["instruments"]["BTCUSDT"]
    assert m["cout_aller_retour_pb"] == 13.0 and li["cout_aller_retour_pb"] == 4.0
    assert lim["config"]["ordres"] == "limite"
    assert 0 < li["trades"] <= li["signaux"]  # des signaux ne sont jamais remplis
