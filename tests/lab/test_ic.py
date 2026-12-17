from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from quant import settings
from quant.data import panel as panel_mod
from quant.lab import ic, journal, split, trials
from quant.labels.forward import forward_return


def walk(n: int, seed: int = 0, start: str = "2024-01-01") -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq="1min", tz="UTC")
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 1e-3, n))), index=idx)


def test_forward_return_and_gaps() -> None:
    c = walk(10)
    f = forward_return(c, 2)
    assert f.iloc[0] == pytest.approx(np.log(c.iloc[2] / c.iloc[0]))
    assert f.iloc[-2:].isna().all()
    gappy = c.drop(c.index[3])  # minute 3 manquante
    g = forward_return(gappy, 2)
    assert np.isnan(g.iloc[1]) and np.isnan(g.iloc[2])  # l'horizon traverse le trou
    with pytest.raises(ValueError):
        forward_return(c, 0)


def test_spearman_matches_scipy() -> None:
    rng = np.random.default_rng(1)
    x = pd.Series(rng.normal(size=2000))
    y = pd.Series(x + rng.normal(size=2000))
    y.iloc[:10] = np.nan
    v, n = ic.spearman(x, y)
    ref = spearmanr(x[10:], y[10:]).statistic
    assert n == 1990 and v == pytest.approx(ref, abs=1e-10)


def test_injected_signal_is_found_at_its_horizon() -> None:
    c = walk(60_000)
    rng = np.random.default_rng(2)
    noise = pd.Series(rng.normal(0, 1, len(c)), index=c.index)
    informative = forward_return(c, 5) / 2e-3 + noise  # triche voulue : connaît l'avenir
    rows = {r["h"]: r for r in ic.ic_by_horizon(informative, c)}
    assert rows[5]["ic"] > 0.5 and rows[5]["t"] > 10
    assert rows[240]["ic"] < rows[5]["ic"]
    null = {r["h"]: r for r in ic.ic_by_horizon(noise, c)}
    assert all(abs(r["t"]) < 4 for r in null.values())


def test_regime_known_only_after_the_hour_closes() -> None:
    probs = pd.DataFrame(
        {
            "ts": pd.to_datetime(["2024-01-01 09:00", "2024-01-01 10:00"], utc=True),
            "p_calme": [0.9, 0.0],
            "p_actif": [0.1, 0.1],
            "p_stress": [0.0, 0.9],
        }
    )
    idx = pd.DatetimeIndex(
        pd.to_datetime(["2024-01-01 09:30", "2024-01-01 10:30", "2024-01-01 11:00"], utc=True)
    )
    r = ic.regime_at(probs, idx)
    assert pd.isna(r.iloc[0])  # l'heure 9 h n'est connue qu'à 10 h
    assert r.iloc[1] == "Calme" and r.iloc[2] == "Stress"


def test_ic_by_regime_isolates_the_regime() -> None:
    c = walk(90_000, seed=3)
    rng = np.random.default_rng(4)
    regime = pd.Series(np.where(np.arange(len(c)) % 3 == 0, "Stress", "Calme"), index=c.index)
    fwd = forward_return(c, 15)
    sig = pd.Series(rng.normal(size=len(c)), index=c.index)
    stress = (regime == "Stress").to_numpy()
    sig[stress] = (fwd[stress] / 4e-3).fillna(0) + rng.normal(0, 0.5, stress.sum())
    out = ic.ic_by_regime(sig, c, regime, (15,))
    assert out["Stress"][0]["ic"] > 0.5
    assert abs(out["Calme"][0]["ic"]) < 0.05
    assert out["Actif"][0]["ic"] is None and out["Actif"][0]["n"] == 0


def test_final_block_is_fixed_by_config() -> None:
    p = settings.Period(start="2022-01", end="2026-11")
    assert split.final_block_start(p) == pd.Timestamp("2025-12-07", tz="UTC")
    c = walk(3, start="2025-12-06 23:59")
    assert list(split.research_part(c, p).index) == [c.index[0]]


def test_parse_spec() -> None:
    s = ic.parse_spec("ret_z:h=240,window=1440")
    assert s.label == "ret_z_h240_window1440"
    assert ic.parse_spec("vol_ewma").name == "vol_ewma"
    with pytest.raises(KeyError):
        ic.parse_spec("inconnue")


def test_run_refuses_without_fiche_and_logs_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hyp = tmp_path / "hyp"
    hyp.mkdir()
    shutil.copy(settings.ROOT / "research/hypotheses/H-002.yaml", hyp / "H-002.yaml")
    monkeypatch.setattr(journal, "HYPOTHESES", hyp)
    monkeypatch.setattr(trials, "TRIALS", tmp_path / "trials.parquet")
    monkeypatch.setattr(settings, "REPORTS", tmp_path / "reports")
    with pytest.raises(journal.HypothesisRefused):
        ic.run("H-404", ["vol_ewma"])
    c = walk(20_000, start="2024-03-01")
    fake = pd.DataFrame({"close": c, "high": c, "low": c, "volume": 1.0})
    monkeypatch.setattr(panel_mod, "build_panel", lambda sym: fake)
    monkeypatch.setattr(ic, "latest_regimes", lambda sym: None)
    out = ic.run("H-002", ["ret_z:h=30"], ["BTCUSDT"])
    r = out["instruments"]["BTCUSDT"]
    assert [x["h"] for x in r["features"]["ret_z_h30_window1440"]["all"]] == list(ic.HORIZONS)
    assert trials.current()["status"].tolist() == ["done"]
    saved = json.loads((tmp_path / "reports/lab/H-002/ic.json").read_text())
    assert saved["hypothesis_id"] == "H-002"
    folds = r["features"]["ret_z_h30_window1440"]["folds"]
    assert len(folds["per_fold"]) == len(r["folds"]) == 5
    assert all(0 <= x["stable"] <= 1 for x in folds["summary"] if x["stable"] is not None)


def test_run_accepts_slow_horizons(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hyp = tmp_path / "hyp"
    hyp.mkdir()
    shutil.copy(settings.ROOT / "research/hypotheses/H-002.yaml", hyp / "H-002.yaml")
    monkeypatch.setattr(journal, "HYPOTHESES", hyp)
    monkeypatch.setattr(trials, "TRIALS", tmp_path / "trials.parquet")
    monkeypatch.setattr(settings, "REPORTS", tmp_path / "reports")
    c = walk(40_000, start="2024-03-01")
    fake = pd.DataFrame({"close": c, "high": c, "low": c, "volume": 1.0})
    monkeypatch.setattr(panel_mod, "build_panel", lambda sym: fake)
    monkeypatch.setattr(ic, "latest_regimes", lambda sym: None)
    out = ic.run("H-002", ["ret_z:h=30"], ["BTCUSDT"], (240, 1440))
    r = out["instruments"]["BTCUSDT"]["features"]["ret_z_h30_window1440"]
    assert [x["h"] for x in r["all"]] == [240, 1440]
