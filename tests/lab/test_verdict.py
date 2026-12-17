from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant import settings
from quant.data import panel as panel_mod
from quant.lab import ic, journal, trials, verdict
from quant.reports import console


@pytest.fixture
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    hyp = tmp_path / "hyp"
    hyp.mkdir()
    shutil.copy(settings.ROOT / "research/hypotheses/H-002.yaml", hyp / "H-002.yaml")
    monkeypatch.setattr(journal, "HYPOTHESES", hyp)
    monkeypatch.setattr(trials, "TRIALS", tmp_path / "trials.parquet")
    monkeypatch.setattr(settings, "REPORTS", tmp_path / "reports")
    return tmp_path


def test_decide_pending_then_pass_or_reject(lab: Path) -> None:
    h = journal.load("H-002")
    status, checks = verdict.decide(h, None)
    assert status == "en_attente" and all(c.ok is None for c in checks)
    good = {"dsr": 0.97, "n_trades": 450, "sharpe_net": 1.3}
    assert verdict.decide(h, good)[0] == "valide"
    for key, bad in [("dsr", 0.94), ("n_trades", 299), ("sharpe_net", -0.2)]:
        status, checks = verdict.decide(h, {**good, key: bad})
        assert status == "rejete"
        assert [c.ok for c in checks].count(False) == 1


def test_latest_backtest_reads_registry(lab: Path) -> None:
    assert verdict.latest_backtest("H-002") is None
    t1 = trials.start("H-002", {"kind": "ic"}, "x")
    trials.finish(t1, "done")  # essai IC : pas de métriques de backtest
    assert verdict.latest_backtest("H-002") is None
    t2 = trials.start("H-002", {"kind": "backtest"}, "x")
    trials.finish(t2, "done", sharpe_net=0.8, dsr=0.5, n_trades=320)
    bt = verdict.latest_backtest("H-002")
    assert bt is not None and bt["trial_id"] == t2
    assert verdict.build("H-002")["verdict"] == "rejete"
    t3 = trials.start("H-002", {"kind": "backtest"}, "x")
    trials.finish(t3, "done", sharpe_net=0.1, dsr=0.1, n_trades=320)
    assert verdict.latest_backtest("H-002")["trial_id"] == t3  # type: ignore[index]
    assert verdict.latest_backtest("H-002", t2)["trial_id"] == t2  # type: ignore[index]
    assert verdict.latest_backtest("H-002", "inconnu")["trial_id"] == t3  # type: ignore[index]


def _ic_report(
    ics: list[float], ts: list[float], stable: list[float], last_t: float = 3.0
) -> dict[str, object]:
    rows = [
        {"h": h, "ic": i, "n": 10_000, "n_eff": 1.0, "t": t}
        for h, i, t in zip([5, 60], ics, ts, strict=True)
    ]
    last = [{"h": r["h"], "ic": r["ic"], "t": last_t * float(np.sign(r["ic"]))} for r in rows]
    summ = [
        {"h": h, "ic_mean": i, "stable": s} for h, i, s in zip([5, 60], ics, stable, strict=True)
    ]
    return {
        "horizons": [5, 60],
        "features": {"f": {"all": rows, "folds": {"summary": summ, "per_fold": [last]}}},
    }


def test_ic_screen_needs_t_and_stability_on_every_instrument() -> None:
    rep = {
        "instruments": {
            "A": _ic_report([-0.03, -0.02], [-8.0, -4.0], [1.0, 0.6]),
            "B": _ic_report([-0.02, -0.01], [-5.0, -1.5], [1.0, 1.0]),
        }
    }
    s = verdict.ic_screen(rep)
    assert [(x["h"], x["passe"]) for x in s] == [(5, True), (60, False)]
    flip = {"instruments": {**rep["instruments"], "B": _ic_report([0.02, 0.0], [5.0, 0.0], [1, 1])}}
    assert not verdict.ic_screen(flip)[0]["passe"]  # signes opposés entre instruments
    assert verdict.ic_screen(None) == []
    faded = {
        "instruments": {
            **rep["instruments"],
            "B": _ic_report([-0.02, -0.01], [-5.0, -1.5], [1.0, 1.0], last_t=-1.0),
        }
    }
    assert not verdict.ic_screen(faded)[0]["passe"]  # effet éteint sur le pli récent


def test_ic_run_writes_verdict_and_console_page(lab: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(0)
    ix = pd.date_range("2024-03-01", periods=20_000, freq="1min", tz="UTC")
    c = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 1e-3, len(ix)))), index=ix)
    fake = pd.DataFrame({"close": c, "high": c, "low": c, "volume": 1.0})
    monkeypatch.setattr(panel_mod, "build_panel", lambda sym: fake)
    monkeypatch.setattr(ic, "latest_regimes", lambda sym: None)
    ic.run("H-002", ["ret_z:h=30"], ["BTCUSDT"])
    v = json.loads((lab / "reports/lab/H-002/verdict.json").read_text())
    assert v["verdict"] == "en_attente" and v["ic"]["hypothesis_id"] == "H-002"
    assert v["ic_final"] is None and v["n_essais"] == 1
    pages = console.lab_pages(lab / "hyp")
    assert list(pages) == ["H-002"] and pages["H-002"]["fiche"]["titre"]
