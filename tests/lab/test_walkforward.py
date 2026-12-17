from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant import settings
from quant.data import panel as panel_mod
from quant.lab import final, ic, journal, split, trials, walkforward

BOUNDARY = pd.Timestamp("2025-12-07", tz="UTC")


def idx(n: int = 10_000, start: str = "2024-01-01") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="1min", tz="UTC")


def test_folds_walk_forward_purge_and_embargo() -> None:
    ix = idx()
    h, emb = pd.Timedelta("60min"), pd.Timedelta("30min")
    fl = list(walkforward.folds(ix, 4, h, emb, boundary=BOUNDARY))
    assert [f.k for f in fl] == [1, 2, 3, 4]
    tests = np.vstack([f.test for f in fl])
    assert (tests.sum(axis=0) <= 1).all()  # blocs de test disjoints
    assert tests.any(axis=0)[-1]  # le dernier pli va jusqu'à la fin
    for f in fl:
        tr = ix[f.train]
        assert len(tr) and tr.max() < f.test_start  # apprentissage strictement avant
        assert (tr + h + emb < f.test_start).all()  # aucune étiquette ne touche le test
        # tout ce qui est purgé est dans la marge horizon + embargo
        purged = ix[(ix < f.test_start) & ~f.train]
        assert (purged + h + emb >= f.test_start).all()
        assert len(purged) == int((h + emb) / pd.Timedelta("1min"))
    assert fl[1].n_train > fl[0].n_train  # fenêtre croissante


def test_folds_label_end_purges_long_labels() -> None:
    ix = idx(5_000)
    ends = pd.Series(ix + pd.Timedelta("5min"), index=ix)
    ends.iloc[100] = ix[-1]  # une étiquette triple barrière qui court jusqu'à la fin
    fl = list(walkforward.folds(ix, 3, embargo="0min", label_end=ends, boundary=BOUNDARY))
    assert all(not f.train[100] for f in fl)
    assert fl[0].train[99]


def test_folds_refuse_final_block() -> None:
    ix = pd.date_range("2025-12-06", periods=3000, freq="1min", tz="UTC")
    with pytest.raises(walkforward.FinalBlockLeak):
        list(walkforward.folds(ix, 2, boundary=BOUNDARY))
    assert split.final_block_start() == BOUNDARY


@pytest.fixture
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    hyp = tmp_path / "hyp"
    hyp.mkdir()
    shutil.copy(settings.ROOT / "research/hypotheses/H-002.yaml", hyp / "H-002.yaml")
    monkeypatch.setattr(journal, "HYPOTHESES", hyp)
    monkeypatch.setattr(trials, "TRIALS", tmp_path / "trials.parquet")
    monkeypatch.setattr(settings, "REPORTS", tmp_path / "reports")
    rng = np.random.default_rng(0)
    ix = pd.date_range("2025-10-01", "2026-01-31", freq="5min", tz="UTC")
    c = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 1e-3, len(ix)))), index=ix)
    fake = pd.DataFrame({"close": c, "high": c, "low": c, "volume": 1.0})
    monkeypatch.setattr(panel_mod, "build_panel", lambda sym: fake)
    monkeypatch.setattr(ic, "latest_regimes", lambda sym: None)
    return tmp_path


def test_final_block_needs_confirm_and_reads_once(lab: Path) -> None:
    with pytest.raises(final.FinalBlockLocked):
        ic.run_final("H-002", ["ret_z:h=30"], ["BTCUSDT"], confirm=False)
    assert trials.n_trials() == 0  # refus sans confirmation : rien d'ouvert
    out = ic.run_final("H-002", ["ret_z:h=30"], ["BTCUSDT"], confirm=True)
    r = out["instruments"]["BTCUSDT"]
    assert pd.Timestamp(r["period"][0]) >= BOUNDARY  # seulement le bloc final
    assert (lab / "reports/lab/H-002/ic_final.json").exists()
    with pytest.raises(final.FinalBlockLocked, match="une seule lecture"):
        ic.run_final("H-002", ["ret_z:h=30"], ["BTCUSDT"], confirm=True)
    # un autre signal a droit à sa propre lecture, journalisée elle aussi
    ic.run_final("H-002", ["ret_z:h=60"], ["BTCUSDT"], confirm=True)
    opened = final.openings("H-002")
    assert len(opened) == 2 and {o["status"] for o in opened} == {"done"}


def test_final_failed_reading_still_counts(lab: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(sym: str) -> pd.DataFrame:
        raise RuntimeError("disque")

    monkeypatch.setattr(panel_mod, "build_panel", boom)
    with pytest.raises(RuntimeError):
        ic.run_final("H-002", ["ret_z:h=30"], None, confirm=True)
    assert final.openings("H-002")[0]["status"] == "failed"
    with pytest.raises(final.FinalBlockLocked):
        ic.run_final("H-002", ["ret_z:h=30"], None, confirm=True)


def test_research_ic_never_reads_final_block(lab: Path) -> None:
    out = ic.run("H-002", ["ret_z:h=30"], ["BTCUSDT"])
    r = out["instruments"]["BTCUSDT"]
    assert pd.Timestamp(r["period"][1]) < BOUNDARY
    assert pd.Timestamp(r["folds"][-1]["test_end"]) < BOUNDARY
