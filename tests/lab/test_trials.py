from __future__ import annotations

from pathlib import Path

import pytest

from quant.lab import trials


def test_every_run_counts_even_abandoned(tmp_path: Path) -> None:
    """FR-LAB-02 : le N du Sharpe déflaté compte tous les essais."""
    p = tmp_path / "trials.parquet"
    a = trials.start("H-001", {"z": 2}, "d1", p)
    b = trials.start("H-001", {"z": 2.5}, "d1", p)
    c = trials.start("H-002", {"z": 2}, "d1", p)
    trials.finish(a, "done", sharpe_net=1.2, dsr=0.4, n_trades=500, path=p)
    trials.finish(b, "abandoned", path=p)
    assert trials.n_trials(p) == 3
    assert trials.n_trials(p, "H-001") == 2
    cur = trials.current(p).set_index("trial_id")
    assert cur.loc[a, "status"] == "done" and cur.loc[a, "sharpe_net"] == 1.2
    assert cur.loc[b, "status"] == "abandoned" and cur.loc[c, "status"] == "running"


def test_history_is_append_only(tmp_path: Path) -> None:
    p = tmp_path / "trials.parquet"
    a = trials.start("H-001", {}, "d", p)
    before = trials.read(p)
    trials.finish(a, "failed", path=p)
    after = trials.read(p)
    assert len(after) == 2 and after.iloc[:1].equals(before)


def test_finish_unknown_trial(tmp_path: Path) -> None:
    with pytest.raises(KeyError):
        trials.finish("T-x", "done", path=tmp_path / "t.parquet")


def test_config_hash_stable() -> None:
    assert trials.config_hash({"a": 1, "b": 2}) == trials.config_hash({"b": 2, "a": 1})
