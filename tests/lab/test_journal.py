from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from quant.lab import journal


def test_repository_fiches_are_valid() -> None:
    fiches = journal.load_all()
    assert {"H-001", "H-002", "H-003"} <= set(fiches)
    assert all(not isinstance(h, str) for h in fiches.values()), fiches


def test_test_without_fiche_is_refused(tmp_path: Path) -> None:
    """FR-LAB-01."""
    with pytest.raises(journal.HypothesisRefused, match="aucune fiche"):
        journal.require_testable("H-999", tmp_path)


def _write(tmp_path: Path, **override: object) -> None:
    base = yaml.safe_load(journal.path_for("H-001").read_text())
    base.update(override)
    journal.path_for(str(base["id"]), tmp_path).write_text(yaml.safe_dump(base))


@pytest.mark.parametrize(
    "override",
    [
        {"critere_succes": {"dsr_min": 0.9, "trades_min": 300, "sharpe_net_min": 1}},
        {"critere_succes": {"dsr_min": 0.95, "trades_min": 100, "sharpe_net_min": 1}},
        {"etiquette": {"type": "triple_barriere", "horizon_min": 60}},
        {"features": []},
        {"champ_inconnu": 1},
    ],
)
def test_invalid_fiche_refused(tmp_path: Path, override: dict[str, object]) -> None:
    _write(tmp_path, **override)
    with pytest.raises(journal.HypothesisRefused, match="invalide"):
        journal.require_testable("H-001", tmp_path)


def test_abandoned_refused(tmp_path: Path) -> None:
    _write(tmp_path, statut="abandonnee")
    with pytest.raises(journal.HypothesisRefused, match="abandonnée"):
        journal.require_testable("H-001", tmp_path)


def test_id_must_match_filename(tmp_path: Path) -> None:
    _write(tmp_path)
    (tmp_path / "H-001.yaml").rename(tmp_path / "H-005.yaml")
    with pytest.raises(journal.HypothesisRefused, match="l'id"):
        journal.load("H-005", tmp_path)
