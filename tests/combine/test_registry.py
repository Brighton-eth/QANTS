"""T-6.1 : registre des signaux (FR-COMB-01)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from quant.combine import registry


def _write(tmp: Path) -> Path:
    base = {
        "hypothesis_id": "H-006",
        "feature": "crowd",
        "sign": -1,
        "instruments": ["BTCUSDT"],
        "date": "2026-12-17",
        "trial_id": "T-1",
        "sharpe_net": 1.5,
        "dsr": 0.75,
    }
    p = tmp / "signals.yaml"
    p.write_text(
        yaml.safe_dump(
            {
                "signals": [
                    {**base, "id": "S-1", "statut": "promu"},
                    {**base, "id": "S-2", "statut": "candidat"},
                    {**base, "id": "S-3", "statut": "retire"},
                ]
            }
        )
    )
    return p


def test_only_promoted_by_default(tmp_path: Path) -> None:
    reg = registry.load(_write(tmp_path))
    assert [s.id for s in registry.eligible(reg)] == ["S-1"]
    with pytest.raises(registry.NotPromoted):
        registry.eligible(reg, ["S-1", "S-2"])


def test_candidates_only_when_allowed(tmp_path: Path) -> None:
    reg = registry.load(_write(tmp_path))
    ids = [s.id for s in registry.eligible(reg, allow_candidates=True)]
    assert ids == ["S-1", "S-2"]
    with pytest.raises(registry.NotPromoted):
        registry.eligible(reg, ["S-3"], allow_candidates=True)
    with pytest.raises(KeyError):
        registry.eligible(reg, ["S-9"])


def test_missing_file_is_empty(tmp_path: Path) -> None:
    assert registry.load(tmp_path / "absent.yaml").signals == []
