"""Registre des signaux (FR-COMB-01) : research/signals.yaml.

Seul un signal ``promu`` (verdict valide de sa fiche) entre dans la combinaison. Le statut
``candidat`` n'existe que si la règle de promotion l'autorise explicitement
(``allow_candidates``) ; il est alors signalé dans tous les rapports.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict

from quant import settings

SIGNALS = settings.ROOT / "research" / "signals.yaml"
Status = Literal["promu", "candidat", "retire"]


class SignalEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    hypothesis_id: str
    feature: str  # spec, ex. crowd ou lead_ret:h=60
    column: str | None = None
    sign: Literal[-1, 1]  # +1 : suivre le signal ; -1 : aller contre (retour à la moyenne)
    instruments: list[str]
    version: int = 1
    statut: Status
    date: str  # date de promotion ou d'inscription
    trial_id: str  # essai de référence au registre
    sharpe_net: float
    dsr: float


class SignalRegistry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    signals: list[SignalEntry]


class NotPromoted(Exception):
    """Un signal non promu ne peut pas entrer dans la combinaison."""


def load(path: Path | None = None) -> SignalRegistry:
    p = path or SIGNALS
    if not p.exists():
        return SignalRegistry(signals=[])
    return SignalRegistry.model_validate(yaml.safe_load(p.read_text(encoding="utf-8")))


def eligible(
    reg: SignalRegistry, ids: list[str] | None = None, *, allow_candidates: bool = False
) -> list[SignalEntry]:
    """Signaux admis dans la combinaison ; refuse tout signal non promu demandé."""
    ok = {"promu", "candidat"} if allow_candidates else {"promu"}
    chosen = [s for s in reg.signals if ids is None or s.id in ids]
    if ids is not None:
        missing = set(ids) - {s.id for s in chosen}
        if missing:
            raise KeyError(f"signaux absents du registre : {sorted(missing)}")
    refused = [s.id for s in chosen if s.statut not in ok]
    if refused and ids is not None:
        raise NotPromoted(f"signaux non admis dans la combinaison : {refused}")
    return [s for s in chosen if s.statut in ok]
