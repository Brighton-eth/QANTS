"""Journal des hypothèses (FR-LAB-01) : une fiche YAML par hypothèse, écrite AVANT le test.

research/hypotheses/H-xxx.yaml ; un test sans fiche valide est refusé.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from quant import settings

HYPOTHESES = settings.ROOT / "research" / "hypotheses"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Etiquette(_Strict):
    type: Literal["triple_barriere", "rendement_vol"]
    horizon_min: int = Field(ge=1, le=1440)
    k_sigma: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _k(self) -> Etiquette:
        if self.type == "triple_barriere" and self.k_sigma is None:
            raise ValueError("k_sigma requis pour la triple barrière")
        return self


class CritereSucces(_Strict):
    dsr_min: float = Field(ge=0.95, le=1)  # FR-LAB-07 : jamais moins exigeant que 0,95
    trades_min: int = Field(ge=300)
    sharpe_net_min: float = Field(gt=0)


class Hypothesis(_Strict):
    id: str = Field(pattern=r"^H-\d{3}$")
    titre: str = Field(min_length=5)
    intuition: str = Field(min_length=20)
    famille: str
    instruments: list[str] = Field(min_length=1)
    features: list[str] = Field(min_length=1)
    etiquette: Etiquette
    parametres: dict[str, Any] = Field(default_factory=dict)
    critere_succes: CritereSucces
    auteur: str
    cree_le: dt.date
    statut: Literal["brouillon", "validee", "abandonnee"] = "brouillon"


class HypothesisRefused(RuntimeError):
    """Test refusé : fiche absente ou invalide."""


def path_for(hid: str, folder: Path | None = None) -> Path:
    return (folder or HYPOTHESES) / f"{hid}.yaml"


def load(hid: str, folder: Path | None = None) -> Hypothesis:
    p = path_for(hid, folder)
    if not p.exists():
        raise HypothesisRefused(f"{hid} : aucune fiche {p.name}. Écrire la fiche avant le test.")
    try:
        h = Hypothesis.model_validate(yaml.safe_load(p.read_text(encoding="utf-8")))
    except ValidationError as e:
        raise HypothesisRefused(f"{hid} : fiche invalide\n{e}") from e
    if h.id != hid:
        raise HypothesisRefused(f"{p.name} : l'id de la fiche est {h.id}")
    return h


def require_testable(hid: str, folder: Path | None = None) -> Hypothesis:
    """Fiche valide et non abandonnée, sinon refus (FR-LAB-01)."""
    h = load(hid, folder)
    if h.statut == "abandonnee":
        raise HypothesisRefused(f"{hid} : hypothèse abandonnée")
    return h


def load_all(folder: Path | None = None) -> dict[str, Hypothesis | str]:
    """Toutes les fiches : objet si valide, message d'erreur sinon."""
    out: dict[str, Hypothesis | str] = {}
    for p in sorted((folder or HYPOTHESES).glob("H-*.yaml")):
        try:
            out[p.stem] = load(p.stem, folder)
        except HypothesisRefused as e:
            out[p.stem] = str(e)
    return out
