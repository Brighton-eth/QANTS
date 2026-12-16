"""Registre des features causales (FR-FEAT-01, NFR-1).

Une feature est une fonction pure ``f(panel, **params) -> DataFrame`` : même index que le
panel, une ou plusieurs colonnes. Elle n'utilise que des données d'horodatage <= t :
pas de ``shift`` négatif, pas de fenêtre centrée, ``ewm(adjust=False)``.

Toute fonction décorée par ``@feature`` est automatiquement soumise au test de
perturbation du futur de tests/causalite (T-2.2).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

FeatureFn = Callable[..., pd.DataFrame]


@dataclass(frozen=True)
class FeatureDef:
    name: str
    fn: FeatureFn
    needs: tuple[str, ...]  # colonnes du panel requises
    defaults: dict[str, Any] = field(default_factory=dict)


REGISTRY: dict[str, FeatureDef] = {}


def feature(
    name: str, needs: tuple[str, ...] = ("close",), **defaults: Any
) -> Callable[[FeatureFn], FeatureFn]:
    def deco(fn: FeatureFn) -> FeatureFn:
        if name in REGISTRY:
            raise ValueError(f"feature déjà enregistrée : {name}")
        REGISTRY[name] = FeatureDef(name, fn, needs, dict(defaults))
        return fn

    return deco


@dataclass(frozen=True)
class FeatureSpec:
    """Une feature et ses paramètres ; le hash identifie la définition (FR-FEAT-03)."""

    name: str
    params: tuple[tuple[str, Any], ...] = ()

    @classmethod
    def of(cls, name: str, **params: Any) -> FeatureSpec:
        if name not in REGISTRY:
            raise KeyError(f"feature inconnue : {name}")
        merged = {**REGISTRY[name].defaults, **params}
        unknown = set(params) - set(REGISTRY[name].defaults)
        if unknown:
            raise TypeError(f"{name} : paramètres inconnus {sorted(unknown)}")
        return cls(name, tuple(sorted(merged.items())))

    @property
    def label(self) -> str:
        args = "_".join(f"{k}{v}" for k, v in self.params)
        return f"{self.name}_{args}" if args else self.name

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "params": dict(self.params)}

    def compute(self, panel: pd.DataFrame) -> pd.DataFrame:
        d = REGISTRY[self.name]
        missing = [c for c in d.needs if c not in panel.columns]
        if missing:
            raise KeyError(f"{self.label} : colonnes absentes du panel {missing}")
        out = d.fn(panel, **dict(self.params))
        out.columns = [f"{self.label}:{c}" if c else self.label for c in out.columns]
        return out


def specs_hash(specs: list[FeatureSpec]) -> str:
    payload = json.dumps([s.to_dict() for s in specs], sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def compute_all(panel: pd.DataFrame, specs: list[FeatureSpec]) -> pd.DataFrame:
    return pd.concat([s.compute(panel) for s in specs], axis=1)
