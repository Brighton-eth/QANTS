"""Bloc final verrouillé (FR-LAB-05, règle 6 de CLAUDE.md).

Le bloc final (20 % les plus récents) ne se lit qu'une fois par signal, par une commande
explicite. L'ouverture est inscrite au registre des essais AVANT toute lecture ; une
seconde ouverture du même signal (même hypothèse, même configuration) est refusée,
même si la première a échoué.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from quant.lab import journal, split, trials

KIND = "final"


class FinalBlockLocked(RuntimeError):
    """Lecture du bloc final refusée."""


def signal_key(config: dict[str, Any]) -> str:
    """Empreinte du signal : sa configuration sans les champs de contexte."""
    core = {k: v for k, v in config.items() if k not in {"kind", "symbol"}}
    return trials.config_hash(core)


def openings(hypothesis_id: str) -> list[dict[str, Any]]:
    """Ouvertures déjà inscrites pour une hypothèse (toutes, échecs compris)."""
    cur = trials.current()
    out = []
    for row in cur[cur["hypothesis_id"] == hypothesis_id].to_dict("records"):
        cfg = json.loads(str(row["config_json"]) or "{}")
        if cfg.get("kind") == KIND:
            out.append({"trial_id": row["trial_id"], "status": row["status"], **cfg})
    return out


def unlock(hypothesis_id: str, config: dict[str, Any], *, confirm: bool) -> str:
    """Inscrit l'ouverture du bloc final et retourne l'identifiant d'essai.

    ``confirm`` doit venir d'une demande explicite de l'utilisateur (option --confirm).
    """
    if not confirm:
        raise FinalBlockLocked("bloc final verrouillé : relancer avec --confirm")
    hyp = journal.require_testable(hypothesis_id)
    key = signal_key(config)
    for o in openings(hyp.id):
        if o.get("signal_key") == key:
            raise FinalBlockLocked(
                f"bloc final déjà lu pour ce signal ({o['trial_id']}, {o['status']}) : "
                "une seule lecture par signal"
            )
    cfg = {**config, "kind": KIND, "signal_key": key}
    return trials.start(hyp.id, cfg, data_hash=f"final:{split.final_block_start().date()}")


def final_part[T: (pd.Series, pd.DataFrame)](obj: T) -> T:
    """Bloc final : horodatages à partir de la frontière. Après unlock() seulement."""
    return obj[pd.DatetimeIndex(obj.index) >= split.final_block_start()]
