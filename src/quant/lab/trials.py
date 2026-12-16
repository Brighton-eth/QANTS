"""Registre global des essais (FR-LAB-02) : research/trials.parquet, jamais effacé.

Journal en ajout seul : chaque événement (début, fin, abandon) ajoute une ligne ; l'état
d'un essai est sa dernière ligne. Le nombre d'essais N du Sharpe déflaté est le nombre
d'identifiants distincts, y compris les essais abandonnés ou en échec (règle 5).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from quant import settings

TRIALS = settings.ROOT / "research" / "trials.parquet"
COLUMNS = [
    "trial_id",
    "hypothesis_id",
    "started_at",
    "recorded_at",
    "git_commit",
    "data_hash",
    "config_json",
    "status",
    "sharpe_net",
    "dsr",
    "n_trades",
]
Status = Literal["running", "done", "failed", "abandoned"]
NUMERIC = ["sharpe_net", "dsr", "n_trades"]


def _norm(df: pd.DataFrame) -> pd.DataFrame:
    out = df[COLUMNS].copy()
    for c in COLUMNS:
        out[c] = out[c].astype("float64") if c in NUMERIC else out[c].astype("object")
    return out.reset_index(drop=True)


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(settings.ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "inconnu"


def config_hash(config: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:16]


def read(path: Path | None = None) -> pd.DataFrame:
    p = path or TRIALS
    if not p.exists():
        return _norm(pd.DataFrame({c: pd.Series(dtype="object") for c in COLUMNS}))
    return _norm(pd.read_parquet(p))


def _append(row: dict[str, Any], path: Path | None = None) -> None:
    p = path or TRIALS
    old = read(p)
    new = _norm(pd.concat([old, _norm(pd.DataFrame([row], columns=COLUMNS))], ignore_index=True))
    if not new.iloc[: len(old)].equals(old):  # garde-fou : l'historique ne bouge jamais
        raise RuntimeError("le registre des essais a été modifié : écriture refusée")
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    new.to_parquet(tmp, index=False)
    tmp.replace(p)


def start(
    hypothesis_id: str, config: dict[str, Any], data_hash: str, path: Path | None = None
) -> str:
    """Enregistre le début d'un essai AVANT tout calcul ; retourne son identifiant."""
    now = datetime.now(UTC).isoformat()
    tid = f"T-{datetime.now(UTC):%Y%m%d}-{uuid.uuid4().hex[:8]}"
    _append(
        {
            "trial_id": tid,
            "hypothesis_id": hypothesis_id,
            "started_at": now,
            "recorded_at": now,
            "git_commit": git_commit(),
            "data_hash": data_hash,
            "config_json": json.dumps(config, sort_keys=True, default=str),
            "status": "running",
            "sharpe_net": None,
            "dsr": None,
            "n_trades": None,
        },
        path,
    )
    return tid


def finish(
    trial_id: str,
    status: Status,
    sharpe_net: float | None = None,
    dsr: float | None = None,
    n_trades: int | None = None,
    path: Path | None = None,
) -> None:
    hist = read(path)
    rows = hist[hist["trial_id"] == trial_id]
    if rows.empty:
        raise KeyError(f"essai inconnu : {trial_id}")
    first: dict[str, Any] = {str(k): v for k, v in rows.iloc[0].to_dict().items()}
    first.update(
        recorded_at=datetime.now(UTC).isoformat(),
        status=status,
        sharpe_net=sharpe_net,
        dsr=dsr,
        n_trades=n_trades,
    )
    _append(first, path)


def current(path: Path | None = None) -> pd.DataFrame:
    """État courant : dernière ligne de chaque essai."""
    h = read(path)
    return h.groupby("trial_id", sort=False).tail(1).reset_index(drop=True)


def n_trials(path: Path | None = None, hypothesis_id: str | None = None) -> int:
    """N du Sharpe déflaté : tous les essais distincts, abandonnés compris."""
    h = read(path)
    if hypothesis_id:
        h = h[h["hypothesis_id"] == hypothesis_id]
    return int(h["trial_id"].nunique())
