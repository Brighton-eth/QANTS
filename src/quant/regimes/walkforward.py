"""Régimes en walk-forward, versionnés (FR-REG-03).

À chaque date de réestimation d (tous les ``refit_days`` jours), le HMM est estimé sur les
rendements horaires de [d − train_days, d) uniquement, puis appliqué par filtrage forward
aux heures de [d, d suivante). Le filtre démarre ``warmup_h`` heures avant d (données
passées seulement) pour que les probabilités ne repartent pas de la loi initiale.

Chaque estimation est un modèle daté (``model_version`` = date d) ; l'exécution complète
est identifiée par le hash de sa configuration.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from quant.regimes.hmm import NAMES, SEED, HmmParams, filtered, fit


@dataclass(frozen=True)
class WalkForwardConfig:
    k: int = 3
    train_days: int = 730
    min_train_days: int = 180
    refit_days: int = 30
    warmup_h: int = 168
    seed: int = SEED
    scale: float = 100.0  # rendements en % pour la stabilité numérique du HMM

    @property
    def version(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True)
        return "wf-" + hashlib.sha256(payload.encode()).hexdigest()[:10]


def refit_dates(index: pd.DatetimeIndex, cfg: WalkForwardConfig) -> list[pd.Timestamp]:
    first = index[0].normalize() + pd.Timedelta(days=cfg.min_train_days)
    return list(pd.date_range(first, index[-1], freq=f"{cfg.refit_days}D"))


def _params_dict(d: pd.Timestamp, p: HmmParams, start: pd.Timestamp, n: int) -> dict[str, Any]:
    names = NAMES if len(p.mu) == 3 else [f"etat{i}" for i in range(len(p.mu))]
    return {
        "model_version": d.isoformat(),
        "train_start": start.isoformat(),
        "train_end": d.isoformat(),
        "n_obs": n,
        "states": names,
        "mu": p.mu.round(6).tolist(),
        "sd": p.sd.round(6).tolist(),
        "trans": p.trans.round(6).tolist(),
        "start": p.start.round(6).tolist(),
    }


def walk_forward(
    r: pd.Series, cfg: WalkForwardConfig | None = None
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Probabilités filtrées hors échantillon et paramètres datés de chaque estimation.

    Retourne (probs, params) ; probs a une colonne par état, plus model_version.
    Les heures avant la première date de réestimation n'ont pas de probabilité.
    """
    cfg = cfg or WalkForwardConfig()
    idx = pd.DatetimeIndex(r.index)
    x = r.to_numpy(dtype="float64") * cfg.scale
    names = NAMES if cfg.k == 3 else [f"etat{i}" for i in range(cfg.k)]
    dates = refit_dates(idx, cfg)
    frames, params = [], []
    for i, d in enumerate(dates):
        nxt = dates[i + 1] if i + 1 < len(dates) else idx[-1] + pd.Timedelta(hours=1)
        lo = d - pd.Timedelta(days=cfg.train_days)
        train = x[(idx >= lo) & (idx < d)]
        seg = np.flatnonzero((idx >= d) & (idx < nxt))
        if len(seg) == 0 or len(train) < 10 * cfg.k:
            continue
        p = fit(train, cfg.k, cfg.seed)
        params.append(_params_dict(d, p, lo, len(train)))
        w0 = max(seg[0] - cfg.warmup_h, 0)
        probs = filtered(x[w0 : seg[-1] + 1], p)[seg[0] - w0 :]
        f = pd.DataFrame(probs, index=idx[seg], columns=names)
        f["model_version"] = d.isoformat()
        frames.append(f)
    if not frames:
        return pd.DataFrame(columns=[*names, "model_version"]), params
    return pd.concat(frames), params
