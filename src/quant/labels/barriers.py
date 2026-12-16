"""Étiquettes (FR-LAB-03). SEUL module autorisé à lire le futur (règle 1 de CLAUDE.md).

Convention de temps : l'événement à t est décidé à la clôture de t ; le prix d'entrée est
la clôture de t (≈ ouverture de t+1, règle 3) et la trajectoire examinée va de t+1 à t+h.
L'étiquette de t ne dépend donc que des clôtures de t à t+h, jamais au-delà
(vérifié par tests/causalite/test_labels_horizon.py).

- ``triple_barrier`` : +1 si la barrière haute est touchée en premier, −1 la basse,
  0 si la barrière verticale (t+h) arrive d'abord. Barrières à ±k·σ_t·√h, σ_t connu à t.
- ``vol_scaled_return`` : rendement log sur h minutes divisé par σ_t·√h.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CHUNK = 50_000


def _windows(x: np.ndarray, start: int, stop: int, h: int) -> np.ndarray:
    """Matrice (stop-start, h) des valeurs x[i+1 .. i+h] pour i dans [start, stop)."""
    idx = np.arange(start, stop)[:, None] + np.arange(1, h + 1)[None, :]
    return x[np.minimum(idx, len(x) - 1)]


def triple_barrier(
    close: pd.Series, sigma: pd.Series, h: int, k_up: float = 2.0, k_down: float = 2.0
) -> pd.DataFrame:
    """Étiquette triple barrière pour chaque barre.

    Retourne label (+1, −1, 0), t1 (horodatage de la barrière touchée, utile à la purge
    du walk-forward), ret (rendement log de t à t1) et barrier (largeur relative). Les
    barres sans h barres futures, ou sans σ, ont un label NaN.
    """
    if h < 1:
        raise ValueError("h doit être >= 1")
    c = np.log(close.to_numpy(dtype="float64"))
    s = sigma.reindex(close.index).to_numpy(dtype="float64")
    n = len(c)
    width = s * np.sqrt(h)
    label = np.full(n, np.nan)
    hit = np.full(n, -1, dtype="int64")
    valid_end = n - h
    for a in range(0, max(valid_end, 0), CHUNK):
        b = min(a + CHUNK, valid_end)
        path = _windows(c, a, b, h) - c[a:b, None]
        up = path >= (k_up * width[a:b, None])
        dn = path <= (-k_down * width[a:b, None])
        first_up = np.where(up.any(1), up.argmax(1), h)
        first_dn = np.where(dn.any(1), dn.argmax(1), h)
        lab = np.where(first_up < first_dn, 1.0, np.where(first_dn < first_up, -1.0, 0.0))
        step = np.minimum(np.minimum(first_up, first_dn), h - 1)
        ok = np.isfinite(width[a:b]) & (width[a:b] > 0)
        label[a:b] = np.where(ok, lab, np.nan)
        hit[a:b] = np.where(ok, np.arange(a, b) + 1 + step, -1)
    t1 = pd.Series(pd.NaT, index=close.index, dtype=close.index.dtype)
    has = hit >= 0
    t1.iloc[np.flatnonzero(has)] = close.index[hit[has]]
    ret = np.full(n, np.nan)
    ret[has] = c[hit[has]] - c[has]
    return pd.DataFrame({"label": label, "t1": t1, "ret": ret, "barrier": width}, index=close.index)


def vol_scaled_return(close: pd.Series, sigma: pd.Series, h: int) -> pd.Series:
    """Cible continue : log(close_{t+h}/close_t) / (σ_t·√h)."""
    c = np.log(close)
    fwd = c.shift(-h) - c  # lecture du futur autorisée ici uniquement
    return (fwd / (sigma.reindex(close.index) * np.sqrt(h))).rename(f"ret_vol_h{h}")
