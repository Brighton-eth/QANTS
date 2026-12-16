"""Mise à jour incrémentale quotidienne (FR-ING-05, UC-1).

Ajoute à chaque série les journées UTC complètes manquantes, de la dernière barre
stockée jusqu'à la veille. Relancer la commande le même jour ne change rien.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, timedelta

import pandas as pd

DayFetcher = Callable[[date], pd.DataFrame | None]


def missing_days(last_ts: pd.Timestamp, today: date) -> list[date]:
    """Jours à ajouter : du jour de la dernière barre (s'il est incomplet) jusqu'à la veille."""
    last_day = last_ts.date()
    complete = last_ts.hour == 23 and last_ts.minute == 59
    first = last_day + timedelta(days=1) if complete else last_day
    n = (today - first).days
    return [first + timedelta(days=i) for i in range(max(n, 0))]


def append_bars(existing: pd.DataFrame, new: list[pd.DataFrame]) -> pd.DataFrame:
    """Ajoute de nouvelles barres ; en cas de recouvrement, la valeur stockée est conservée."""
    frames = [f for f in new if len(f)]
    if not frames:
        return existing
    df = pd.concat([existing, *frames], ignore_index=True)
    return df.drop_duplicates("ts", keep="first").sort_values("ts").reset_index(drop=True)


def update_series(
    existing: pd.DataFrame, today: date, fetch: DayFetcher
) -> tuple[pd.DataFrame, list[date], list[date]]:
    """Retourne (série mise à jour, jours ajoutés, jours indisponibles)."""
    added, unavailable, frames = [], [], []
    for d in missing_days(existing["ts"].iloc[-1], today):
        f = fetch(d)
        if f is None or not len(f):
            unavailable.append(d)
            break  # pas de trou : on s'arrête au premier jour non publié
        frames.append(f)
        added.append(d)
    return append_bars(existing, frames), added, unavailable
