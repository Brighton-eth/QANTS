"""Clôtures journalières forex (EURUSD, GBPUSD, USDJPY) pour les moteurs lents.

Source : bloc ``prices`` de data/reports/console_data.json, généré sur le PC à partir des
fichiers HistData (prix BID) et versionné ; le cloud n'a pas les barres 1 min forex.
Les jours sans cotation (week-end) reprennent la dernière clôture : rendement nul, ce qui
aligne le forex sur le calendrier journalier des moteurs crypto.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from quant import settings

PAIRS = ("EURUSD", "GBPUSD", "USDJPY")
SOURCE = settings.DATA / "reports" / "console_data.json"


def closes(path: Path = SOURCE, pairs: tuple[str, ...] = PAIRS) -> pd.DataFrame:
    """Clôtures journalières, index calendaire UTC, une colonne par paire."""
    prices = json.loads(path.read_text())["prices"]
    cols = {}
    for p in pairs:
        d = prices[p]["daily"]
        cols[p] = pd.Series(d["c"], index=pd.to_datetime(d["t"], utc=True), dtype=float)
    wide = pd.DataFrame(cols).sort_index()
    idx = pd.date_range(wide.index.min(), wide.index.max(), freq="1D")
    return wide.reindex(idx).ffill()
