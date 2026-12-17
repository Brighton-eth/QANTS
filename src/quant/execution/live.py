"""Signal de foule en temps réel, identique à la feature ``crowd`` du laboratoire.

La valeur à la minute t utilise le dernier ratio long/court publié au plus tard à t
(même délai de 5 min que le backtest), puis le z-score du log sur 30 jours glissants, à la
minute près. La décision passe par ``ExtremeRule``, la même machine à états que le backtest.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import deque

import numpy as np
import pandas as pd

from quant.data.panel import METRICS_DELAY


class LiveCrowd:
    """Fenêtre glissante en sommes cumulées (O(1) par minute), recentrées sur une
    référence pour limiter les erreurs d'arrondi."""

    def __init__(self, days: int = 30) -> None:
        self.w = days * 1440
        self.buf: deque[float] = deque()
        self.times: list[int] = []  # instant où chaque instantané devient utilisable (ns)
        self.vals: list[float] = []
        self.ref: float | None = None
        self.n, self.s1, self.s2 = 0, 0.0, 0.0

    def add_snapshot(self, ts: pd.Timestamp, ls: float) -> None:
        """Instantané publié à ``ts`` (horodatage Binance) ; utilisable à ts + 5 min."""
        usable = (ts + METRICS_DELAY).value
        if ls > 0 and np.isfinite(ls) and (not self.times or usable > self.times[-1]):
            self.times.append(usable)
            self.vals.append(float(ls))

    def known_at(self, t: pd.Timestamp) -> float:
        i = bisect_right(self.times, t.value)
        return self.vals[i - 1] if i else float("nan")

    def _push(self, x: float) -> None:
        self.buf.append(x)
        if np.isfinite(x):
            if self.ref is None:
                self.ref = x
            d = x - self.ref
            self.n, self.s1, self.s2 = self.n + 1, self.s1 + d, self.s2 + d * d
        if len(self.buf) > self.w:
            old = self.buf.popleft()
            if np.isfinite(old) and self.ref is not None:
                d = old - self.ref
                self.n, self.s1, self.s2 = self.n - 1, self.s1 - d, self.s2 - d * d

    def update(self, t: pd.Timestamp) -> float:
        """Ajoute la minute t (barre close) et renvoie le z-score courant."""
        x = float(np.log(self.known_at(t)))
        self._push(x)
        if self.n < self.w // 3 or not np.isfinite(x) or self.ref is None:
            return float("nan")
        mean = self.s1 / self.n
        var = (self.s2 - self.n * mean * mean) / (self.n - 1)
        return float((x - self.ref - mean) / np.sqrt(var)) if var > 0 else float("nan")
