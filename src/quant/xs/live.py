"""Décision en direct du modèle panel (T-10.6) : mêmes fonctions que le backtest.

À la clôture d'une barre de décision (heure UTC 07, 15 ou 23), on reconstruit le panel
avec les barres closes, on prédit les 3 dernières décisions (lissage sur 24 h) et on
calcule les poids cibles. Aucune donnée postérieure à la barre close n'est utilisée.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from quant.reports import xs_model as xm


@dataclass(frozen=True)
class Decision:
    ts: pd.Timestamp  # barre de décision (heure d'ouverture)
    weights: pd.Series  # fraction du capital, signée
    prices: pd.Series  # clôture de la barre de décision
    daily_vol: pd.Series  # écart-type journalier (stop pour le contrôle de risque)
    universe: int


def last_decision_bar(now: pd.Timestamp, rebalance_h: int = 8) -> pd.Timestamp:
    """Dernière barre de décision CLOSE à ``now``."""
    t = now.floor("h") - pd.Timedelta(hours=1)
    while t.hour % rebalance_h != rebalance_h - 1:
        t -= pd.Timedelta(hours=1)
    return t


def decide(
    model: Any,
    design: dict[str, Any],
    bars: dict[str, pd.DataFrame],
    funding: dict[str, pd.DataFrame],
    now: pd.Timestamp,
) -> Decision:
    h, rb = int(design["horizon_h"]), int(design["rebalance_h"])
    t = last_decision_bar(now, rb)
    latest = max((b["ts"].max() for b in bars.values() if len(b)), default=None)
    if latest is None or latest < t:
        raise RuntimeError(f"barre de décision {t} absente des données (dernière : {latest})")
    ds = xm.build_dataset(int(design["top"]), t + pd.Timedelta(hours=1), rb, bars, funding)
    times = [x for x in ds.times if x <= t][-max(1, h // rb) :]
    if not times or times[-1] != t:
        raise RuntimeError(f"barre de décision {t} absente des données")
    ts = ds.X.index.get_level_values("ts")
    rows = ds.X[ts.isin(times)]
    pred = pd.Series(model.predict(rows.to_numpy()), index=rows.index, name="pred")
    target = xm.target_and_weights(
        ds, pred, h, rb, float(design["gross"]), float(design["cap"]), 0.0
    )
    w = pd.Series(target.loc[t], dtype="float64")
    w = w[(w.abs() > 1e-9).to_numpy()]
    close = pd.Series(ds.p["close"].loc[t], dtype="float64")
    vol = pd.Series(ds.feats["vol_168h"].loc[t], dtype="float64") * float(np.sqrt(24))
    n = int(np.asarray(ds.mask.loc[t]).sum())
    return Decision(t, w, close.reindex(w.index), vol.reindex(w.index), n)
