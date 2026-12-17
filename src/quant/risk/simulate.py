"""Simulation de la couche de risque sur la courbe journalière d'un backtest (T-6.3).

Part du rendement net journalier publié dans data/reports/lab/<H>/backtest.json (exposition
unitaire), applique le ciblage de volatilité, puis les paliers de perte jour par jour sur
le capital du palier actif : les gains au-delà du palier ne sont pas réinvestis
(FR-RISK-05). Granularité journalière : la limite de perte du jour est
comptée (jours où elle aurait été atteinte), son blocage intrajournalier est testé à part.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from quant import settings
from quant.risk import sizing
from quant.risk.limits import Mode, RiskManager


def daily_returns(hypothesis_id: str) -> pd.Series:
    rep = json.loads((settings.REPORTS / "lab" / hypothesis_id / "backtest.json").read_text())
    c = rep["courbe"]
    cum = pd.Series(c["net"], index=pd.to_datetime(c["jour"], utc=True))
    return cum.diff().fillna(cum.iloc[0])


def run(hypothesis_id: str, returns: pd.Series | None = None) -> dict[str, Any]:
    cfg = settings.load_risk()
    r = daily_returns(hypothesis_id) if returns is None else returns
    scale = sizing.vol_target_scale(r, cfg)
    scaled = r * scale
    capital = cfg.capital_cap_eur
    m = RiskManager(cfg, capital, pd.Timestamp(r.index[0]))
    real, paper, modes = [], [], []
    eq_real = eq_paper = capital
    breaches = 0
    for ts, x in zip(pd.DatetimeIndex(scaled.index), scaled.to_numpy(), strict=True):
        if m.mode == Mode.ACTIF:
            eq_real += x * min(eq_real, capital)  # au-delà du palier, rien n'est engagé
            breaches += int(x <= -cfg.daily_loss_limit)
        if m.mode != Mode.ARRET:
            eq_paper += x * min(eq_paper, capital)
        m.mark(ts, eq_real)
        real.append(eq_real)
        paper.append(eq_paper)
        modes.append(str(m.mode))
    raw = capital * (1 + r.cumsum())  # exposition unitaire sur le capital du palier
    out: dict[str, Any] = {
        "hypothesis_id": hypothesis_id,
        "capital_eur": capital,
        "vol_jour_visee": round(sizing.target_daily_vol(cfg), 5),
        "exposition_moyenne": round(float(scale[scale > 0].mean()), 3),
        "jours": len(r),
        "jours_limite_journaliere": breaches,
        "evenements": [e for e in m.journal if e["event"] != "ordre_refuse"],
        "final_eur": round(real[-1], 2),
        "final_sans_risque_eur": round(float(raw.iloc[-1]), 2),
        "perte_max": round(float(1 - (pd.Series(real) / pd.Series(real).cummax()).min()), 4),
        "perte_max_sans_risque": round(float(1 - (raw / raw.cummax()).min()), 4),
        "courbe": {
            "jour": [d.strftime("%Y-%m-%d") for d in r.index],
            "reel": np.round(real, 2).tolist(),
            "paper": np.round(paper, 2).tolist(),
            "sans_risque": np.round(raw.to_numpy(), 2).tolist(),
            "mode": modes,
        },
    }
    dest = settings.REPORTS / "risk"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{hypothesis_id}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out
