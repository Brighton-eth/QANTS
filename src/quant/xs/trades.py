"""Positions individuelles du portefeuille panel : P&L par contrat et épisodes de détention.

Sert à illustrer le modèle (meilleures et pires positions), jamais à décider : le P&L
d'un épisode n'est connu qu'à sa clôture. Même convention que ``portfolio.simulate`` :
poids décidés à la clôture de t, tenus à partir de la barre t + 2 (règle 3).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PositionPnl:
    pos: pd.DataFrame  # poids tenu pendant chaque barre (heure × symbole)
    gross: pd.DataFrame
    funding: pd.DataFrame
    cost: pd.DataFrame

    @property
    def net(self) -> pd.DataFrame:
        return self.gross + self.funding - self.cost


def position_pnl(
    target: pd.DataFrame,
    close: pd.DataFrame,
    funding_events: pd.DataFrame,
    cost_bp: float,
    exec_lag_h: int = 1,
) -> PositionPnl:
    """Décomposition par contrat de ``portfolio.simulate`` (sommes par ligne identiques)."""
    idx = close.index
    dec = target.reindex(idx).ffill().fillna(0.0).reindex(columns=close.columns, fill_value=0.0)
    pos = dec.shift(exec_lag_h + 1).fillna(0.0)
    ret = close.ffill().pct_change(fill_method=None).fillna(0.0)
    turnover = pos.diff().abs()
    turnover.iloc[0] = pos.iloc[0].abs()
    fe = funding_events.reindex(index=idx, columns=close.columns).fillna(0.0)
    return PositionPnl(
        pos=pos,
        gross=pos * ret,
        funding=-(pos * fe),
        cost=turnover * cost_bp / 1e4,
    )


def episodes(pp: PositionPnl, min_weight: float = 1e-9) -> pd.DataFrame:
    """Épisodes : suites de barres où un contrat est tenu du même côté sans interruption.

    Le coût de sortie (barre où la position revient à zéro ou change de signe) est imputé
    à l'épisode qui se termine. Colonnes : symbol, side, start, end (dernière barre tenue),
    hours, mean_weight, max_weight, gross, funding, cost, net.
    """
    rows = []
    sign = pp.pos.where(pp.pos.abs() > min_weight, 0.0).apply(np.sign)
    for sym in pp.pos.columns:
        s = sign[sym].to_numpy()
        if not s.any():
            continue
        g, f, c = (x[sym].to_numpy() for x in (pp.gross, pp.funding, pp.cost))
        w = pp.pos[sym].to_numpy()
        idx = pp.pos.index
        i, n = 0, len(s)
        while i < n:
            if s[i] == 0:
                i += 1
                continue
            j = i
            while j + 1 < n and s[j + 1] == s[i]:
                j += 1
            exit_cost = c[j + 1] if j + 1 < n else 0.0
            # coût d'entrée : c[i] ; si le signe s'inverse, la barre j+1 porte les deux
            # jambes : on n'impute à la sortie que la part qui ferme l'ancienne position.
            if j + 1 < n and s[j + 1] != 0:
                exit_cost = abs(w[j]) * (c[j + 1] / max(abs(w[j + 1] - w[j]), 1e-12))
            entry_cost = c[i]
            if i > 0 and s[i - 1] != 0:
                entry_cost = abs(w[i]) * (c[i] / max(abs(w[i] - w[i - 1]), 1e-12))
            seg = slice(i, j + 1)
            cost = float(entry_cost + c[i + 1 : j + 1].sum() + exit_cost)
            gross, fund = float(g[seg].sum()), float(f[seg].sum())
            rows.append(
                {
                    "symbol": sym,
                    "side": "long" if s[i] > 0 else "court",
                    "start": idx[i],
                    "end": idx[j],
                    "hours": j - i + 1,
                    "mean_weight": float(np.abs(w[seg]).mean()),
                    "max_weight": float(np.abs(w[seg]).max()),
                    "gross": gross,
                    "funding": fund,
                    "cost": cost,
                    "net": gross + fund - cost,
                }
            )
            i = j + 1
    cols = [
        "symbol", "side", "start", "end", "hours", "mean_weight", "max_weight",
        "gross", "funding", "cost", "net",
    ]  # fmt: skip
    return pd.DataFrame(rows, columns=cols)


def attribution(model: object, x: np.ndarray, neutral: float = 0.0) -> np.ndarray:
    """Contribution de chaque variable à une prédiction : écart de prédiction quand la
    variable (un rang transversal centré, dans [−0,5 ; 0,5]) est ramenée au rang médian ``neutral``.
    Approximation locale, lisible, pas une décomposition exacte."""
    x = np.asarray(x, dtype="float64").reshape(1, -1)
    base = float(model.predict(x)[0])  # type: ignore[attr-defined]
    probe = np.repeat(x, x.shape[1], axis=0)
    np.fill_diagonal(probe, neutral)
    return base - np.asarray(model.predict(probe), dtype="float64")  # type: ignore[attr-defined]
