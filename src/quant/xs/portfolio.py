"""Portefeuille long/court neutre au marché, net de coûts et de funding (FR-COMB-05)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def weights(
    scores: pd.DataFrame,
    gross: float = 2.0,
    vol: pd.DataFrame | None = None,
    beta: pd.DataFrame | None = None,
    cap: float | None = None,
) -> pd.DataFrame:
    """Scores (ts × symbole) -> poids d'un portefeuille neutre, levier brut ``gross``.

    Rang centré, divisé par la volatilité si ``vol`` (chaque pari prend le même risque),
    puis projeté pour que somme(w) = 0 et, si ``beta``, somme(w × bêta) = 0 (neutre au
    marché). ``cap`` plafonne chaque poids en valeur absolue (contre les squeezes).
    """
    r = scores.rank(axis=1)
    c = r.sub(r.mean(axis=1), axis=0)
    if vol is not None:
        c = c / vol.reindex_like(c)
    rows = []
    for t in c.index:
        x = c.loc[t].dropna()
        x = x[np.isfinite(x)]
        if len(x) < 3:
            rows.append(pd.Series(dtype="float64", name=t))
            continue
        cols = [np.ones(len(x))]
        if beta is not None:
            cols.append(beta.loc[t, x.index].fillna(1.0).to_numpy(dtype="float64"))
        a = np.column_stack(cols)
        v = x.to_numpy(dtype="float64")
        for _ in range(1 if cap is None else 50):  # projections alternées : neutre et plafonné
            v = v - a @ np.linalg.lstsq(a, v, rcond=None)[0]
            s = np.abs(v).sum()
            if s == 0:
                break
            v = v / s * gross
            if cap is not None:
                v = np.clip(v, -cap, cap)
        if not np.abs(v).sum():
            rows.append(pd.Series(dtype="float64", name=t))
            continue
        rows.append(pd.Series(v, index=x.index, name=t))
    out = pd.DataFrame(rows).reindex(index=scores.index, columns=scores.columns)
    return out.fillna(0.0)


def smooth(scores: pd.DataFrame, n: int) -> pd.DataFrame:
    """Moyenne des ``n`` dernières décisions (rangs centrés) : portefeuilles qui se
    chevauchent, rotation divisée d'autant. N'utilise que les décisions passées."""
    k = scores.notna().sum(axis=1)
    r = scores.rank(axis=1).sub(1).div((k - 1).where(k > 1), axis=0) - 0.5
    return r.rolling(n, min_periods=1).mean().where(scores.notna())


def simulate(
    target: pd.DataFrame,
    close: pd.DataFrame,
    funding_events: pd.DataFrame,
    cost_bp: float,
    exec_lag_h: int = 1,
) -> pd.DataFrame:
    """P&L horaire. ``target`` : poids décidés à la clôture des barres de rééquilibrage.

    Exécution à la clôture de la barre suivante (règle 3) : la position est tenue à
    partir de la barre t + 2. Coût = rotation × ``cost_bp`` par côté. Funding : un long
    paie le taux publié pendant la barre (``funding_events`` indexé par heure de barre).
    """
    idx = close.index
    dec = target.reindex(idx).ffill().fillna(0.0).reindex(columns=close.columns, fill_value=0.0)
    pos = dec.shift(exec_lag_h + 1).fillna(0.0)
    ret = close.ffill().pct_change(fill_method=None).fillna(0.0)
    gross_pnl = (pos * ret).sum(axis=1)
    turnover = pos.diff().abs().sum(axis=1).fillna(pos.abs().sum(axis=1))
    cost = turnover * cost_bp / 1e4
    fe = funding_events.reindex(index=idx, columns=close.columns).fillna(0.0)
    funding = -(pos * fe).sum(axis=1)
    out = pd.DataFrame({"gross": gross_pnl, "cost": cost, "funding": funding, "turnover": turnover})
    out["net"] = out["gross"] - out["cost"] + out["funding"]
    return out


def funding_events(index: pd.DatetimeIndex, funding: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Taux payés, rangés dans la barre horaire de leur horodatage."""
    cols = {}
    for sym, f in funding.items():
        if f.empty:
            continue
        s = f.assign(h=f["ts"].dt.floor("h")).groupby("h")["funding_rate"].sum()
        cols[sym] = s.reindex(index)
    return pd.DataFrame(cols, index=index)
