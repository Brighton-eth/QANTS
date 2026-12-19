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


def apply_buffer(target: pd.DataFrame, band: float) -> pd.DataFrame:
    """Zone morte : un poids n'est modifié que si l'écart à la position courante dépasse
    ``band`` (fraction du capital). Moins de petits ordres, donc moins de frais."""
    if band <= 0:
        return target
    out = target.copy()
    prev = pd.Series(0.0, index=target.columns)
    for t in target.index:
        want = target.loc[t]
        keep = (want - prev).abs() <= band
        row = want.where(~keep, prev)
        out.loc[t] = row
        prev = row
    return out


def simulate_limit(
    target: pd.DataFrame,
    close: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    funding_events: pd.DataFrame,
    maker_bp: float,
    taker_bp: float,
    through_bp: float = 0.0,
    exec_lag_h: int = 1,
) -> pd.DataFrame:
    """Exécution par ordres limites (FR-BT-03), barres horaires.

    Décision à la clôture de t ; à la clôture de t + 1, un ordre limite est posé au prix
    de clôture P pour chaque écart de poids. Il vit pendant la barre suivante k et n'est
    rempli que si le prix TRAVERSE P (achat : plus bas < P × (1 − through), vente : plus
    haut > P × (1 + through)) : être au prix ne suffit pas (file d'attente). Rempli :
    position dès la barre k, frais maker. Non rempli : ordre au marché à la clôture de k,
    frais taker, et la barre k est manquée. Les ordres remplis sont ceux où le prix est
    venu contre nous : la sélection adverse est donc dans le résultat.
    """
    idx = close.index
    dec = target.reindex(idx).ffill().fillna(0.0).reindex(columns=close.columns, fill_value=0.0)
    want = dec.shift(exec_lag_h + 1).fillna(0.0)
    delta = want.diff().fillna(want)
    ref = close.ffill().shift(1)
    th = through_bp / 1e4
    buy_fill = low < ref * (1 - th)
    sell_fill = high > ref * (1 + th)
    filled = ((delta > 0) & buy_fill) | ((delta < 0) & sell_fill)
    missed = (delta != 0) & ~filled
    pos = want - delta.where(missed, 0.0)
    ret = close.ffill().pct_change(fill_method=None).fillna(0.0)
    gross_pnl = (pos * ret).sum(axis=1)
    abs_d = delta.abs()
    cost = (
        abs_d.where(filled, 0.0).sum(axis=1) * maker_bp
        + abs_d.where(missed, 0.0).sum(axis=1) * taker_bp
    ) / 1e4
    fe = funding_events.reindex(index=idx, columns=close.columns).fillna(0.0)
    funding = -(pos * fe).sum(axis=1)
    out = pd.DataFrame(
        {
            "gross": gross_pnl,
            "cost": cost,
            "funding": funding,
            "turnover": abs_d.sum(axis=1),
            "filled": abs_d.where(filled, 0.0).sum(axis=1),
        }
    )
    out["net"] = out["gross"] - out["cost"] + out["funding"]
    return out


def residualize(scores: pd.DataFrame, factors: list[pd.DataFrame]) -> pd.DataFrame:
    """Résidu de la régression transversale (à chaque date) des scores sur des facteurs :
    ce qui reste ne s'explique ni par la taille, ni par la volatilité, etc."""
    out = scores.copy() * np.nan
    for t in scores.index:
        y = scores.loc[t]
        cols = [f.loc[t].reindex(y.index) if t in f.index else y * np.nan for f in factors]
        m = pd.concat([y, *cols], axis=1).dropna()
        m = m[np.isfinite(m.to_numpy()).all(axis=1)]
        if len(m) < len(factors) + 3:
            continue
        a = np.column_stack([np.ones(len(m)), m.iloc[:, 1:].to_numpy(dtype="float64")])
        v = m.iloc[:, 0].to_numpy(dtype="float64")
        out.loc[t, m.index] = v - a @ np.linalg.lstsq(a, v, rcond=None)[0]
    return out


def risk_scale(
    net: pd.Series,
    at: pd.DatetimeIndex,
    vol_target: float,
    dd_limit: float = 0.10,
    window_h: int = 720,
    lo: float = 0.25,
    hi: float = 1.5,
) -> pd.Series:
    """Multiplicateur du levier à chaque décision, d'après le P&L horaire PASSÉ de la
    stratégie de base (barres <= t) : cible de volatilité annuelle ``vol_target``, puis
    moitié du levier si la perte sur ``window_h`` heures dépasse ``dd_limit``."""
    vol = net.rolling(window_h, min_periods=window_h // 2).std() * float(np.sqrt(24 * 365))
    run = net.rolling(window_h, min_periods=1).sum()
    v = vol.reindex(at, method="ffill")
    scale = (vol_target / v).clip(lo, hi).fillna(1.0)
    loss = run.reindex(at, method="ffill").fillna(0.0) < -dd_limit
    return scale.where(~loss, scale * 0.5)


HEDGES = ("BTCUSDT", "ETHUSDT")


def long_hedged(
    target: pd.DataFrame,
    beta: pd.DataFrame,
    gross_long: float = 1.0,
    hedges: tuple[str, ...] = HEDGES,
    cap: float | None = 0.10,
) -> pd.DataFrame:
    """Jambe longue seule sur les alts (poids positifs, ramenés à ``gross_long``), bêta BTC
    couvert par des courts sur ``hedges`` à parts égales du bêta. Aucun court sur une alt."""
    alts = [c for c in target.columns if c not in hedges]
    longs = target[alts].clip(lower=0.0)
    tot = longs.sum(axis=1).replace(0.0, np.nan)
    longs = longs.div(tot, axis=0).mul(gross_long).fillna(0.0)
    if cap is not None:
        longs = longs.clip(upper=cap)
    b = beta.reindex(index=target.index, columns=target.columns)
    exposure = (longs * b[alts].fillna(1.0)).sum(axis=1)
    out = longs.reindex(columns=target.columns, fill_value=0.0)
    present = [h for h in hedges if h in target.columns]
    for hdg in present:
        hb = b[hdg].fillna(1.0).clip(lower=0.2) if hdg in b else 1.0
        out[hdg] = -exposure / len(present) / hb
    return out


def simulate_held(
    held: pd.DataFrame, ret: pd.DataFrame, funding_events: pd.DataFrame, cost_bp: float
) -> pd.DataFrame:
    """P&L horaire à partir des poids TENUS pendant chaque barre (décalage d'exécution déjà
    appliqué par l'appelant) et du rendement de chaque barre (qui peut inclure un
    remplissage dans la barre, ex. ordre stop). Coût = rotation × ``cost_bp`` par côté."""
    ret = ret.reindex_like(held).fillna(0.0)
    gross_pnl = (held * ret).sum(axis=1)
    turnover = held.diff().abs().sum(axis=1).fillna(held.abs().sum(axis=1))
    cost = turnover * cost_bp / 1e4
    fe = funding_events.reindex(index=held.index, columns=held.columns).fillna(0.0)
    funding = -(held * fe).sum(axis=1)
    out = pd.DataFrame({"gross": gross_pnl, "cost": cost, "funding": funding, "turnover": turnover})
    out["net"] = out["gross"] - out["cost"] + out["funding"]
    return out
