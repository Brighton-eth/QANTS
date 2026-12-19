"""Moteurs complémentaires au panel (H-018 tendance, H-019 carry funding).

Fonctions pures. Une valeur à t n'utilise que des barres et des règlements <= t (règle 1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TREND_LOOKBACKS_H = (24, 72, 168, 336)
HOURS_PER_YEAR = 24 * 365


def trend_scores(
    close: pd.DataFrame, mask: pd.DataFrame, lookbacks: tuple[int, ...] = TREND_LOOKBACKS_H
) -> pd.DataFrame:
    """Moyenne des signes des rendements passés sur plusieurs horizons : +1 hausse sur
    tous les horizons, −1 baisse sur tous. NaN hors univers."""
    lc = close.ffill().transform(np.log)
    s = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    for h in lookbacks:
        s = s + (lc - lc.shift(h)).transform(np.sign)
    return (s / len(lookbacks)).where(mask & close.notna() & lc.shift(max(lookbacks)).notna())


def realized_vol(
    close: pd.DataFrame, window_h: int = 168, periods_per_year: float = HOURS_PER_YEAR
) -> pd.DataFrame:
    """Volatilité annualisée des ``window_h`` derniers rendements (horaires par défaut ;
    ``periods_per_year`` = 365 pour des barres journalières calendaires)."""
    r = close.ffill().pct_change(fill_method=None)
    return r.rolling(window_h, min_periods=window_h // 2).std() * float(np.sqrt(periods_per_year))


def trend_weights(
    scores: pd.DataFrame,
    vol: pd.DataFrame,
    target_vol: float = 0.20,
    cap: float = 0.5,
    gross: float = 2.0,
) -> pd.DataFrame:
    """Taille par volatilité : chaque actif vise ``target_vol / sqrt(n)`` de risque annuel,
    multiplié par son score ; plafond par actif puis plafond de levier brut."""
    n = scores.notna().sum(axis=1).clip(lower=1)
    raw = scores * target_vol / vol.reindex_like(scores)
    w = raw.div(np.sqrt(n), axis=0).clip(-cap, cap).fillna(0.0)
    g = w.abs().sum(axis=1)
    return w.mul((gross / g).clip(upper=1.0).fillna(0.0), axis=0)


def carry_state(fund_h: pd.DataFrame, enter: float, exit: float) -> pd.DataFrame:
    """Hystérésis : on entre quand le funding versé par heure dépasse ``enter``, on sort
    quand il passe sous ``exit``. NaN (hors univers ou sans comptant) = sortie."""
    if exit > enter:
        raise ValueError("le seuil de sortie doit être <= au seuil d'entrée")
    out = np.zeros(fund_h.shape, dtype=bool)
    v = fund_h.to_numpy(dtype="float64")
    prev = np.zeros(fund_h.shape[1], dtype=bool)
    for i in range(len(v)):
        row = v[i]
        ok = ~np.isnan(row)
        cur = ok & np.where(prev, row >= exit, row > enter)
        out[i] = cur
        prev = cur
    return pd.DataFrame(out, index=fund_h.index, columns=fund_h.columns)


def carry_weights(state: pd.DataFrame, cap: float = 0.25, budget: float = 1.0) -> pd.DataFrame:
    """Poids de la jambe comptant (longue) ; la jambe perpétuelle est l'opposé. Budget
    réparti également entre les positions ouvertes, plafonné à ``cap`` par contrat."""
    k = state.sum(axis=1)
    w = state.astype(float).div(k.where(k > 0), axis=0).mul(budget).clip(upper=cap)
    return w.fillna(0.0)


def allocate(
    returns: pd.DataFrame,
    window_d: int = 90,
    caps: dict[str, float] | None = None,
    min_obs: int = 30,
    vol_floor: float | None = None,
    idle_days: int | None = None,
) -> pd.DataFrame:
    """Parts de capital par moteur, chaque jour, inversement proportionnelles à la
    volatilité des ``window_d`` jours PRÉCÉDENTS (jour t exclu). Somme = 1, aucun levier
    ajouté. Un moteur plafonné cède l'excédent aux autres, au prorata.

    ``vol_floor`` (vol journalière) : plancher de la vol utilisée. ``idle_days`` : un moteur
    sans rendement de plus de 1e-8 (bruit de calcul) sur ces jours précédents est à l'arrêt
    et reçoit 0 ; si tous sont à l'arrêt, tout reste en liquidités (H-032)."""
    vol = returns.shift(1).rolling(window_d, min_periods=min_obs).std()
    if vol_floor is not None:
        vol = vol.clip(lower=vol_floor)
    inv = (1.0 / vol).replace([np.inf, -np.inf], np.nan)
    if idle_days is not None:
        active = (returns.shift(1).abs() > 1e-8).rolling(idle_days, min_periods=1).max() > 0
        inv = inv.where(active)
    caps = caps or {}
    rows = []
    for t in returns.index:
        x = inv.loc[t].dropna()
        if x.empty and idle_days is not None and vol.loc[t].notna().all():
            rows.append(pd.Series(0.0, index=returns.columns))
            continue
        if x.empty:
            rows.append(pd.Series(1.0 / returns.shape[1], index=returns.columns))
            continue
        a = x / x.sum()
        for _ in range(len(a)):
            over = {k: c for k, c in caps.items() if k in a and a[k] > c + 1e-12}
            if not over:
                break
            for k, c in over.items():
                a[k] = c
            free = [k for k in a.index if k not in caps or a[k] < caps[k]]
            rest = 1.0 - a.drop(free).sum()
            a[free] = x[free] / x[free].sum() * rest
        rows.append(a.reindex(returns.columns).fillna(0.0))
    return pd.DataFrame(rows, index=returns.index)


def combine(
    returns: pd.DataFrame, shares: pd.DataFrame, gross: pd.Series, cost_bp: float
) -> pd.DataFrame:
    """Rendement du portefeuille de moteurs : somme des parts × rendements, moins le coût
    des réallocations (variation des parts × levier brut du moteur × ``cost_bp``)."""
    r = (shares * returns).sum(axis=1)
    turn = shares.diff().abs().mul(gross, axis=1).sum(axis=1).fillna(0.0)
    cost = turn * cost_bp / 1e4
    return pd.DataFrame({"gross": r, "cost": cost, "net": r - cost})


def annualized_basis(fut: float, spot: float, t: pd.Timestamp, expiry: pd.Timestamp) -> float:
    """Prime annualisée d'un future daté sur le comptant (rendement si tenu à l'échéance)."""
    days = (expiry - t) / pd.Timedelta(days=1)
    if not (np.isfinite(fut) and np.isfinite(spot)) or spot <= 0 or days <= 0:
        return float("nan")
    return float((fut / spot - 1.0) * 365.0 / days)


def basis_positions(
    spot: pd.Series,
    futs: pd.DataFrame,
    expiries: dict[str, pd.Timestamp],
    at: pd.DatetimeIndex,
    enter: float,
    exit: float,
    min_days: float,
    max_days: float,
    exit_days: float,
    weight: float,
) -> pd.DataFrame:
    """Cash-and-carry daté, un actif : à chaque décision, garder le contrat tenu tant que sa
    base reste >= ``exit`` et qu'il reste plus de ``exit_days`` jours ; sinon choisir le
    contrat (entre ``min_days`` et ``max_days`` jours) à la base la plus haute, s'il dépasse
    ``enter``. Renvoie le poids du COURT par contrat (le comptant porte la somme)."""
    if exit > enter:
        raise ValueError("le seuil de sortie doit être <= au seuil d'entrée")
    cols = list(futs.columns)
    sv = spot.reindex(at).to_numpy(dtype="float64")
    fv = futs.reindex(index=at).to_numpy(dtype="float64")
    out = np.zeros(fv.shape)
    held: int | None = None
    for i, t in enumerate(at):
        if held is not None:
            e = expiries[cols[held]]
            left = (e - t) / pd.Timedelta(days=1)
            b = annualized_basis(fv[i, held], sv[i], t, e)
            if left < exit_days or not b >= exit:
                held = None
        if held is None:
            best, best_b = None, enter
            for j, c in enumerate(cols):
                left = (expiries[c] - t) / pd.Timedelta(days=1)
                if not min_days <= left <= max_days:
                    continue
                b = annualized_basis(fv[i, j], sv[i], t, expiries[c])
                if b > best_b:
                    best, best_b = j, b
            held = best
        if held is not None:
            out[i, held] = weight
    return pd.DataFrame(out, index=at, columns=cols)


def venue_spread_state(
    fund_a_h: pd.Series,
    fund_b_h: pd.Series,
    window_h: int,
    enter_ann: float,
    exit_ann: float,
) -> pd.Series:
    """Écart de funding entre deux plateformes (H-027), par barre horaire.

    ``fund_*_h`` : funding payé dans chaque barre (somme des règlements, 0 sans règlement).
    Écart annualisé = (somme A − somme B) sur les ``window_h`` dernières barres × 8760 /
    ``window_h``. On entre quand |écart| dépasse ``enter_ann`` et on sort quand il passe
    sous ``exit_ann`` ou change de signe. Sortie : +1 = court A et long B, −1 = l'inverse.
    """
    a = fund_a_h.fillna(0.0).rolling(window_h, min_periods=window_h).sum()
    b = fund_b_h.reindex(fund_a_h.index).fillna(0.0).rolling(window_h, min_periods=window_h).sum()
    spread = ((a - b) * HOURS_PER_YEAR / window_h).to_numpy()
    out = np.zeros(len(spread))
    cur = 0.0
    for i, x in enumerate(spread):
        if np.isnan(x):
            cur = 0.0
        elif cur == 0.0 and abs(x) > enter_ann:
            cur = float(np.sign(x))
        elif cur != 0.0 and (abs(x) < exit_ann or np.sign(x) != cur):
            cur = 0.0
        out[i] = cur
    return pd.Series(out, index=fund_a_h.index)


def listing_shorts(
    close: pd.DataFrame,
    listed_after: pd.Timestamp,
    delay_h: int = 72,
    hold_h: int = 720,
    stop_up: float = 0.30,
    cap: float = 0.10,
    vol_budget: float = 0.25,
    gross_max: float = 1.0,
    min_weight: float = 0.005,
) -> pd.DataFrame:
    """Ventes des nouvelles cotations (H-029) : poids horaires, négatifs.

    Un contrat dont la première barre est >= ``listed_after`` est vendu à la clôture de la
    barre d'âge ``delay_h`` (heures depuis la première barre), au poids
    min(``cap``, ``vol_budget`` / vol annualisée des rendements horaires depuis la cotation,
    168 h au plus), réduit à la place restante sous ``gross_max`` (positions déjà ouvertes
    servies d'abord). Sortie décidée à la première clôture qui dépasse le prix d'entrée de
    ``stop_up``, à la première heure sans barre (retrait de la cote), sinon après ``hold_h``
    heures. Une seule entrée par contrat. Chaque poids à t n'utilise que les clôtures <= t.
    """
    idx = close.index
    n = len(idx)
    arr = close.to_numpy(dtype="float64")
    listed = np.isfinite(arr)
    r = close.pct_change(fill_method=None)
    vol = (r.rolling(168, min_periods=48).std() * float(np.sqrt(HOURS_PER_YEAR))).to_numpy()
    first = listed.argmax(axis=0)
    events: list[tuple[int, int, int, float]] = []
    for j in range(arr.shape[1]):
        if not listed[:, j].any() or idx[first[j]] < listed_after:
            continue
        e = int(first[j]) + delay_h
        if e >= n or not np.isfinite(arr[e, j]) or not np.isfinite(vol[e, j]) or vol[e, j] <= 0:
            continue
        end = min(e + hold_h, n)
        seg = arr[e + 1 : end, j]
        out = ~np.isfinite(seg) | (seg >= arr[e, j] * (1 + stop_up))
        x = e + 1 + int(out.argmax()) if out.any() else end
        events.append((e, x, j, min(cap, vol_budget / float(vol[e, j]))))
    w = np.zeros(arr.shape)
    gross = np.zeros(n)
    for e, x, j, wn in sorted(events):
        wj = min(wn, gross_max - gross[e])
        if wj < min_weight:
            continue
        w[e:x, j] = -wj
        gross[e:x] += wj
    return pd.DataFrame(w, index=idx, columns=close.columns)


def listing_positions(
    close: pd.DataFrame,
    high: pd.DataFrame,
    open_: pd.DataFrame,
    listed_after: pd.Timestamp,
    delay_h: int = 72,
    hold_h: int = 720,
    stop_up: float = 0.30,
    cap: float = 0.05,
    vol_budget: float = 0.125,
    gross_max: float = 0.5,
    stop_slip: float = 0.005,
    min_weight: float = 0.005,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ventes des nouvelles cotations avec ordre stop réel (H-031).

    Renvoie ``held`` (poids tenus pendant chaque barre, négatifs) et ``ret`` (rendement de
    chaque contrat dans la barre, clôture à clôture, sauf dans la barre où le stop se
    déclenche : de la clôture précédente au prix de remplissage).

    Décision d'entrée à la clôture de la barre d'âge ``delay_h`` (e), exécution à la clôture
    de e + 1 (prix d'entrée), exposition à partir de la barre e + 2 (règle 3). Un ordre stop
    d'achat est posé à entrée × (1 + ``stop_up``) : si le plus haut d'une barre l'atteint, la
    position est rachetée dans cette barre à max(stop, ouverture) × (1 + ``stop_slip``).
    Sinon sortie décidée après ``hold_h`` heures (exécutée à la clôture suivante), ou à la
    dernière barre cotée. Poids : min(``cap``, ``vol_budget`` / vol depuis la cotation),
    réduit à la place restante sous ``gross_max``. ``held`` à t n'utilise que les données
    < t ; ``ret`` à t utilise la barre t.
    """
    idx = close.index
    n, k = close.shape
    c = close.to_numpy(dtype="float64")
    hi = high.reindex_like(close).to_numpy(dtype="float64")
    op = open_.reindex_like(close).to_numpy(dtype="float64")
    listed = np.isfinite(c)
    vol = (
        close.pct_change(fill_method=None).rolling(168, min_periods=48).std()
        * float(np.sqrt(HOURS_PER_YEAR))
    ).to_numpy()
    ret = close.ffill().pct_change(fill_method=None).fillna(0.0).to_numpy(copy=True)
    first = listed.argmax(axis=0)
    # (décision e, fin de décision x, première barre tenue a, dernière barre tenue b, j, w)
    events: list[tuple[int, int, int, int, int, float]] = []
    for j in range(k):
        if not listed[:, j].any() or idx[first[j]] < listed_after:
            continue
        e = int(first[j]) + delay_h
        if e + 1 >= n or not np.isfinite(c[e, j]) or not np.isfinite(vol[e, j]) or vol[e, j] <= 0:
            continue
        a, b, x = e + 2, min(e + hold_h + 1, n - 1), e + hold_h
        if not np.isfinite(c[e + 1, j]):  # retiré avant l'exécution : rien n'est tenu
            b, x = a - 1, e + 1
        else:
            stop = c[e + 1, j] * (1 + stop_up)
            for t in range(a, b + 1):
                if not np.isfinite(c[t, j]):  # retrait de la cote : soldé à la dernière clôture
                    b = x = t - 1
                    break
                if hi[t, j] >= stop:
                    o = op[t, j] if np.isfinite(op[t, j]) else stop
                    ret[t, j] = max(stop, o) * (1 + stop_slip) / c[t - 1, j] - 1
                    b = x = t
                    break
        events.append((e, x, a, b, j, min(cap, vol_budget / float(vol[e, j]))))
    held = np.zeros((n, k))
    gross = np.zeros(n)
    for e, x, a, b, j, wn in sorted(events):
        wj = min(wn, gross_max - gross[e])
        if wj < min_weight:
            continue
        held[a : b + 1, j] = -wj
        gross[e : max(x, e + 1)] += wj
    return (
        pd.DataFrame(held, index=idx, columns=close.columns),
        pd.DataFrame(ret, index=idx, columns=close.columns),
    )
