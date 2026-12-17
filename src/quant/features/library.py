"""Bibliothèque de features causales (FR-FEAT-01).

Panel attendu : index ts (UTC, début de barre 1 min, trié), colonnes ``close`` et selon
la feature ``funding_rate`` (dernier taux connu à t), ``perp_close`` (perpétuel),
``lead_close`` (actif meneur, BTC pour ETH). La valeur à t utilise la clôture de t,
connue à la fin de la barre : la décision se prend à la clôture de t (règle 3).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant.features.registry import feature


def _logret(close: pd.Series, h: int) -> pd.Series:
    return np.log(close / close.shift(h))


def _frame(s: pd.Series) -> pd.DataFrame:
    return s.to_frame("")


@feature("ret", h=1)
def ret(p: pd.DataFrame, h: int) -> pd.DataFrame:
    """Rendement log sur les h dernières minutes."""
    return _frame(_logret(p["close"], h))


@feature("vol_ewma", halflife=60)
def vol_ewma(p: pd.DataFrame, halflife: int) -> pd.DataFrame:
    """Volatilité 1 min EWMA (racine de la moyenne exponentielle des r²)."""
    r = _logret(p["close"], 1)
    return _frame(np.sqrt((r**2).ewm(halflife=halflife, adjust=False, ignore_na=True).mean()))


@feature("ret_z", h=30, window=1440)
def ret_z(p: pd.DataFrame, h: int, window: int) -> pd.DataFrame:
    """Rendement sur h minutes normalisé par sa moyenne et son écart-type glissants passés."""
    r = _logret(p["close"], h)
    m = r.rolling(window, min_periods=window // 2).mean()
    s = r.rolling(window, min_periods=window // 2).std()
    return _frame((r - m) / s)


@feature("vol_z", halflife=60, window=10080)
def vol_z(p: pd.DataFrame, halflife: int, window: int) -> pd.DataFrame:
    """Volatilité EWMA relative à sa moyenne glissante (log)."""
    v = np.log(vol_ewma(p, halflife)[""].replace(0, np.nan))
    m = v.rolling(window, min_periods=window // 2).mean()
    s = v.rolling(window, min_periods=window // 2).std()
    return _frame((v - m) / s)


@feature("hour_fourier", k=3)
def hour_fourier(p: pd.DataFrame, k: int) -> pd.DataFrame:
    """Heure UTC encodée en Fourier : sin et cos de 2πj·h/24, j = 1..k."""
    idx = pd.DatetimeIndex(p.index)
    h = (idx.hour + idx.minute / 60).to_numpy()
    cols = {}
    for j in range(1, k + 1):
        cols[f"sin{j}"] = np.sin(2 * np.pi * j * h / 24)
        cols[f"cos{j}"] = np.cos(2 * np.pi * j * h / 24)
    return pd.DataFrame(cols, index=p.index)


@feature("dow_fourier", k=2)
def dow_fourier(p: pd.DataFrame, k: int) -> pd.DataFrame:
    """Jour de semaine (et heure) encodé en Fourier sur une période de 7 jours."""
    idx = pd.DatetimeIndex(p.index)
    d = (idx.day_of_week + idx.hour / 24).to_numpy()
    cols = {}
    for j in range(1, k + 1):
        cols[f"sin{j}"] = np.sin(2 * np.pi * j * d / 7)
        cols[f"cos{j}"] = np.cos(2 * np.pi * j * d / 7)
    return pd.DataFrame(cols, index=p.index)


@feature("funding", needs=("funding_rate",), days=30)
def funding(p: pd.DataFrame, days: int) -> pd.DataFrame:
    """Dernier taux de funding connu et son z-score sur les ``days`` derniers jours.

    Chaque taux est pondéré par sa durée de validité (série minute reportée).
    """
    f = p["funding_rate"]
    w = days * 1440
    m = f.rolling(w, min_periods=w // 3).mean()
    s = f.rolling(w, min_periods=w // 3).std()
    return pd.DataFrame({"rate": f, "z": (f - m) / s}, index=p.index)


@feature("basis", needs=("close", "perp_close"), window=1440)
def basis(p: pd.DataFrame, window: int) -> pd.DataFrame:
    """Écart log perpétuel/spot et son z-score glissant."""
    b = np.log(p["perp_close"] / p["close"])
    m = b.rolling(window, min_periods=window // 2).mean()
    s = b.rolling(window, min_periods=window // 2).std()
    return pd.DataFrame({"level": b, "z": (b - m) / s}, index=p.index)


@feature("lead_ret", needs=("close", "lead_close"), h=5)
def lead_ret(p: pd.DataFrame, h: int) -> pd.DataFrame:
    """Lead-lag : rendement passé du meneur (BTC) et écart avec celui de l'actif."""
    lr = _logret(p["lead_close"], h)
    return pd.DataFrame({"lead": lr, "gap": lr - _logret(p["close"], h)}, index=p.index)


@feature("macro_drift", needs=("close", "macro_age"), window=30, days=10)
def macro_drift(p: pd.DataFrame, window: int, days: int) -> pd.DataFrame:
    """Mouvement des ``window`` premières minutes après une annonce macro, en z-score.

    Défini seulement à la barre ``window`` minutes après l'annonce (NaN ailleurs) ;
    normalisé par l'écart-type des rendements sur ``window`` minutes des ``days`` jours
    précédents, mesuré avant l'annonce.
    """
    r = _logret(p["close"], window)
    s = r.rolling(days * 1440, min_periods=days * 480).std().shift(window)
    at = p["macro_age"] == window
    return _frame((r / s).where(at))


@feature("crowd", needs=("ls_accounts", "oi"), days=30, oi_h=240)
def crowd(p: pd.DataFrame, days: int, oi_h: int) -> pd.DataFrame:
    """Positionnement de la foule : z-score du ratio comptes longs/courts (log) sur ``days``
    jours, et variation de l'intérêt ouvert (en contrats, pas en dollars, pour ne pas
    mesurer le prix) sur ``oi_h`` minutes en z-score."""
    w = days * 1440
    ls = np.log(p["ls_accounts"])
    ls_z = (ls - ls.rolling(w, min_periods=w // 3).mean()) / ls.rolling(w, min_periods=w // 3).std()
    oi = _logret(p["oi"], oi_h)
    oi_z = (oi - oi.rolling(w, min_periods=w // 3).mean()) / oi.rolling(w, min_periods=w // 3).std()
    return pd.DataFrame({"ls_z": ls_z, "oi_z": oi_z}, index=p.index)


def _z(x: pd.Series, w: int) -> pd.Series:
    m = x.rolling(w, min_periods=w // 3).mean()
    s = x.rolling(w, min_periods=w // 3).std()
    return (x - m) / s


@feature("taker_flow", needs=("taker_ratio",), window=60, days=30)
def taker_flow(p: pd.DataFrame, window: int, days: int) -> pd.DataFrame:
    """Pression des ordres agresseurs : log du ratio achats/ventes taker moyenné sur
    ``window`` minutes, en z-score sur ``days`` jours (positif = acheteurs agressifs)."""
    x = np.log(p["taker_ratio"]).rolling(window, min_periods=window // 2).mean()
    return pd.DataFrame({"z": _z(x, days * 1440)}, index=p.index)


@feature("smart_gap", needs=("ls_top_positions", "ls_accounts"), days=30)
def smart_gap(p: pd.DataFrame, days: int) -> pd.DataFrame:
    """Écart gros comptes / foule : z-score (log) du ratio long/court en positions des
    meilleurs traders moins celui du ratio en comptes de tous les traders. Positif = les
    gros comptes sont plus acheteurs que la foule."""
    w = days * 1440
    top = _z(np.log(p["ls_top_positions"]), w)
    crowd_z = _z(np.log(p["ls_accounts"]), w)
    return pd.DataFrame({"gap": top - crowd_z}, index=p.index)


@feature("oi_price", needs=("close", "oi"), h=240, days=30)
def oi_price(p: pd.DataFrame, h: int, days: int) -> pd.DataFrame:
    """Prix et intérêt ouvert : produit des z-scores de leurs variations sur ``h`` minutes.
    Positif quand le mouvement est porté par de nouvelles positions (hausse + OI en hausse,
    ou baisse + OI en baisse = fin de liquidation), négatif sinon (rachat de courts,
    nouvelles ventes à découvert)."""
    w = days * 1440
    zr = _z(_logret(p["close"], h), w)
    zo = _z(_logret(p["oi"], h), w)
    return pd.DataFrame({"dir": zr * zo, "ret_z": zr, "oi_z": zo}, index=p.index)


@feature("hour_drift", h=240, days=60)
def hour_drift(p: pd.DataFrame, h: int, days: int) -> pd.DataFrame:
    """Saisonnalité des rendements : moyenne, sur les ``days`` jours précédents, du rendement
    des ``h`` minutes qui suivaient la même heure de la journée, divisée par son écart-type
    (t-stat). Causal : le rendement parti à t - k jours est terminé à t si h <= 1440, k >= 1."""
    if h > 1440:
        raise ValueError("h doit être <= 1440 minutes")
    r = _logret(p["close"], h)
    shifted = [r.shift(k * 1440 - h) for k in range(1, days + 1)]
    m = pd.concat(shifted, axis=1)
    n = m.notna().sum(axis=1)
    mean = m.mean(axis=1)
    sd = m.std(axis=1)
    t = (mean / sd * np.sqrt(n)).where(n >= days // 2)
    return pd.DataFrame({"t": t}, index=p.index)
