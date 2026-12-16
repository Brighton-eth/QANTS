"""Contrôle qualité des barres 1 min (FR-QA-01 à 03).

Fonctions pures sur DataFrame ; ``run`` lit le stockage et écrit data/reports/quality.json.
Statuts : « bloquant » (doublons, erreurs OHLC), « attention » (couverture < 99,9 % ou pics
suspects), « ok ». Les mouvements extrêmes à fort volume sont de vrais événements : recensés,
jamais supprimés.
"""

from __future__ import annotations

import json
from typing import Any, Literal

import numpy as np
import pandas as pd

from quant import settings
from quant.data import store

MIN = pd.Timedelta(minutes=1)
Status = Literal["ok", "attention", "bloquant"]


def gaps(ts: pd.Series, forex: bool) -> pd.DataFrame:
    """Épisodes de minutes manquantes ; pour le forex, week-ends et fêtes exclus (FR-QA-02)."""
    d = ts.diff()
    idx = np.flatnonzero(d > MIN)
    g = pd.DataFrame(
        {
            "start": ts.iloc[idx - 1].to_numpy() + MIN,
            "end": ts.iloc[idx].to_numpy(),
            "minutes": (d.iloc[idx].dt.total_seconds() // 60 - 1).astype(int).to_numpy(),
        }
    )
    if forex and len(g):
        start = pd.to_datetime(g["start"], utc=True)
        end = pd.to_datetime(g["end"], utc=True)
        weekend = (
            (start.dt.day_of_week == 4)
            & (start.dt.hour >= 20)
            & (end.dt.day_of_week == 6)
            & (g["minutes"] > 2000)
        )
        holiday = ((start.dt.month == 12) & (start.dt.day >= 24)) | (
            (start.dt.month == 1) & (start.dt.day <= 2)
        )
        g = g[~(weekend | (holiday & (g["minutes"] > 60)))]
    return g.reset_index(drop=True)


def status(r: dict[str, Any]) -> Status:
    if r["duplicates"] or r["ohlc_errors"]:
        return "bloquant"
    if r["coverage"] < 0.999 or r["suspect_spikes"] > 0:
        return "attention"
    return "ok"


def check_bars(df: pd.DataFrame, name: str, forex: bool) -> dict[str, Any]:
    """Rapport qualité d'un instrument (schéma de quality.json de la phase 1)."""
    dup = int(df["ts"].duplicated().sum())
    df = df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    ts = df["ts"]

    all_gaps = gaps(ts, forex=False)
    real_gaps = gaps(ts, forex=forex)
    closed = int(all_gaps["minutes"].sum() - real_gaps["minutes"].sum())
    span = int((ts.iloc[-1] - ts.iloc[0]) / MIN) + 1
    expected = span - closed if forex else span
    missing = int(real_gaps["minutes"].sum())
    coverage = 1 - missing / expected

    o, h, lo, c = (df[k] for k in ("open", "high", "low", "close"))
    ohlc_bad = int(
        ((h < np.maximum(o, c) - 1e-12) | (lo > np.minimum(o, c) + 1e-12) | (lo <= 0)).sum()
    )

    # Mouvements extrêmes : |r| > 10 écarts-types de la volatilité des 60 min précédentes.
    r = np.log(c).diff()
    sig = r.rolling(60, min_periods=30).std().shift(1)
    sig = sig.clip(lower=0.1 * sig.median())
    z = r / sig
    out_idx = z.index[(z.abs() > 10).fillna(False)]
    outliers = [
        {
            "ts": df.loc[i, "ts"].isoformat(),
            "ret_pct": round(float(r[i]) * 100, 3),
            "z": round(float(z[i]), 1),
        }
        for i in out_idx
    ]
    outliers.sort(key=lambda x: -abs(float(x["ret_pct"])))

    # Pics suspects : saut extrême aussitôt annulé, sur volume anormalement faible.
    # Diagnostic de données (pas une feature) : la lecture de t+1 est voulue.
    nxt = r.shift(-1)
    vol_med = df["volume"].rolling(1440, min_periods=60).median().shift(1)
    suspect = (
        (z.abs() > 10)
        & (np.sign(nxt) == -np.sign(r))
        & (nxt.abs() > 0.8 * r.abs())
        & (df["volume"] < 0.2 * vol_med)
    ).fillna(False)
    suspects = [
        {"ts": df.loc[i, "ts"].isoformat(), "ret_pct": round(float(r[i]) * 100, 3)}
        for i in df.index[suspect]
    ]

    monthly = df.set_index("ts").resample("MS").size()
    days = pd.DatetimeIndex(monthly.index).days_in_month
    mon_cov = None if forex else (monthly / (days * 1440)).round(5)
    top = real_gaps.sort_values("minutes", ascending=False).head(8)

    res: dict[str, Any] = {
        "instrument": name,
        "type": "forex" if forex else "crypto",
        "first": ts.iloc[0].isoformat(),
        "last": ts.iloc[-1].isoformat(),
        "bars": len(df),
        "expected": expected,
        "coverage": round(coverage, 6),
        "missing_minutes": missing,
        "gap_episodes": len(real_gaps),
        "gaps_over_60min": int((real_gaps["minutes"] > 60).sum()),
        "duplicates": dup,
        "ohlc_errors": ohlc_bad,
        "extreme_moves": len(outliers),
        "extreme_top": outliers[:5],
        "suspect_spikes": len(suspects),
        "suspects": suspects[:20],
        "zero_volume_bars": None if forex else int((df["volume"] == 0).sum()),
        "top_gaps": [
            {"start": pd.Timestamp(s).isoformat(), "minutes": int(m)}
            for s, m in zip(top["start"], top["minutes"], strict=True)
        ],
        "monthly_bars": {
            pd.Timestamp(str(k)).strftime("%Y-%m"): int(v) for k, v in monthly.items()
        },
        "monthly_coverage": None
        if mon_cov is None
        else {pd.Timestamp(str(k)).strftime("%Y-%m"): float(v) for k, v in mon_cov.items()},
    }
    res["status"] = status(res)
    return res


def check_funding_df(f: pd.DataFrame, name: str) -> dict[str, Any]:
    d = f["ts"].diff().dt.total_seconds() / 3600
    abnormal = int(((d - f["interval_h"].shift(1)).abs() > 0.1).sum())
    return {
        "instrument": name,
        "payments": len(f),
        "first": f["ts"].iloc[0].isoformat(),
        "last": f["ts"].iloc[-1].isoformat(),
        "abnormal_intervals": abnormal,
        "intervals_h": sorted(int(x) for x in f["interval_h"].unique()),
    }


def instrument_status(symbol: str) -> Status | None:
    """Statut du dernier rapport, None si l'instrument n'a pas été contrôlé (FR-QA-04)."""
    p = settings.REPORTS / "quality.json"
    if not p.exists():
        return None
    for r in json.loads(p.read_text())["instruments"]:
        if r["instrument"] == symbol:
            s: Status = r["status"]
            return s
    return None


def run() -> dict[str, Any]:
    cfg = settings.instruments()
    rep: dict[str, Any] = {"instruments": [], "funding": []}
    for inst in cfg.instruments:
        if not store.has_bars(inst.symbol, venue=inst.venue):
            continue
        rep["instruments"].append(
            check_bars(
                store.read_bars(inst.symbol, venue=inst.venue), inst.symbol, inst.kind == "forex"
            )
        )
        if inst.perp and store.has_bars(inst.symbol, venue="binance_um"):
            um = store.read_bars(inst.symbol, venue="binance_um")
            rep["instruments"].append(check_bars(um, f"{inst.symbol}-PERP", forex=False))
        if inst.funding and store.has_funding(inst.symbol):
            rep["funding"].append(check_funding_df(store.read_funding(inst.symbol), inst.symbol))
    settings.ensure_dirs()
    (settings.REPORTS / "quality.json").write_text(json.dumps(rep, indent=1))
    return rep
