"""Aperçu statistique exploratoire. Ce n'est PAS une validation de signal : aucun coût,
aucun hors-échantillon. Sert à orienter les fiches d'hypothèses.

Volatilité par heure UTC et jour de semaine, variance ratio de Lo-MacKinlay (12 derniers mois),
funding (part positive, niveau annualisé, extrêmes), volatilité mensuelle.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from quant import settings
from quant.data import store

DAYS_FR = ["Lun", "Mar", "Mer", "Jeu", "Ven", "Sam", "Dim"]


def variance_ratio(r: np.ndarray, q: int) -> tuple[float, float]:
    """VR(q) et statistique z robuste à l'hétéroscédasticité (Lo-MacKinlay 1988)."""
    r = r[~np.isnan(r)]
    n = len(r)
    mu = r.mean()
    var1 = np.sum((r - mu) ** 2) / (n - 1)
    rq = np.convolve(r, np.ones(q), "valid")
    m = q * (n - q + 1) * (1 - q / n)
    vr = (np.sum((rq - q * mu) ** 2) / m) / var1
    dev2 = (r - mu) ** 2
    denom = np.sum(dev2) ** 2
    theta = 0.0
    for j in range(1, q):
        delta = n * np.sum(dev2[j:] * dev2[:-j]) / denom
        theta += (2 * (q - j) / q) ** 2 * delta
    z = (vr - 1) / np.sqrt(theta / n) if theta > 0 else float("nan")
    return float(vr), float(z)


def explore_crypto(sym: str, bars: pd.DataFrame, f: pd.DataFrame) -> dict[str, Any]:
    r = np.log(bars["close"]).diff()
    a = r.abs()
    hour_ratio = (a.groupby(bars["ts"].dt.hour).mean() / a.mean()).round(3)
    dow_ratio = (a.groupby(bars["ts"].dt.day_of_week).mean() / a.mean()).round(3)
    last = bars["ts"] >= bars["ts"].iloc[-1] - pd.Timedelta(days=365)
    rl = r[last].to_numpy()
    vr = []
    for q in (5, 15, 60, 240):
        v, z = variance_ratio(rl, q)
        vr.append({"q": q, "vr": round(v, 4), "z": round(z, 2)})
    monthly = r.groupby(bars["ts"].dt.strftime("%Y-%m")).std() * np.sqrt(525600)
    ann = f["funding_rate"] * (24 * 365 / f["interval_h"])
    fd = f.set_index("ts")["funding_rate"].resample("W").mean() * 3 * 365 * 100
    return {
        "instrument": sym,
        "hour_vol_ratio": [{"hour": int(h), "ratio": float(v)} for h, v in hour_ratio.items()],
        "dow_vol_ratio": [
            {"day": DAYS_FR[int(d)], "ratio": float(v)} for d, v in dow_ratio.items()
        ],
        "variance_ratio_12m": vr,
        "monthly_vol_pct": [
            {"month": str(p), "vol": round(float(v) * 100, 1)} for p, v in monthly.items()
        ],
        "funding": {
            "share_positive": round(float((f["funding_rate"] > 0).mean()), 3),
            "mean_annual_pct": round(float(ann.mean()) * 100, 2),
            "p99_pct": round(float(f["funding_rate"].quantile(0.99)) * 100, 4),
            "p01_pct": round(float(f["funding_rate"].quantile(0.01)) * 100, 4),
            "extremes_over_0_05pct": int((f["funding_rate"].abs() > 0.0005).sum()),
            "weekly_annual_pct": [
                {"week": pd.Timestamp(str(k)).strftime("%Y-%m-%d"), "pct": round(float(v), 2)}
                for k, v in fd.dropna().items()
            ],
        },
    }


def run() -> dict[str, Any]:
    out: dict[str, Any] = {"crypto": []}
    for inst in settings.instruments().of_kind("crypto"):
        if store.has_bars(inst.symbol) and store.funding_path(inst.symbol).exists():
            out["crypto"].append(
                explore_crypto(
                    inst.symbol,
                    store.read_bars(inst.symbol, ["ts", "close"]),
                    store.read_funding(inst.symbol),
                )
            )
    settings.ensure_dirs()
    (settings.REPORTS / "explore.json").write_text(json.dumps(out, indent=1))
    return out
