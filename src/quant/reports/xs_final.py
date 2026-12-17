"""Bloc final du modèle panel, lu mois par mois (T-10.5, règle 6 amendée le 17/12/2026).

Chaque mois se lit une seule fois, dans l'ordre, après inscription au registre. Le modèle
est réentraîné sur tout ce qui précède le mois (recherche + mois déjà révélés), avec une
conception figée : mêmes features, mêmes hyperparamètres, même portefeuille. Les données
sont tronquées à la fin du mois avant tout calcul : rien d'un mois non lu n'est chargé.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from quant import settings
from quant.lab import final, metrics, trials
from quant.lab.split import final_block_start
from quant.reports import xs_model as xm
from quant.xs import model, portfolio

DESIGN: dict[str, Any] = {
    "model": "hgb",
    "horizon_h": 24,
    "top": 50,
    "rebalance_h": 8,
    "gross": 2.0,
    "cap": 0.10,
    "buffer": 0.005,
}


def months() -> list[str]:
    """Mois du bloc final, du premier (partiel) au dernier mois de la période."""
    start = final_block_start()
    last = settings.instruments().period.end
    out, m = [], start.strftime("%Y-%m")
    while m <= last:
        out.append(m)
        m = (pd.Period(m, "M") + 1).strftime("%Y-%m")
    return out


def bounds(month: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    first = pd.Timestamp(f"{month}-01", tz="UTC")
    return max(first, final_block_start()), first + pd.offsets.MonthBegin(1)


def check_order(month: str, opened: set[str]) -> None:
    ms = months()
    if month not in ms:
        raise final.FinalBlockLocked(f"{month} hors du bloc final ({ms[0]} → {ms[-1]})")
    missing = [m for m in ms[: ms.index(month)] if m not in opened]
    if missing:
        raise final.FinalBlockLocked(f"lire d'abord {missing[0]} : lecture dans l'ordre")


def run_month(
    month: str, *, confirm: bool, progress: Callable[[str], None] = print
) -> dict[str, Any]:
    opened = {str(o.get("mois")) for o in final.openings(xm.HYPOTHESIS) if o.get("mois")}
    check_order(month, opened)
    cfg = {**DESIGN, "mois": month, "protocole": "mensuel, conception figee"}
    tid = final.unlock(xm.HYPOTHESIS, cfg, confirm=confirm)  # inscrit AVANT lecture
    try:
        res = _evaluate(month, tid, progress)
    except Exception:
        trials.finish(tid, "failed")
        raise
    trials.finish(tid, "done", sharpe_net=res["limite"]["sharpe"], n_trades=res["decisions"])
    xm.OUT.mkdir(parents=True, exist_ok=True)
    (xm.OUT / f"final-{month}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    return res


def _evaluate(month: str, tid: str, progress: Callable[[str], None]) -> dict[str, Any]:
    start, end = bounds(month)
    h, rb = int(DESIGN["horizon_h"]), int(DESIGN["rebalance_h"])
    ds = xm.build_dataset(int(DESIGN["top"]), end, rb)
    y, y_ic = xm.labels(ds, h)
    ts = ds.X.index.get_level_values("ts")
    cutoff = start - pd.Timedelta(hours=h + 2)
    tr = (ts <= cutoff) & y.notna().to_numpy()
    te = ts > cutoff
    m = xm.MODELS[str(DESIGN["model"])]()
    m.fit(ds.X[tr].to_numpy(), y[tr].to_numpy())
    pred = pd.Series(m.predict(ds.X[te].to_numpy()), index=ds.X.index[te], name="pred")
    progress(
        f"{month} : modèle entraîné sur {int(tr.sum()):,} lignes jusqu'au {cutoff:%Y-%m-%d %H:%M}"
    )
    target = xm.target_and_weights(
        ds, pred, h, rb, float(DESIGN["gross"]), float(DESIGN["cap"]), float(DESIGN["buffer"])
    )
    costs = settings.load_costs().venues["binance_um"]
    taker = costs.taker_bp + costs.half_spread_bp + costs.slippage_bp
    p = ds.p
    sims = {
        "limite": portfolio.simulate_limit(
            target, p["close"], p["high"], p["low"], ds.fe, costs.maker_bp, taker
        ),
        "taker": portfolio.simulate(target, p["close"], ds.fe, taker),
    }
    pred_m = pred[pred.index.get_level_values("ts") >= start]
    ic = model.rank_ic(pred_m, y_ic)
    out: dict[str, Any] = {
        "trial_id": tid,
        "mois": month,
        "debut": str(start),
        "fin": str(end),
        "decisions": int(pred_m.index.get_level_values("ts").nunique()),
        "ic_mean": round(float(ic.mean()), 4) if len(ic) else None,
        "ic_positive_share": round(float((ic > 0).mean()), 3) if len(ic) else None,
        "research_reference": _reference(),
    }
    for lvl, sim in sims.items():
        sim = sim[(sim.index >= start) & (sim.index < end)]
        d = xm.daily(sim["net"])
        rep = metrics.evaluate(d, 365, 1)
        out[lvl] = {
            "return": round(float(np.prod(1 + d.to_numpy()) - 1), 4),
            "sharpe": round(rep.sharpe_annual, 2),
            "max_drawdown": round(rep.max_drawdown, 4),
            "gross": round(float(sim["gross"].sum()), 4),
            "cost": round(float(sim["cost"].sum()), 4),
            "funding": round(float(sim["funding"].sum()), 4),
            "days": len(d),
            "daily": {
                f"{k:%Y-%m-%d}": round(float(v), 5)
                for k, v in zip(pd.DatetimeIndex(d.index), d.to_numpy(), strict=True)
            },
        }
        if "filled" in sim:
            out[lvl]["fill_rate"] = round(float(sim["filled"].sum() / sim["turnover"].sum()), 3)
    ref = out["research_reference"]
    if ref:
        r = out["limite"]["return"]
        out["limite"]["percentile_vs_research"] = round(
            float(np.mean(np.array(ref["monthly_returns"]) <= r)), 3
        )
    progress(
        f"{month} : rendement limite {out['limite']['return']:+.2%}, taker "
        f"{out['taker']['return']:+.2%}, IC {out['ic_mean']}"
    )
    return out


def _reference() -> dict[str, Any] | None:
    """Rendements mensuels de la partie recherche (même conception, limite simulée)."""
    path = xm.OUT / "courbes-t104-tampon0.005.csv"
    if not path.exists():
        return None
    eq = pd.read_csv(path, index_col=0, parse_dates=True)["hgb_h24_limite"].dropna()
    mret = eq.resample("ME").last().pct_change().dropna()
    return {
        "monthly_mean": round(float(mret.mean()), 4),
        "monthly_std": round(float(mret.std()), 4),
        "share_negative": round(float((mret < 0).mean()), 3),
        "monthly_returns": [round(float(v), 4) for v in mret],
    }
