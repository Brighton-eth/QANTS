"""Parcours illustré du modèle panel E1 : meilleures et pires positions, avec le pourquoi.

Illustration seulement, pas un essai : la configuration E1 (variante « neutre ») est
rejouée telle quelle, sans rien ajuster. Les données sont tronquées à la fin du dernier
mois DÉJÀ lu du bloc final (celui dont le rapport ``final-AAAA-MM-neutre.json`` existe) :
aucun mois fermé n'est chargé (règle 6).

Prédictions : walk-forward trimestriel 2023 → début du bloc final (comme la recherche),
puis réentraînement mensuel sur les mois lus (comme ``quant xs final``).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from quant import settings
from quant.lab.split import final_block_start
from quant.reports import xs_final
from quant.reports import xs_model as xm
from quant.xs import model, portfolio
from quant.xs.trades import attribution, episodes, position_pnl

OUT = xm.OUT / "parcours"
VARIANT = "neutre"
CONTEXT_H = 72  # heures de prix affichées avant l'entrée et après la sortie


def last_read_month(variant: str = VARIANT) -> str:
    """Dernier mois du bloc final lu pour la variante (rapport publié)."""
    pat = re.compile(rf"final-(\d{{4}}-\d{{2}})-{variant}\.json$")
    got = sorted(m.group(1) for p in xm.OUT.glob("final-*.json") if (m := pat.search(p.name)))
    if not got:
        raise FileNotFoundError(f"aucun mois lu pour la variante {variant}")
    return got[-1]


def folds(end: pd.Timestamp) -> list[model.Fold]:
    start = final_block_start()
    out = model.quarterly_folds(pd.Timestamp("2023-01-01", tz="UTC"), start)
    m = start.strftime("%Y-%m")
    while (b := xs_final.bounds(m))[0] < end:
        out.append(model.Fold(*b))
        m = (pd.Period(m, "M") + 1).strftime("%Y-%m")
    return out


def run(n: int = 4, progress: Callable[[str], None] = print) -> dict[str, Any]:
    dsg = xs_final.design(VARIANT)
    last = last_read_month()
    end = xs_final.bounds(last)[1]
    h, rb = int(dsg["horizon_h"]), int(dsg["rebalance_h"])
    ds = xm.build_dataset(int(dsg["top"]), end, rb)
    y, _ = xm.labels(ds, h)
    ts = ds.X.index.get_level_values("ts")
    preds, fitted = [], []
    for f in folds(end):
        cutoff = f.test_start - pd.Timedelta(hours=h + 2)
        tr = (ts <= cutoff) & y.notna().to_numpy()
        te = (ts >= f.test_start) & (ts < f.test_end)
        m = xm.MODELS[str(dsg["model"])]()
        m.fit(ds.X[tr].to_numpy(), y[tr].to_numpy())
        preds.append(pd.Series(m.predict(ds.X[te].to_numpy()), index=ds.X.index[te]))
        fitted.append((f, m))
        progress(f"pli {f.test_start:%Y-%m-%d} → {f.test_end:%Y-%m-%d} : {int(tr.sum()):,} lignes")
    pred = pd.concat(preds).rename("pred")
    target = xm.target_and_weights(
        ds, pred, h, rb, float(dsg["gross"]), float(dsg["cap"]), float(dsg["buffer"]),
        neutralize=True,
    )  # fmt: skip
    scores = _final_scores(ds, pred, h, rb)
    costs = settings.load_costs().venues["binance_um"]
    taker = costs.taker_bp + costs.half_spread_bp + costs.slippage_bp
    pp = position_pnl(target, ds.p["close"], ds.fe, taker)
    ep = episodes(pp)
    ep = ep[ep["start"] >= pd.Timestamp("2023-01-01", tz="UTC")].reset_index(drop=True)
    progress(f"{len(ep):,} épisodes, net total {ep['net'].sum():+.2%} du capital (taker)")

    best = ep.nlargest(n, "net")
    worst = ep.nsmallest(n, "net")
    # meilleur court : l'edge 2023-25 vient de la jambe courte, il faut la voir gagner aussi
    shorts = ep[(ep["side"] == "court") & ~ep.index.isin(best.index)]
    best = pd.concat([best, shorts.nlargest(1, "net")])
    cols = list(ds.X.columns)
    cases = []
    for kind, sel in (("gain", best), ("perte", worst)):
        for _, e in sel.iterrows():
            cases.append(_case(kind, e, ds, pred, scores, target, fitted, cols))
    stats = {
        "episodes": len(ep),
        "net_total": float(ep["net"].sum()),
        "share_positive": float((ep["net"] > 0).mean()),
        "by_side": {
            side: {
                "n": int(len(g)),
                "net": float(g["net"].sum()),
                "funding": float(g["funding"].sum()),
                "win_rate": float((g["net"] > 0).mean()),
                "median_hours": float(g["hours"].median()),
            }
            for side, g in ep.groupby("side")
        },
        "top_decile_share_of_pnl": float(
            ep.nlargest(max(1, len(ep) // 10), "net")["net"].sum() / ep["net"].sum()
        ),
    }
    net_h = pp.net.sum(axis=1)
    check = {
        m: float(np.prod(1 + xm.daily(net_h[(net_h.index >= a) & (net_h.index < b)])) - 1)
        for m in (
            t.strftime("%Y-%m")
            for t in pd.period_range(final_block_start(), end - pd.Timedelta(hours=1), freq="M")
        )
        for a, b in [xs_final.bounds(m)]
    }
    res = {
        "variante": VARIANT,
        "controle_mois_lus_taker": check,
        "design": dsg,
        "dernier_mois_lu": last,
        "fin_donnees": str(end),
        "cout_bp_cote": taker,
        "stats": stats,
        "cases": cases,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "parcours.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str))
    ep.to_csv(OUT / "episodes.csv.gz", index=False)
    return res


def _num(v: Any) -> float:
    return float(v)


def _final_scores(ds: xm.Dataset, pred: pd.Series, h: int, rb: int) -> pd.DataFrame:
    """Scores après lissage et neutralisation (taille, volatilité), comme ``target_and_weights``."""
    sc = portfolio.smooth(pred.unstack("symbol"), max(1, h // rb))
    at = pd.DatetimeIndex(sc.index)
    return portfolio.residualize(
        sc,
        [
            ds.feats["dollar_vol_720h"].reindex(index=at, columns=sc.columns),
            ds.feats["vol_168h"].reindex(index=at, columns=sc.columns).transform(np.log),
        ],
    )


def _case(
    kind: str,
    e: pd.Series,
    ds: xm.Dataset,
    pred: pd.Series,
    scores: pd.DataFrame,
    target: pd.DataFrame,
    fitted: list[tuple[model.Fold, Any]],
    cols: list[str],
) -> dict[str, Any]:
    sym = str(e["symbol"])
    start, stop = pd.Timestamp(e["start"]), pd.Timestamp(e["end"])
    decided = start - pd.Timedelta(hours=2)  # décision à la clôture de t, tenue dès t + 2
    dec_ts = pd.DatetimeIndex(target.index)
    dec_ts = dec_ts[dec_ts <= decided]
    first = dec_ts[-1]
    # décision principale : celle qui a porté le poids le plus fort pendant l'épisode
    during = target.loc[
        (target.index >= first) & (target.index <= stop - pd.Timedelta(hours=2)), sym
    ]
    d0 = during.abs().idxmax() if len(during) else first
    row = pred.xs(d0, level="ts")
    rank = float(row.rank(pct=True).get(sym, np.nan))
    final_rank = float(scores.loc[d0].rank(pct=True).get(sym, np.nan))
    f, m = next((f, m) for f, m in fitted if f.test_start <= d0 < f.test_end)
    x = ds.X.loc[(d0, sym)].to_numpy(dtype="float64")
    contrib = attribution(m, x)
    order = np.argsort(-np.abs(contrib))[:6]
    close = ds.p["close"][sym]
    win = close[(close.index >= start - pd.Timedelta(hours=CONTEXT_H))
                & (close.index <= stop + pd.Timedelta(hours=CONTEXT_H))].dropna()  # fmt: skip
    btc = ds.p["close"]["BTCUSDT"].reindex(win.index)
    w = target[sym].reindex(close.index).ffill().shift(2).fillna(0.0).reindex(win.index)
    feats = {
        k: _num(ds.feats[k].at[d0, sym])
        for k in ("ret_24h", "ret_168h", "funding_72h", "vol_168h", "dollar_vol_720h", "beta_btc")
        if k in ds.feats and pd.notna(ds.feats[k].at[d0, sym])
    }
    p_in, p_out = _num(close.asof(start - pd.Timedelta(hours=1))), _num(close.asof(stop))
    return {
        "kind": kind,
        "symbol": sym,
        "side": e["side"],
        "first_decision": str(first),
        "decision": str(d0),
        "entry_bar": str(start),
        "exit_bar": str(stop),
        "hours": int(e["hours"]),
        "mean_weight": float(e["mean_weight"]),
        "max_weight": float(e["max_weight"]),
        "gross": float(e["gross"]),
        "funding": float(e["funding"]),
        "cost": float(e["cost"]),
        "net": float(e["net"]),
        "price_in": p_in,
        "price_out": p_out,
        "price_move": p_out / p_in - 1,
        "score_rank_pct": rank,
        "final_score_rank_pct": final_rank,
        "weight_at_decision": _num(target.at[d0, sym]),
        "btc_move": _num(btc.asof(stop)) / _num(btc.asof(start - pd.Timedelta(hours=1))) - 1,
        "universe_size": int(row.size),
        "fold": f"{f.test_start:%Y-%m-%d}",
        "period": "bloc final lu" if d0 >= final_block_start() else "recherche (walk-forward)",
        "features_at_decision": feats,
        "drivers": [
            {"feature": cols[i], "rank": float(x[i]), "contribution": float(contrib[i])}
            for i in order
        ],
        "prediction": float(row.get(sym, np.nan)),
        "series": {
            "ts": [f"{t:%Y-%m-%d %H:%M}" for t in win.index],
            "close": [round(float(v), 8) for v in win.to_numpy()],
            "btc": [round(float(v), 2) if pd.notna(v) else None for v in btc.to_numpy()],
            "weight": [round(float(v), 4) for v in w.to_numpy()],
        },
    }
