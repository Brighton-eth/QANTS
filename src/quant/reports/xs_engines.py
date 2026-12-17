"""Moteurs complémentaires au panel, sur la seule partie recherche (règle 6).

H-018 tendance : BTC, ETH et grosses alts (top 12 en volume), signe des rendements sur
24 h à 14 j, taille par volatilité, long ou court. H-019 carry : long comptant, court
perpétuel quand le funding versé sur 72 h dépasse un seuil (top 30 avec paire comptant).
Chaque essai est inscrit au registre avant calcul ; le DSR compte tous les essais.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from quant import settings
from quant.data import xs as xs_data
from quant.data import xs_spot
from quant.lab import metrics, trials
from quant.lab.split import final_block_start
from quant.reports import xs_model as xm
from quant.xs import engines, portfolio

OUT = xm.OUT
EVAL_START = "2022-02-01"
COMPARE_START = "2023-01-01"
REBALANCE_H = 8

TREND: dict[str, Any] = {
    "hypothesis": "H-018",
    "top": 12,
    "lookbacks_h": list(engines.TREND_LOOKBACKS_H),
    "vol_window_h": 168,
    "target_vol": 0.20,
    "cap": 0.5,
    "gross": 2.0,
    "buffer": 0.01,
    "rebalance_h": REBALANCE_H,
    "execution": "marche (taker) + limite simulee",
    "evaluation": f"{EVAL_START} -> debut bloc final",
}

CARRY: dict[str, Any] = {
    "hypothesis": "H-019",
    "top": 30,
    "funding_window_h": xm.FUNDING_WINDOW_H,
    "enter_per_h": 2e-5,
    "exit_per_h": 1e-5,
    "cap": 0.25,
    "budget_spot": 1.0,
    "rebalance_h": REBALANCE_H,
    "execution": "deux jambes au marche (taker), comptant 10 pb + perp 5 pb + spread + glissement",
    "evaluation": f"{EVAL_START} -> debut bloc final",
}


COMBO: dict[str, Any] = {
    "hypothesis": "H-020",
    "moteurs": {
        "panel_E1": "courbes-E1-neutre.csv, hgb_h24_limite",
        "tendance": "rendements-H018-tendance.csv, limite",
        "carry": "rendements-H019-carry.csv, taker",
    },
    "allocation": "parts de capital inverses a la vol des 90 jours precedents, somme 1",
    "window_d": 90,
    "caps": {"carry": 1 / 3},
    "levier_brut_moteurs": {"panel_E1": 2.0, "tendance": 2.0, "carry": 2.0},
    "cout_reallocation": "taker perp",
    "evaluation": f"{COMPARE_START} -> debut bloc final",
}


def _decision_times(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(idx[(idx.hour % REBALANCE_H) == REBALANCE_H - 1])


def _stats(sim: pd.DataFrame, n_trials: int, start: str) -> dict[str, Any]:
    sim = sim[sim.index >= pd.Timestamp(start, tz="UTC")]
    d = xm.daily(sim["net"])
    rep = metrics.evaluate(d, 365, n_trials)
    m = (1 + d).groupby(pd.DatetimeIndex(d.index).strftime("%Y-%m")).prod() - 1
    return {
        "sharpe": round(rep.sharpe_annual, 3),
        "dsr": round(rep.dsr, 3),
        "ann_return": round(float(d.mean() * 365), 4),
        "ann_vol": round(float(d.std() * np.sqrt(365)), 4),
        "max_drawdown": round(rep.max_drawdown, 4),
        "skew_daily": round(_skew(d), 3),
        "worst_month": round(float(m.min()), 4),
        "best_month": round(float(m.max()), 4),
        "sharpe_by_year": xm._sharpe_by_year(d),
        "gross_ann": round(float(xm.daily(sim["gross"]).mean() * 365), 4),
        "funding_ann": round(float(xm.daily(sim["funding"]).mean() * 365), 4),
        "cost_ann": round(float(xm.daily(sim["cost"]).mean() * 365), 4),
        "turnover_daily": round(float(sim["turnover"].sum() / max(len(d), 1)), 3),
    }


def _costs() -> tuple[float, float, float]:
    v = settings.load_costs().venues
    um, sp = v["binance_um"], v["binance_spot"]
    taker = um.taker_bp + um.half_spread_bp + um.slippage_bp
    spot = sp.taker_bp + sp.half_spread_bp + sp.slippage_bp
    return um.maker_bp, taker, spot


def run_trend(n_trials_extra: int = 0, progress: Callable[[str], None] = print) -> dict[str, Any]:
    end = final_block_start()
    p, mask, fund = xm.load_panel(TREND["top"], end)
    idx = pd.DatetimeIndex(p["close"].index)
    fe = portfolio.funding_events(idx, fund)
    data_hash = trials.config_hash({"symbols": list(p["close"].columns), "end": str(end)})
    tid = trials.start("H-018", TREND, data_hash)
    try:
        at = _decision_times(idx)
        s = engines.trend_scores(p["close"], mask, tuple(TREND["lookbacks_h"]))
        vol = engines.realized_vol(p["close"], TREND["vol_window_h"])
        w = engines.trend_weights(
            s.loc[at], vol.loc[at], TREND["target_vol"], TREND["cap"], TREND["gross"]
        )
        w = portfolio.apply_buffer(w, TREND["buffer"])
        maker, taker, _ = _costs()
        n = trials.n_trials() + n_trials_extra
        sims = {
            "taker": portfolio.simulate(w, p["close"], fe, taker),
            "limite": portfolio.simulate_limit(
                w, p["close"], p["high"], p["low"], fe, maker, taker
            ),
        }
        res = _finish_engine(tid, "H-018", TREND, sims, n, w, progress)
        res["exposition_nette_moyenne"] = round(float(w.sum(axis=1).mean()), 3)
        res["part_du_temps_long_btc"] = (
            round(float((w["BTCUSDT"] > 0).mean()), 3) if "BTCUSDT" in w else 0.0
        )
    except Exception:
        trials.finish(tid, "failed")
        raise
    _write("H018-tendance", res, sims)
    return res


def run_carry(n_trials_extra: int = 0, progress: Callable[[str], None] = print) -> dict[str, Any]:
    end = final_block_start()
    p, mask, fund = xm.load_panel(CARRY["top"], end)
    idx = pd.DatetimeIndex(p["close"].index)
    spot_bars = xs_spot.read([c for c in p["close"].columns if xs_spot.spot_symbol(c)])
    spot_bars = {k: b[b["ts"] < end] for k, b in spot_bars.items()}
    spot = xs_data.wide(spot_bars, "close").reindex(idx).reindex(columns=p["close"].columns)
    fe = portfolio.funding_events(idx, fund).reindex(columns=p["close"].columns)
    data_hash = trials.config_hash(
        {"symbols": list(p["close"].columns), "spot": sorted(spot_bars), "end": str(end)}
    )
    tid = trials.start("H-019", CARRY, data_hash)
    try:
        at = _decision_times(idx)
        fund_h = xm.funding_paid_per_hour(fe.fillna(0.0).where(p["close"].notna()))
        ok = mask & spot.notna() & p["close"].notna()
        st = engines.carry_state(
            fund_h.where(ok).loc[at], CARRY["enter_per_h"], CARRY["exit_per_h"]
        )
        w = engines.carry_weights(st, CARRY["cap"], CARRY["budget_spot"])
        _, taker, spot_cost = _costs()
        n = trials.n_trials() + n_trials_extra
        spot_leg = portfolio.simulate(w, spot.fillna(p["close"]), fe * 0.0, spot_cost)
        perp_leg = portfolio.simulate(-w, p["close"], fe, taker)
        both = spot_leg.add(perp_leg)
        sims = {"taker": both}
        res = _finish_engine(tid, "H-019", CARRY, sims, n, w, progress)
        res["positions_moyennes"] = round(float(st.sum(axis=1).mean()), 2)
        res["part_du_temps_investi"] = round(float((st.sum(axis=1) > 0).mean()), 3)
        res["contrats_avec_comptant"] = int(spot.notna().any().sum())
        res["base_ann"] = round(float(xm.daily(both["gross"]).mean() * 365), 4)
    except Exception:
        trials.finish(tid, "failed")
        raise
    _write("H019-carry", res, sims)
    return res


def _finish_engine(
    tid: str,
    hyp: str,
    cfg: dict[str, Any],
    sims: dict[str, pd.DataFrame],
    n: int,
    w: pd.DataFrame,
    progress: Callable[[str], None],
) -> dict[str, Any]:
    res: dict[str, Any] = {"trial_id": tid, "hypothesis": hyp, "config": cfg, "n_trials": n}
    for lvl, sim in sims.items():
        res[lvl] = _stats(sim, n, EVAL_START)
        res[f"{lvl}_depuis_2023"] = _stats(sim, n, COMPARE_START)
    main = "limite" if "limite" in sims else "taker"
    res["principal"] = main
    trials.finish(
        tid, "done", sharpe_net=res[main]["sharpe"], dsr=res[main]["dsr"], n_trades=len(w)
    )
    r = res[main]
    progress(
        f"{hyp} : Sharpe {r['sharpe']} ({main}), rendement {r['ann_return']:.1%}/an, "
        f"perte max {r['max_drawdown']:.1%}, DSR {r['dsr']}"
    )
    return res


def _write(tag: str, res: dict[str, Any], sims: dict[str, pd.DataFrame]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"rapport-{tag}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    start = pd.Timestamp(EVAL_START, tz="UTC")
    curves = {lvl: xm.daily(sim[sim.index >= start]["net"]) for lvl, sim in sims.items()}
    pd.DataFrame(curves).to_csv(OUT / f"rendements-{tag}.csv")


def _skew(d: pd.Series) -> float:
    """Asymétrie des rendements journaliers (positive = gains rares mais gros)."""
    x = d.to_numpy(dtype="float64")
    z = (x - x.mean()) / x.std()
    return float((z**3).mean())


def engine_returns() -> pd.DataFrame:
    """Rendements journaliers nets des trois moteurs, sur leur période commune."""
    e1 = pd.read_csv(OUT / "courbes-E1-neutre.csv", index_col=0, parse_dates=True)
    c = e1["hgb_h24_limite"]
    r_e1 = c.pct_change()
    r_e1.iloc[0] = c.iloc[0] - 1
    tr = pd.read_csv(OUT / "rendements-H018-tendance.csv", index_col=0, parse_dates=True)
    ca = pd.read_csv(OUT / "rendements-H019-carry.csv", index_col=0, parse_dates=True)
    out = pd.concat(
        {"panel_E1": r_e1, "tendance": tr["limite"], "carry": ca["taker"]}, axis=1, sort=True
    )
    return out.dropna()


def run_combo(n_trials_extra: int = 0, progress: Callable[[str], None] = print) -> dict[str, Any]:
    r = engine_returns()
    data_hash = trials.config_hash({"cols": list(r.columns), "n": len(r), "end": str(r.index[-1])})
    tid = trials.start("H-020", COMBO, data_hash)
    try:
        shares = engines.allocate(r, COMBO["window_d"], COMBO["caps"])
        _, taker, _ = _costs()
        out = engines.combine(r, shares, pd.Series(COMBO["levier_brut_moteurs"]), taker)
        n = trials.n_trials() + n_trials_extra
        res: dict[str, Any] = {"trial_id": tid, "hypothesis": "H-020", "config": COMBO}
        res["portefeuille"] = _daily_stats(out["net"], n)
        res["seuls"] = {k: _daily_stats(r[k], n) for k in r.columns}
        res["parts_moyennes"] = {k: round(float(v), 3) for k, v in shares.mean().items()}
        res["correlations"] = r.corr().round(3).to_dict()
        res["cout_reallocation_ann"] = round(float(out["cost"].mean() * 365), 4)
        p = res["portefeuille"]
        trials.finish(tid, "done", sharpe_net=p["sharpe"], dsr=p["dsr"], n_trades=len(out))
        progress(
            f"H-020 : Sharpe {p['sharpe']}, rendement {p['ann_return']:.1%}/an, "
            f"perte max {p['max_drawdown']:.1%}, pire mois {p['worst_month']:.1%}, DSR {p['dsr']}"
        )
    except Exception:
        trials.finish(tid, "failed")
        raise
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rapport-H020-portefeuille.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False)
    )
    pd.concat([out["net"].rename("portefeuille"), r, shares.add_prefix("part_")], axis=1).to_csv(
        OUT / "rendements-H020-portefeuille.csv"
    )
    return res


def _daily_stats(d: pd.Series, n_trials: int) -> dict[str, Any]:
    rep = metrics.evaluate(d, 365, n_trials)
    m = (1 + d).groupby(pd.DatetimeIndex(d.index).strftime("%Y-%m")).prod() - 1
    return {
        "sharpe": round(rep.sharpe_annual, 3),
        "dsr": round(rep.dsr, 3),
        "ann_return": round(float(d.mean() * 365), 4),
        "ann_vol": round(float(d.std() * np.sqrt(365)), 4),
        "max_drawdown": round(rep.max_drawdown, 4),
        "skew_daily": round(_skew(d), 3),
        "worst_month": round(float(m.min()), 4),
        "months_below_-5pct": int((m < -0.05).sum()),
        "sharpe_by_year": xm._sharpe_by_year(d),
    }
