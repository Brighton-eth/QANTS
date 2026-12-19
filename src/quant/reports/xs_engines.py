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


TREND2: dict[str, Any] = {
    "hypothesis": "H-022",
    "symbols": ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"],
    "lookbacks_h": [72, 168, 336, 720],
    "vol_window_h": 336,
    "target_vol": 0.15,
    "cap": 0.75,
    "gross": 2.0,
    "buffer": 0.02,
    "rebalance_h": REBALANCE_H,
    "execution": "limite simulee (taker en repli)",
    "seuils": {"sharpe_min": 0.8, "asymetrie_min": 0.0, "perte_max": 0.20},
    "evaluation": f"{EVAL_START} -> debut bloc final",
}

BASIS: dict[str, Any] = {
    "hypothesis": "H-023",
    "assets": ["BTCUSDT", "ETHUSDT"],
    "enter_ann": 0.08,
    "exit_ann": 0.02,
    "min_days": 14,
    "max_days": 120,
    "exit_days": 2,
    "weight_per_asset": 0.5,
    "rebalance_h": REBALANCE_H,
    "execution": "deux jambes au marche : comptant 10 pb, future 5 pb, + spread et glissement",
    "seuils": {"rendement_min": 0.05, "perte_max": 0.05},
    "evaluation": f"{EVAL_START} -> debut bloc final",
}


TREND_FX: dict[str, Any] = {
    "hypothesis": "H-025",
    "symbols": ["EURUSD", "GBPUSD", "USDJPY"],
    "lookbacks_d": [20, 60, 120],
    "vol_window_d": 60,
    "target_vol": 0.10,
    "cap": 1.0,
    "gross": 3.0,
    "buffer": 0.05,
    "venue": "histdata",
    "debut_evaluation": "2022-07-01",
    "execution": "decision a la cloture du jour, execution a la cloture suivante (taker)",
    "limite_connue": "rendement du differentiel de taux (swap) non compte",
    "seuils": {"sharpe_min": 0.4, "asymetrie_min": 0.0, "perte_max": 0.20},
    "evaluation": "2022-07-01 -> debut bloc final",
}


SPREAD: dict[str, Any] = {
    "hypothesis": "H-027",
    "assets": {"BTC": "BTCUSDT", "ETH": "ETHUSDT"},
    "window_h": 72,
    "enter_ann": 0.10,
    "exit_ann": 0.03,
    "weight_per_asset": 0.5,
    "rebalance_h": REBALANCE_H,
    "stress_bp": 5.0,
    "debut_evaluation": "2023-06-15",
    "execution": (
        "deux jambes au marche (taker) ; prix Binance pour les deux jambes, ecart de prix "
        "entre plateformes remplace par un stress de 5 pb par trade sur la jambe Hyperliquid"
    ),
    "seuils": {"sharpe_min": 1.0, "rendement_min": 0.03, "perte_max": 0.05},
    "evaluation": "2023-06-15 -> debut bloc final",
}


LISTINGS: dict[str, Any] = {
    "hypothesis": "H-029",
    "listed_after": "2022-03-01",
    "delay_h": 72,
    "hold_h": 720,
    "stop_up": 0.30,
    "cap": 0.10,
    "vol_budget": 0.25,
    "gross_max": 1.0,
    "hedge": "BTCUSDT",
    "beta": 1.0,
    "execution": "marche (taker), decision horaire, execution a la cloture suivante",
    "debut_evaluation": "2022-06-01",
    "seuils": {"sharpe_min": 1.0, "perte_max": 0.20},
    "evaluation": "2022-06-01 -> debut bloc final",
}


# H-031 : H-029 avec ordre stop réel (rempli dans la barre) et taille divisée par deux.
LISTINGS_STOP: dict[str, Any] = {
    **LISTINGS,
    "hypothesis": "H-031",
    "cap": 0.05,
    "vol_budget": 0.125,
    "gross_max": 0.5,
    "stop_slip": 0.005,
    "prix_entree": "cloture de la barre suivant la decision",
    "stop": "ordre stop d'achat a entree x 1,30 sur le plus haut horaire, rempli a "
    "max(stop, ouverture) x 1,005",
    "execution": "marche (taker) a l'entree et a l'echeance, ordre stop pour la coupure",
    # Précision du 19/12/2026 avant toute lecture 2026 : l'intuition porte sur les jetons
    # (flottant, déblocages) ; Binance cote des actions et matières premières en 2026.
    "exclus": "non crypto (universe.NON_CRYPTO)",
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


def trend_sims(end: pd.Timestamp) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, str]:
    """Simulations H-018 sur les données tronquées à ``end`` (exclu)."""
    p, mask, fund = xm.load_panel(TREND["top"], end)
    idx = pd.DatetimeIndex(p["close"].index)
    fe = portfolio.funding_events(idx, fund)
    data_hash = trials.config_hash({"symbols": list(p["close"].columns), "end": str(end)})
    at = _decision_times(idx)
    s = engines.trend_scores(p["close"], mask, tuple(TREND["lookbacks_h"]))
    vol = engines.realized_vol(p["close"], TREND["vol_window_h"])
    w = engines.trend_weights(
        s.loc[at], vol.loc[at], TREND["target_vol"], TREND["cap"], TREND["gross"]
    )
    w = portfolio.apply_buffer(w, TREND["buffer"])
    maker, taker, _ = _costs()
    sims = {
        "taker": portfolio.simulate(w, p["close"], fe, taker),
        "limite": portfolio.simulate_limit(w, p["close"], p["high"], p["low"], fe, maker, taker),
    }
    return sims, w, data_hash


def run_trend(n_trials_extra: int = 0, progress: Callable[[str], None] = print) -> dict[str, Any]:
    end = final_block_start()
    tid = trials.start("H-018", TREND, f"recherche:{end.date()}")
    try:
        sims, w, _ = trend_sims(end)
        n = trials.n_trials() + n_trials_extra
        res = _finish_engine(tid, "H-018", TREND, sims, n, w, progress)
        res["exposition_nette_moyenne"] = round(float(w.sum(axis=1).mean()), 3)
        btc = w["BTCUSDT"] if "BTCUSDT" in w else pd.Series(0.0, index=w.index)
        res["part_du_temps_long_btc"] = round(float((btc > 0).mean()), 3)
    except Exception:
        trials.finish(tid, "failed")
        raise
    _write("H018-tendance", res, sims)
    return res


def carry_sims(end: pd.Timestamp) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """Simulation H-019 sur les données tronquées à ``end`` (exclu) ; renvoie aussi l'état."""
    p, mask, fund = xm.load_panel(CARRY["top"], end)
    idx = pd.DatetimeIndex(p["close"].index)
    spot_bars = xs_spot.read([c for c in p["close"].columns if xs_spot.spot_symbol(c)])
    spot_bars = {k: b[b["ts"] < end] for k, b in spot_bars.items()}
    spot = xs_data.wide(spot_bars, "close").reindex(idx).reindex(columns=p["close"].columns)
    fe = portfolio.funding_events(idx, fund).reindex(columns=p["close"].columns)
    at = _decision_times(idx)
    fund_h = xm.funding_paid_per_hour(fe.fillna(0.0).where(p["close"].notna()))
    ok = mask & spot.notna() & p["close"].notna()
    st = engines.carry_state(fund_h.where(ok).loc[at], CARRY["enter_per_h"], CARRY["exit_per_h"])
    w = engines.carry_weights(st, CARRY["cap"], CARRY["budget_spot"])
    _, taker, spot_cost = _costs()
    spot_leg = portfolio.simulate(w, spot.fillna(p["close"]), fe * 0.0, spot_cost)
    perp_leg = portfolio.simulate(-w, p["close"], fe, taker)
    return {"taker": spot_leg.add(perp_leg)}, w, st


def run_carry(n_trials_extra: int = 0, progress: Callable[[str], None] = print) -> dict[str, Any]:
    end = final_block_start()
    tid = trials.start("H-019", CARRY, f"recherche:{end.date()}")
    try:
        sims, w, st = carry_sims(end)
        n = trials.n_trials() + n_trials_extra
        res = _finish_engine(tid, "H-019", CARRY, sims, n, w, progress)
        res["positions_moyennes"] = round(float(st.sum(axis=1).mean()), 2)
        res["part_du_temps_investi"] = round(float((st.sum(axis=1) > 0).mean()), 3)
        res["base_ann"] = round(float(xm.daily(sims["taker"]["gross"]).mean() * 365), 4)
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


# ------------------------------------------------------------- bloc final (H-020)

COMBO_FIRST_MONTH = "2026-05"  # décision du 18/12/2026 : jugé à partir de mai 2026


def _e1_history(month: str) -> pd.Series:
    """Rendements journaliers d'E1 : recherche, puis mois révélés (diagnostics de décembre à
    février, lectures officielles ensuite) jusqu'au mois ``month`` inclus, qui doit être lu."""
    eq = pd.read_csv(OUT / "courbes-E1-neutre.csv", index_col=0, parse_dates=True)
    c = eq["hgb_h24_limite"]
    r = c.pct_change()
    r.iloc[0] = c.iloc[0] - 1
    parts = [r]
    from quant.reports import xs_final

    for m in xs_final.months():
        if m > month:
            break
        f = OUT / f"final-{m}-neutre.json"
        if not f.exists():
            f = OUT / f"diagnostic-{m}-neutre.json"
        if not f.exists():
            raise FileNotFoundError(
                f"E1 non lu pour {m} : lire d'abord `xs final --variante neutre`"
            )
        daily = json.loads(f.read_text())["limite"]["daily"]
        parts.append(
            pd.Series(daily, dtype=float).rename(index=lambda k: pd.Timestamp(k, tz="UTC"))
        )
    out = pd.concat(parts)
    return out[~out.index.duplicated(keep="last")].sort_index()


def run_final_month(
    month: str, *, confirm: bool, progress: Callable[[str], None] = print
) -> dict[str, Any]:
    """Lecture mensuelle du portefeuille H-020 (une seule fois, dans l'ordre, inscrite avant).

    Les moteurs tendance et carry tournent sur les données tronquées à la fin du mois. Leurs
    rendements des mois précédents ne servent qu'à l'allocateur (volatilité passée) et ne
    sont pas jugés. Seul le mois ``month`` compte."""
    from quant.lab import final
    from quant.reports import xs_final

    opened = {str(o.get("mois")) for o in final.openings("H-020") if o.get("mois")}
    xs_final.check_order(month, opened, COMBO_FIRST_MONTH)
    e1 = _e1_history(month)
    cfg = {**COMBO, "mois": month, "protocole": "mensuel, conception figee"}
    tid = final.unlock("H-020", cfg, confirm=confirm)  # inscrit AVANT lecture
    try:
        start, end = xs_final.bounds(month)
        t_sims, _, _ = trend_sims(end)
        c_sims, _, _ = carry_sims(end)
        first = pd.Timestamp(EVAL_START, tz="UTC")
        tr = xm.daily(t_sims["limite"][t_sims["limite"].index >= first]["net"])
        ca = xm.daily(c_sims["taker"][c_sims["taker"].index >= first]["net"])
        r = pd.concat({"panel_E1": e1, "tendance": tr, "carry": ca}, axis=1, sort=True).dropna()
        r = r[r.index < end]
        shares = engines.allocate(r, COMBO["window_d"], COMBO["caps"])
        _, taker, _ = _costs()
        out = engines.combine(r, shares, pd.Series(COMBO["levier_brut_moteurs"]), taker)
        sel = (out.index >= start.floor("D")) & (out.index < end)
        d = out.loc[sel, "net"]
        rep = metrics.evaluate(d, 365, 1)
        res: dict[str, Any] = {
            "trial_id": tid,
            "mois": month,
            "portefeuille": {
                "return": round(float(np.prod(1 + d.to_numpy()) - 1), 4),
                "sharpe": round(rep.sharpe_annual, 2),
                "max_drawdown": round(rep.max_drawdown, 4),
                "days": len(d),
                "daily": {f"{k:%Y-%m-%d}": round(float(v), 5) for k, v in d.items()},
            },
            "moteurs": {
                k: round(float(np.prod(1 + r.loc[sel, k].to_numpy()) - 1), 4) for k in r.columns
            },
            "parts_debut_mois": {k: round(float(v), 3) for k, v in shares.loc[sel].iloc[0].items()},
            "cout_reallocation": round(float(out.loc[sel, "cost"].sum()), 5),
        }
        trials.finish(tid, "done", sharpe_net=res["portefeuille"]["sharpe"], n_trades=len(d))
    except Exception:
        trials.finish(tid, "failed")
        raise
    (OUT / f"final-{month}-portefeuille.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False)
    )
    pf = res["portefeuille"]
    progress(
        f"{month} H-020 : {pf['return']:+.2%} (Sharpe {pf['sharpe']}, perte max "
        f"{pf['max_drawdown']:.1%}) ; moteurs {res['moteurs']}"
    )
    return res


# ------------------------------------------------- H-022 tendance renforcée, H-023 base


def trend2_sims(end: pd.Timestamp) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    syms = list(TREND2["symbols"])
    bars = {k: b[b["ts"] < end] for k, b in xs_data.read_bars(syms).items()}
    first = max(b["ts"].min() for b in bars.values())
    idx = pd.date_range(first, end, freq="1h", inclusive="left")
    p = {f: xs_data.wide(bars, f).reindex(idx)[syms] for f in ("close", "high", "low")}
    fund = {k: f[f["ts"] < end] for k, f in xs_data.read_funding(syms).items()}
    fe = portfolio.funding_events(idx, fund)
    mask = p["close"].notna()
    at = _decision_times(idx)
    sc = engines.trend_scores(p["close"], mask, tuple(TREND2["lookbacks_h"]))
    vol = engines.realized_vol(p["close"], TREND2["vol_window_h"])
    w = engines.trend_weights(
        sc.loc[at], vol.loc[at], TREND2["target_vol"], TREND2["cap"], TREND2["gross"]
    )
    w = portfolio.apply_buffer(w, TREND2["buffer"])
    maker, taker, _ = _costs()
    sims = {
        "limite": portfolio.simulate_limit(w, p["close"], p["high"], p["low"], fe, maker, taker),
        "taker": portfolio.simulate(w, p["close"], fe, taker),
    }
    return sims, w


def run_trend2(n_trials_extra: int = 0, progress: Callable[[str], None] = print) -> dict[str, Any]:
    end = final_block_start()
    tid = trials.start("H-022", TREND2, f"recherche:{end.date()}")
    try:
        sims, w = trend2_sims(end)
        n = trials.n_trials() + n_trials_extra
        res = _finish_engine(tid, "H-022", TREND2, sims, n, w, progress)
        res["exposition_nette_moyenne"] = round(float(w.sum(axis=1).mean()), 3)
        res["verdict"] = _verdict(res["limite"], TREND2["seuils"])
    except Exception:
        trials.finish(tid, "failed")
        raise
    _write("H022-tendance-majeures", res, sims)
    return res


def basis_sims(end: pd.Timestamp) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    from quant.data import xs_quarterly

    q = {k: b[b["ts"] < end] for k, b in xs_quarterly.read().items()}
    spot_bars = {k: b[b["ts"] < end] for k, b in xs_spot.read(list(BASIS["assets"])).items()}
    first = min(b["ts"].min() for b in spot_bars.values())
    idx = pd.date_range(first, end, freq="1h", inclusive="left")
    spot = xs_data.wide(spot_bars, "close").reindex(idx)
    futs = xs_data.wide(q, "close").reindex(idx)
    at = _decision_times(idx)
    shorts = []
    for a in BASIS["assets"]:
        cols = [c for c in futs.columns if c.startswith(f"{a}_")]
        exp = {c: xs_quarterly.expiry(c) for c in cols}
        shorts.append(
            engines.basis_positions(
                spot[a],
                futs[cols],
                exp,
                at,
                BASIS["enter_ann"],
                BASIS["exit_ann"],
                BASIS["min_days"],
                BASIS["max_days"],
                BASIS["exit_days"],
                BASIS["weight_per_asset"],
            )
        )
    wf = pd.concat(shorts, axis=1)
    ws = pd.DataFrame(
        {
            a: wf[[c for c in wf.columns if c.startswith(f"{a}_")]].sum(axis=1)
            for a in BASIS["assets"]
        }
    )
    _, taker, spot_cost = _costs()
    zero = pd.DataFrame(0.0, index=idx, columns=futs.columns)
    spot_leg = portfolio.simulate(
        ws, spot, zero.reindex(columns=spot.columns, fill_value=0.0), spot_cost
    )
    fut_leg = portfolio.simulate(-wf, futs, zero, taker)
    return {"taker": spot_leg.add(fut_leg)}, ws


def run_basis(n_trials_extra: int = 0, progress: Callable[[str], None] = print) -> dict[str, Any]:
    end = final_block_start()
    tid = trials.start("H-023", BASIS, f"recherche:{end.date()}")
    try:
        sims, ws = basis_sims(end)
        n = trials.n_trials() + n_trials_extra
        res = _finish_engine(tid, "H-023", BASIS, sims, n, ws, progress)
        res["part_du_temps_investi"] = round(float((ws.sum(axis=1) > 0).mean()), 3)
        res["verdict"] = _verdict(res["taker"], BASIS["seuils"])
    except Exception:
        trials.finish(tid, "failed")
        raise
    _write("H023-base-trimestrielle", res, sims)
    return res


def trend_fx_sims(end: pd.Timestamp) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    from quant.data import fx_daily

    close = fx_daily.closes(pairs=tuple(TREND_FX["symbols"]))
    close = close[close.index < end]
    sc = engines.trend_scores(close, close.notna(), tuple(TREND_FX["lookbacks_d"]))
    vol = engines.realized_vol(close, TREND_FX["vol_window_d"], periods_per_year=365)
    w = engines.trend_weights(sc, vol, TREND_FX["target_vol"], TREND_FX["cap"], TREND_FX["gross"])
    w = portfolio.apply_buffer(w, TREND_FX["buffer"])
    v = settings.load_costs().venues[TREND_FX["venue"]]
    cost = v.taker_bp + v.half_spread_bp + v.slippage_bp
    zero = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    return {"taker": portfolio.simulate(w, close, zero, cost)}, w


def run_trend_fx(
    n_trials_extra: int = 0, progress: Callable[[str], None] = print
) -> dict[str, Any]:
    end = final_block_start()
    tid = trials.start("H-025", TREND_FX, f"recherche:{end.date()}")
    try:
        sims, w = trend_fx_sims(end)
        start = pd.Timestamp(TREND_FX["debut_evaluation"], tz="UTC")
        sims = {k: v[v.index >= start] for k, v in sims.items()}
        n = trials.n_trials() + n_trials_extra
        res = _finish_engine(tid, "H-025", TREND_FX, sims, n, w[w.index >= start], progress)
        res["exposition_nette_moyenne"] = round(float(w.sum(axis=1).mean()), 3)
        res["verdict"] = _verdict(res["taker"], TREND_FX["seuils"])
    except Exception:
        trials.finish(tid, "failed")
        raise
    _write("H025-tendance-forex", res, sims)
    return res


def spread_sims(end: pd.Timestamp) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    from quant.data import xs_hyperliquid

    assets: dict[str, str] = SPREAD["assets"]
    syms = list(assets.values())
    hl_fund = {assets[c]: f[f["ts"] < end] for c, f in xs_hyperliquid.read(tuple(assets)).items()}
    first = max(f["ts"].min() for f in hl_fund.values()).floor("h")
    bars = {k: b[b["ts"] < end] for k, b in xs_data.read_bars(syms).items()}
    idx = pd.date_range(first, end, freq="1h", inclusive="left")
    close = xs_data.wide(bars, "close").reindex(idx)[syms]
    fe_bn = portfolio.funding_events(idx, xs_data.read_funding(syms)).reindex(columns=syms)
    fe_hl = portfolio.funding_events(idx, hl_fund).reindex(columns=syms)
    at = _decision_times(idx)
    side = pd.DataFrame(
        {
            s: engines.venue_spread_state(
                fe_hl[s], fe_bn[s], SPREAD["window_h"], SPREAD["enter_ann"], SPREAD["exit_ann"]
            )
            for s in syms
        }
    ).loc[at]
    w_hl = -side * SPREAD["weight_per_asset"]
    w_bn = side * SPREAD["weight_per_asset"]
    v = settings.load_costs().venues
    hl, bn = v["hyperliquid"], v["binance_um"]
    cost_hl = hl.taker_bp + hl.half_spread_bp + hl.slippage_bp + SPREAD["stress_bp"]
    cost_bn = bn.taker_bp + bn.half_spread_bp + bn.slippage_bp
    leg_hl = portfolio.simulate(w_hl, close, fe_hl, cost_hl)
    leg_bn = portfolio.simulate(w_bn, close, fe_bn, cost_bn)
    return {"taker": leg_hl.add(leg_bn)}, w_hl


def run_spread(n_trials_extra: int = 0, progress: Callable[[str], None] = print) -> dict[str, Any]:
    end = final_block_start()
    tid = trials.start("H-027", SPREAD, f"recherche:{end.date()}")
    try:
        sims, w = spread_sims(end)
        start = pd.Timestamp(SPREAD["debut_evaluation"], tz="UTC")
        sims = {k: v[v.index >= start] for k, v in sims.items()}
        n = trials.n_trials() + n_trials_extra
        res = _finish_engine(tid, "H-027", SPREAD, sims, n, w[w.index >= start], progress)
        held = w[w.index >= start].abs().sum(axis=1) > 0
        res["part_du_temps_investi"] = round(float(held.mean()), 3)
        res["court_hyperliquid_part"] = round(
            float((w[w.index >= start] < 0).any(axis=1).mean()), 3
        )
        res["verdict"] = _verdict(res["taker"], SPREAD["seuils"])
    except Exception:
        trials.finish(tid, "failed")
        raise
    _write("H027-ecart-funding", res, sims)
    return res


def _verdict(r: dict[str, Any], seuils: dict[str, float]) -> str:
    ok = True
    if "sharpe_min" in seuils:
        ok &= r["sharpe"] > seuils["sharpe_min"]
    if "asymetrie_min" in seuils:
        ok &= r["skew_daily"] > seuils["asymetrie_min"]
    if "rendement_min" in seuils:
        ok &= r["ann_return"] > seuils["rendement_min"]
    if "perte_max" in seuils:
        ok &= r["max_drawdown"] < seuils["perte_max"]
    return "valide" if ok else "rejete"


def listings_sims(
    end: pd.Timestamp,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """H-029 : courts des nouvelles cotations + long BTC (bêta 1), données tronquées à ``end``."""
    from quant.xs.universe import EXCLUDED

    after = pd.Timestamp(LISTINGS["listed_after"], tz="UTC")
    hedge = LISTINGS["hedge"]
    firsts = xs_data.first_bar_times()
    syms = [
        str(s) for s, t in firsts.items() if after <= t < end and s not in EXCLUDED and s != hedge
    ]
    bars = {k: b[b["ts"] < end] for k, b in xs_data.read_bars([*syms, hedge]).items()}
    idx = pd.date_range(after, end, freq="1h", inclusive="left")
    close = xs_data.wide(bars, "close").reindex(idx)
    cols = [s for s in syms if s in close.columns]
    shorts = engines.listing_shorts(
        close[cols],
        after,
        LISTINGS["delay_h"],
        LISTINGS["hold_h"],
        LISTINGS["stop_up"],
        LISTINGS["cap"],
        LISTINGS["vol_budget"],
        LISTINGS["gross_max"],
    )
    w = shorts.copy()
    w[hedge] = -LISTINGS["beta"] * shorts.sum(axis=1)
    close = close[w.columns]
    fe = portfolio.funding_events(idx, xs_data.read_funding(list(w.columns)))
    fe = fe.reindex(columns=w.columns)
    _, taker, _ = _costs()
    return {"taker": portfolio.simulate(w, close, fe, taker)}, w, close


def listing_trades(w: pd.DataFrame, close: pd.DataFrame, hedge: str) -> pd.DataFrame:
    """Une ligne par position : entrée, sortie, motif, rendement court net de la couverture
    (prix seulement, de la décision d'entrée à la décision de sortie)."""
    rows = []
    for s in w.columns.drop(hedge):
        on = w[s].to_numpy() != 0
        if not on.any():
            continue
        e = int(on.argmax())
        x = e + int(on[e:].argmin()) if (~on[e:]).any() else len(on) - 1
        c, b = close[s].ffill(), close[hedge].ffill()
        alt = c.iloc[x] / c.iloc[e] - 1
        btc = b.iloc[x] / b.iloc[e] - 1
        stop = (
            (close[s].iloc[x] >= close[s].iloc[e] * (1 + LISTINGS["stop_up"]))
            if np.isfinite(close[s].iloc[x])
            else False
        )
        reason = "stop" if stop else ("retrait" if not np.isfinite(close[s].iloc[x]) else "duree")
        rows.append(
            {
                "symbol": s,
                "entree": w.index[e],
                "sortie": w.index[x],
                "heures": x - e,
                "poids": round(float(-w[s].iloc[e]), 4),
                "motif": reason,
                "alt": round(float(alt), 4),
                "btc": round(float(btc), 4),
                "court_couvert": round(float(btc - alt), 4),
            }
        )
    return pd.DataFrame(rows)


def run_listings(
    n_trials_extra: int = 0, progress: Callable[[str], None] = print
) -> dict[str, Any]:
    end = final_block_start()
    tid = trials.start("H-029", LISTINGS, f"recherche:{end.date()}")
    try:
        sims, w, close = listings_sims(end)
        start = pd.Timestamp(LISTINGS["debut_evaluation"], tz="UTC")
        sims = {k: v[v.index >= start] for k, v in sims.items()}
        tr = listing_trades(w, close, LISTINGS["hedge"])
        tr = tr[tr["entree"] >= start]
        n = trials.n_trials() + n_trials_extra
        res: dict[str, Any] = {"trial_id": tid, "hypothesis": "H-029", "config": LISTINGS}
        res["n_trials"] = n
        res["taker"] = _stats(sims["taker"], n, LISTINGS["debut_evaluation"])
        res["taker_depuis_2023"] = _stats(sims["taker"], n, COMPARE_START)
        res["principal"] = "taker"
        shorts = w.drop(columns=LISTINGS["hedge"])
        held = shorts[shorts.index >= start].abs().sum(axis=1)
        res["positions"] = int(len(tr))
        res["brut_court_moyen"] = round(float(held.mean()), 3)
        res["part_du_temps_investi"] = round(float((held > 0).mean()), 3)
        res["motifs"] = tr["motif"].value_counts().to_dict()
        res["court_couvert"] = {
            "moyenne": round(float(tr["court_couvert"].mean()), 4),
            "mediane": round(float(tr["court_couvert"].median()), 4),
            "gagnants": round(float((tr["court_couvert"] > 0).mean()), 3),
            "pire": round(float(tr["court_couvert"].min()), 4),
            "meilleur": round(float(tr["court_couvert"].max()), 4),
            "par_annee": tr.groupby(tr["entree"].dt.year)["court_couvert"]
            .agg(["count", "mean", "median"])
            .round(4)
            .to_dict("index"),
        }
        res["verdict"] = _verdict(res["taker"], LISTINGS["seuils"])
        r = res["taker"]
        trials.finish(tid, "done", sharpe_net=r["sharpe"], dsr=r["dsr"], n_trades=len(tr))
        progress(
            f"H-029 : Sharpe {r['sharpe']}, rendement {r['ann_return']:.1%}/an, "
            f"perte max {r['max_drawdown']:.1%}, DSR {r['dsr']}, {len(tr)} positions, "
            f"verdict {res['verdict']}"
        )
    except Exception:
        trials.finish(tid, "failed")
        raise
    _write("H029-nouvelles-cotations", res, sims)
    tr.to_csv(OUT / "positions-H029-nouvelles-cotations.csv", index=False)
    return res


def listings_stop_sims(
    end: pd.Timestamp,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """H-031 : poids tenus et rendements avec ordre stop, données tronquées à ``end``."""
    from quant.xs.universe import EXCLUDED, NON_CRYPTO

    cfg = LISTINGS_STOP
    after = pd.Timestamp(cfg["listed_after"], tz="UTC")
    hedge = cfg["hedge"]
    firsts = xs_data.first_bar_times()
    out = EXCLUDED | NON_CRYPTO
    syms = [str(s) for s, t in firsts.items() if after <= t < end and s not in out and s != hedge]
    bars = {k: b[b["ts"] < end] for k, b in xs_data.read_bars([*syms, hedge]).items()}
    idx = pd.date_range(after, end, freq="1h", inclusive="left")
    f = {x: xs_data.wide(bars, x).reindex(idx) for x in ("close", "high", "open")}
    cols = [s for s in syms if s in f["close"].columns]
    held, ret = engines.listing_positions(
        f["close"][cols],
        f["high"][cols],
        f["open"][cols],
        after,
        cfg["delay_h"],
        cfg["hold_h"],
        cfg["stop_up"],
        cfg["cap"],
        cfg["vol_budget"],
        cfg["gross_max"],
        cfg["stop_slip"],
    )
    held[hedge] = -cfg["beta"] * held.sum(axis=1)
    ret[hedge] = f["close"][hedge].ffill().pct_change(fill_method=None).fillna(0.0)
    fe = portfolio.funding_events(idx, xs_data.read_funding(list(held.columns)))
    fe = fe.reindex(columns=held.columns)
    _, taker, _ = _costs()
    sim = portfolio.simulate_held(held, ret, fe, taker)
    return {"taker": sim}, held, ret


def held_trades(held: pd.DataFrame, ret: pd.DataFrame, hedge: str, hold_h: int) -> pd.DataFrame:
    """Une ligne par position tenue : rendement du contrat et de BTC sur les barres tenues
    (stop compris), gain du court couvert = BTC − contrat."""
    rows = []
    for s in held.columns.drop(hedge):
        on = held[s].to_numpy() != 0
        if not on.any():
            continue
        a = int(on.argmax())
        b = a + int(on[a:].argmin()) - 1 if (~on[a:]).any() else len(on) - 1
        alt = float(np.prod(1 + ret[s].iloc[a : b + 1].to_numpy()) - 1)
        btc = float(np.prod(1 + ret[hedge].iloc[a : b + 1].to_numpy()) - 1)
        rows.append(
            {
                "symbol": s,
                "entree": held.index[a],
                "heures": b - a + 1,
                "poids": round(float(-held[s].iloc[a]), 4),
                "motif": "duree" if b - a + 1 >= hold_h else "stop_ou_retrait",
                "alt": round(alt, 4),
                "btc": round(btc, 4),
                "court_couvert": round(btc - alt, 4),
            }
        )
    return pd.DataFrame(rows)


def run_listings_stop(
    n_trials_extra: int = 0, progress: Callable[[str], None] = print
) -> dict[str, Any]:
    cfg = LISTINGS_STOP
    end = final_block_start()
    tid = trials.start("H-031", cfg, f"recherche:{end.date()}")
    try:
        sims, held, ret = listings_stop_sims(end)
        start = pd.Timestamp(cfg["debut_evaluation"], tz="UTC")
        sims = {k: v[v.index >= start] for k, v in sims.items()}
        tr = held_trades(held, ret, cfg["hedge"], cfg["hold_h"])
        tr = tr[tr["entree"] >= start]
        n = trials.n_trials() + n_trials_extra
        res: dict[str, Any] = {"trial_id": tid, "hypothesis": "H-031", "config": cfg}
        res["n_trials"] = n
        res["taker"] = _stats(sims["taker"], n, cfg["debut_evaluation"])
        res["taker_depuis_2023"] = _stats(sims["taker"], n, COMPARE_START)
        res["principal"] = "taker"
        shorts = held.drop(columns=cfg["hedge"])
        g = shorts[shorts.index >= start].abs().sum(axis=1)
        d = xm.daily(sims["taker"]["net"])
        m = (1 + d).groupby(pd.DatetimeIndex(d.index).strftime("%Y-%m")).prod() - 1
        res["mois_gagnants"] = f"{int((m > 0).sum())}/{len(m)}"
        res["positions"] = int(len(tr))
        res["brut_court_moyen"] = round(float(g.mean()), 3)
        res["part_du_temps_investi"] = round(float((g > 0).mean()), 3)
        res["motifs"] = tr["motif"].value_counts().to_dict()
        res["court_couvert"] = {
            "moyenne": round(float(tr["court_couvert"].mean()), 4),
            "mediane": round(float(tr["court_couvert"].median()), 4),
            "gagnants": round(float((tr["court_couvert"] > 0).mean()), 3),
            "pire": round(float(tr["court_couvert"].min()), 4),
            "meilleur": round(float(tr["court_couvert"].max()), 4),
        }
        res["verdict"] = _verdict(res["taker"], cfg["seuils"])
        r = res["taker"]
        trials.finish(tid, "done", sharpe_net=r["sharpe"], dsr=r["dsr"], n_trades=len(tr))
        progress(
            f"H-031 : Sharpe {r['sharpe']}, rendement {r['ann_return']:.1%}/an, "
            f"perte max {r['max_drawdown']:.1%}, DSR {r['dsr']}, {len(tr)} positions, "
            f"mois gagnants {res['mois_gagnants']}, verdict {res['verdict']}"
        )
    except Exception:
        trials.finish(tid, "failed")
        raise
    _write("H031-cotations-stop", res, sims)
    tr.to_csv(OUT / "positions-H031-cotations-stop.csv", index=False)
    return res


# ------------------------------------------- H-026 portefeuille figé v2 et suivi de H-031

COMBO2: dict[str, Any] = {
    "hypothesis": "H-026",
    "moteurs": {"tendance": "H-022 limite", "base": "H-023 taker", "carry": "H-019 taker"},
    "allocation": "parts de capital inverses a la vol des 90 jours precedents, somme 1",
    "window_d": 90,
    "caps": {"carry": 1 / 3},
    "levier_brut_moteurs": {"tendance": 2.0, "base": 2.0, "carry": 2.0},
    "cout_reallocation": "taker perp",
    "seuils_finaux": {"sharpe_min": 1.0, "perte_max": 0.15, "mois_gagnants_min": "4 sur 6"},
    "evaluation": f"{EVAL_START} -> debut bloc final",
}
COMBO2_FIRST_MONTH = "2026-06"  # décision du 19/12/2026
LISTINGS_STOP_FIRST_MONTH = "2026-06"  # H-031 suivi à part, hors portefeuille


def combo2_research_returns() -> pd.DataFrame:
    """Rendements journaliers nets des trois moteurs sur la recherche (rapports déjà écrits)."""

    def col(tag: str, c: str) -> pd.Series:
        return pd.read_csv(OUT / f"rendements-{tag}.csv", index_col=0, parse_dates=True)[c]

    r = pd.concat(
        {
            "tendance": col("H022-tendance-majeures", "limite"),
            "base": col("H023-base-trimestrielle", "taker"),
            "carry": col("H019-carry", "taker"),
        },
        axis=1,
        sort=True,
    )
    return r.dropna()


def combo2_returns(end: pd.Timestamp) -> pd.DataFrame:
    """Rendements journaliers nets des trois moteurs recalculés sur les données < ``end``."""
    first = pd.Timestamp(EVAL_START, tz="UTC")
    t_sims, _ = trend2_sims(end)
    b_sims, _ = basis_sims(end)
    c_sims, _, _ = carry_sims(end)

    def daily_net(sim: pd.DataFrame) -> pd.Series:
        return xm.daily(sim[sim.index >= first]["net"])

    r = pd.concat(
        {
            "tendance": daily_net(t_sims["limite"]),
            "base": daily_net(b_sims["taker"]),
            "carry": daily_net(c_sims["taker"]),
        },
        axis=1,
        sort=True,
    ).dropna()
    return r[r.index < end]


def combo2_portfolio(
    r: pd.DataFrame, cfg: dict[str, Any] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = cfg or COMBO2
    floor = cfg.get("plancher_vol_annuelle")
    shares = engines.allocate(
        r,
        cfg["window_d"],
        cfg["caps"],
        vol_floor=floor / np.sqrt(365) if floor else None,
        idle_days=cfg.get("jours_arret"),
    )
    _, taker, _ = _costs()
    out = engines.combine(r, shares, pd.Series(cfg["levier_brut_moteurs"]), taker)
    return out, shares


# H-032 : H-026 avec allocation corrigée après la lecture de juin 2026 (jugé dès juillet).
COMBO3: dict[str, Any] = {
    **COMBO2,
    "hypothesis": "H-032",
    "allocation": "parts inverses a max(vol 90 j precedents, plancher), moteurs a l'arret exclus",
    "plancher_vol_annuelle": 0.02,
    "jours_arret": 3,
    "caps": {"carry": 1 / 3, "base": 0.6},
    "seuils_finaux": {"sharpe_min": 1.0, "perte_max": 0.15, "mois_gagnants_min": "4 sur 5"},
}
COMBO3_FIRST_MONTH = "2026-07"


def run_combo2(
    n_trials_extra: int = 0,
    progress: Callable[[str], None] = print,
    cfg: dict[str, Any] | None = None,
    tag: str = "H026-portefeuille-v2",
) -> dict[str, Any]:
    """H-026 (ou H-032 avec ``cfg=COMBO3``) sur la recherche, avant les lectures mensuelles."""
    cfg = cfg or COMBO2
    hyp = cfg["hypothesis"]
    r = combo2_research_returns()
    data_hash = trials.config_hash({"cols": list(r.columns), "n": len(r), "end": str(r.index[-1])})
    tid = trials.start(hyp, cfg, data_hash)
    try:
        out, shares = combo2_portfolio(r, cfg)
        n = trials.n_trials() + n_trials_extra
        res: dict[str, Any] = {"trial_id": tid, "hypothesis": hyp, "config": cfg}
        res["portefeuille"] = _daily_stats(out["net"], n)
        d = out["net"]
        m = (1 + d).groupby(pd.DatetimeIndex(d.index).strftime("%Y-%m")).prod() - 1
        res["portefeuille"]["mois_gagnants"] = f"{int((m > 0).sum())}/{len(m)}"
        res["seuls"] = {k: _daily_stats(r[k], n) for k in r.columns}
        res["parts_moyennes"] = {k: round(float(v), 3) for k, v in shares.mean().items()}
        res["correlations"] = r.corr().round(3).to_dict()
        p = res["portefeuille"]
        trials.finish(tid, "done", sharpe_net=p["sharpe"], dsr=p["dsr"], n_trades=len(out))
        res["part_moyenne_liquidites"] = round(float(1 - shares.sum(axis=1).mean()), 3)
        progress(
            f"{hyp} : Sharpe {p['sharpe']}, rendement {p['ann_return']:.1%}/an, perte max "
            f"{p['max_drawdown']:.1%}, pire mois {p['worst_month']:.1%}, mois gagnants "
            f"{p['mois_gagnants']}, parts {res['parts_moyennes']}"
        )
    except Exception:
        trials.finish(tid, "failed")
        raise
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"rapport-{tag}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    pd.concat([out["net"].rename("portefeuille"), r, shares.add_prefix("part_")], axis=1).to_csv(
        OUT / f"rendements-{tag}.csv"
    )
    return res


def run_combo3(n_trials_extra: int = 0, progress: Callable[[str], None] = print) -> dict[str, Any]:
    return run_combo2(n_trials_extra, progress, COMBO3, "H032-portefeuille-v3")


def _month_stats(d: pd.Series) -> dict[str, Any]:
    rep = metrics.evaluate(d, 365, 1)
    return {
        "return": round(float(np.prod(1 + d.to_numpy()) - 1), 4),
        "sharpe": round(rep.sharpe_annual, 2),
        "max_drawdown": round(rep.max_drawdown, 4),
        "days": len(d),
        "daily": {f"{k:%Y-%m-%d}": round(float(v), 5) for k, v in d.items()},
    }


def combo2_month(
    start: pd.Timestamp, end: pd.Timestamp, cfg: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Mois [start, end) du portefeuille H-026 ou H-032 (calcul seul, sans inscription)."""
    r = combo2_returns(end)
    out, shares = combo2_portfolio(r, cfg)
    sel = (out.index >= start.floor("D")) & (out.index < end)
    return {
        "portefeuille": _month_stats(out.loc[sel, "net"]),
        "moteurs": {
            k: round(float(np.prod(1 + r.loc[sel, k].to_numpy()) - 1), 4) for k in r.columns
        },
        "parts_debut_mois": {k: round(float(v), 3) for k, v in shares.loc[sel].iloc[0].items()},
        "cout_reallocation": round(float(out.loc[sel, "cost"].sum()), 5),
    }


def listings_stop_month(start: pd.Timestamp, end: pd.Timestamp) -> dict[str, Any]:
    """Mois [start, end) de H-031 (calcul seul, sans inscription)."""
    sims, held, ret = listings_stop_sims(end)
    sim = sims["taker"]
    d = xm.daily(sim["net"])
    d = d[(d.index >= start.floor("D")) & (d.index < end)]
    tr = held_trades(held, ret, LISTINGS_STOP["hedge"], LISTINGS_STOP["hold_h"])
    live = tr[(tr["entree"] < end) & (tr["entree"] + pd.to_timedelta(tr["heures"], "h") > start)]
    shorts = held.drop(columns=LISTINGS_STOP["hedge"])
    g = shorts[(shorts.index >= start) & (shorts.index < end)].abs().sum(axis=1)
    return {
        "portefeuille": _month_stats(d),
        "positions_actives": int(len(live)),
        "positions_ouvertes_dans_le_mois": int((live["entree"] >= start).sum()),
        "brut_court_moyen": round(float(g.mean()), 3),
        "funding": round(
            float(sim.loc[(sim.index >= start) & (sim.index < end), "funding"].sum()), 5
        ),
    }


FINAL_ENGINES: dict[str, tuple[str, str, dict[str, Any], str]] = {
    "portefeuille-v2": ("H-026", COMBO2_FIRST_MONTH, COMBO2, "H026"),
    "cotations-stop": ("H-031", LISTINGS_STOP_FIRST_MONTH, LISTINGS_STOP, "H031"),
    "portefeuille-v3": ("H-032", COMBO3_FIRST_MONTH, COMBO3, "H032"),
}


def run_final_engine_month(
    name: str, month: str, *, confirm: bool, progress: Callable[[str], None] = print
) -> dict[str, Any]:
    """Lecture mensuelle à l'aveugle d'H-026 ou d'H-031 : dans l'ordre, une seule fois,
    inscrite au registre AVANT le calcul. Seul le mois ``month`` est jugé."""
    from quant.lab import final
    from quant.reports import xs_final

    hyp, first_month, cfg, tag = FINAL_ENGINES[name]
    opened = {str(o.get("mois")) for o in final.openings(hyp) if o.get("mois")}
    xs_final.check_order(month, opened, first_month)
    computes: dict[str, Callable[[pd.Timestamp, pd.Timestamp], dict[str, Any]]] = {
        "portefeuille-v2": lambda a, b: combo2_month(a, b, COMBO2),
        "portefeuille-v3": lambda a, b: combo2_month(a, b, COMBO3),
        "cotations-stop": listings_stop_month,
    }
    compute = computes[name]
    tid = final.unlock(
        hyp, {**cfg, "mois": month, "protocole": "mensuel, conception figee"}, confirm=confirm
    )
    try:
        start, end = xs_final.bounds(month)
        res: dict[str, Any] = {"trial_id": tid, "hypothesis": hyp, "mois": month}
        res.update(compute(start, end))
        pf = res["portefeuille"]
        trials.finish(tid, "done", sharpe_net=pf["sharpe"], n_trades=pf["days"])
    except Exception:
        trials.finish(tid, "failed")
        raise
    (OUT / f"final-{month}-{tag}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    progress(
        f"{month} {hyp} : {pf['return']:+.2%} (Sharpe {pf['sharpe']}, perte max "
        f"{pf['max_drawdown']:.1%}) ; {res.get('moteurs', '')}"
    )
    return res
