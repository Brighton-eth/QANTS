"""Rapport du modèle unique sur panel (T-10.3) : chargement, walk-forward, portefeuille.

Toute la chaîne tourne sur la partie recherche : les données sont tronquées au début du
bloc final AVANT tout calcul, donc aucune étiquette ne peut lire le bloc final (règle 6).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from quant import settings
from quant.data import xs as xs_data
from quant.lab import metrics, trials
from quant.lab.split import final_block_start
from quant.labels.xs import forward_relative
from quant.xs import model, portfolio
from quant.xs.features import asof_funding, build_features, xs_rank
from quant.xs.universe import eligible

OUT = settings.REPORTS / "xs"
FIELDS = ("close", "high", "low", "quote_volume", "volume", "taker_buy_base", "trades")
HYPOTHESIS = "H-017"

MODELS: dict[str, Callable[[], model.Regressor]] = {
    "ridge": lambda: Ridge(alpha=10.0),
    "hgb": lambda: HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=2000,
        l2_regularization=1.0,
        random_state=7,
    ),
}


def load_panel(
    top: int,
    end: pd.Timestamp,
    bars: dict[str, pd.DataFrame] | None = None,
    funding: dict[str, pd.DataFrame] | None = None,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict[str, pd.DataFrame]]:
    """Panel large tronqué à ``end`` (exclu). Par défaut : archives locales (data/xs) ;
    en direct, ``bars`` et ``funding`` viennent de l'API publique."""
    bars = xs_data.read_bars() if bars is None else bars
    bars = {s: b[b["ts"] < end] for s, b in bars.items()}
    idx = pd.date_range(
        min(b["ts"].min() for b in bars.values() if len(b)), end, freq="1h", inclusive="left"
    )
    p = {f: xs_data.wide(bars, f).reindex(idx).astype("float32") for f in FIELDS}
    mask = eligible(p["close"], p["quote_volume"], top=top)
    ever = mask.columns[mask.any()]
    p = {f: v[ever] for f, v in p.items()}
    mask = mask[ever]
    fund = xs_data.read_funding(list(ever)) if funding is None else funding
    fund = {s: f for s, f in fund.items() if s in set(ever)}
    fund = {s: f[f["ts"] < end] for s, f in fund.items()}
    p["funding"] = asof_funding(idx, fund).reindex(columns=ever)
    return p, mask, fund


def _by(s: pd.Series, freq: str) -> dict[str, float]:
    i = pd.DatetimeIndex(s.index)
    key = i.year.astype(str) if freq == "Y" else i.year.astype(str) + "T" + i.quarter.astype(str)
    return {str(k): round(float(v), 4) for k, v in s.groupby(key).mean().items()}


def _sharpe_by_year(d: pd.Series) -> dict[str, float]:
    years = pd.DatetimeIndex(d.index).year
    return {str(k): round(float(v.mean() / v.std() * np.sqrt(365)), 2) for k, v in d.groupby(years)}


def daily(r: pd.Series) -> pd.Series:
    return (1 + r).groupby(pd.DatetimeIndex(r.index).floor("D")).prod() - 1


@dataclass
class Dataset:
    p: dict[str, pd.DataFrame]
    mask: pd.DataFrame
    fund: dict[str, pd.DataFrame]
    feats: dict[str, pd.DataFrame]
    X: pd.DataFrame
    times: pd.DatetimeIndex
    fe: pd.DataFrame


def build_dataset(
    top: int,
    end: pd.Timestamp,
    rebalance_h: int = 8,
    bars: dict[str, pd.DataFrame] | None = None,
    funding: dict[str, pd.DataFrame] | None = None,
) -> Dataset:
    """Panel tronqué à ``end`` (exclu), features rangées, lignes aux heures de décision."""
    p, mask, fund = load_panel(top, end, bars, funding)
    feats = build_features(p, mask)
    ranks = {n: xs_rank(f, mask).astype("float32") for n, f in feats.items()}
    idx = pd.DatetimeIndex(p["close"].index)
    times = pd.DatetimeIndex(idx[(idx.hour % rebalance_h) == rebalance_h - 1])
    X = model.stack(ranks, times)
    keep = mask.loc[times].stack(future_stack=True).reindex(X.index).fillna(False).to_numpy(bool)
    fe = portfolio.funding_events(idx, fund)
    return Dataset(p, mask, fund, feats, X[keep], times, fe)


FUNDING_WINDOW_H = 72


def funding_paid_per_hour(fe: pd.DataFrame, window_h: int = FUNDING_WINDOW_H) -> pd.DataFrame:
    """Funding effectivement versé par heure sur ``window_h`` heures (somme des règlements <= t),
    quel que soit l'intervalle du contrat (8 h, 4 h ou 1 h). Négatif : les courts paient."""
    return fe.rolling(window_h, min_periods=24).sum() / window_h


def listing_age_h(close: pd.DataFrame) -> pd.DataFrame:
    """Heures écoulées depuis la première barre cotée de chaque contrat (passé seulement)."""
    return close.notna().cumsum().where(close.notna())


def no_short_where(scores: pd.DataFrame, blocked: pd.DataFrame) -> pd.DataFrame:
    """Scores sous la médiane ramenés à la médiane là où ``blocked`` : rang neutre, pas de court."""
    med = scores.median(axis=1)
    low = scores.lt(med, axis=0) & blocked.reindex_like(scores).fillna(False).astype(bool)
    return scores.mask(low, pd.DataFrame({c: med for c in scores.columns}, index=scores.index))


def target_and_weights(
    d: Dataset,
    pred: pd.Series,
    h: int,
    rebalance_h: int,
    gross: float,
    cap: float,
    buffer: float,
    funding_floor: float | None = None,
    min_short_age_h: int | None = None,
    neutralize: bool = False,
    long_hedge: bool = False,
) -> pd.DataFrame:
    """Prédictions -> poids cibles (lissage, rang/vol, neutre somme et bêta, plafond, tampon).
    ``funding_floor`` (par heure) : aucun court sur un contrat dont le funding versé sur 72 h
    est inférieur au plancher (variante du 17/12/2026)."""
    scores = portfolio.smooth(pred.unstack("symbol"), max(1, h // rebalance_h))
    at = pd.DatetimeIndex(scores.index)
    if neutralize:  # alpha hors taille et volatilité (chantier risque, 17/12/2026)
        scores = portfolio.residualize(
            scores,
            [
                d.feats["dollar_vol_720h"].reindex(index=at, columns=scores.columns),
                d.feats["vol_168h"].reindex(index=at, columns=scores.columns).transform(np.log),
            ],
        )
    if funding_floor is not None:
        paid = funding_paid_per_hour(d.fe).reindex(index=at, columns=scores.columns)
        scores = no_short_where(scores, paid < funding_floor)
    if min_short_age_h is not None:
        age = listing_age_h(d.p["close"]).reindex(index=at, columns=scores.columns)
        scores = no_short_where(scores, age < min_short_age_h)
    target = portfolio.weights(
        scores,
        gross,
        vol=d.feats["vol_168h"].reindex(index=at, columns=scores.columns),
        beta=d.feats["beta_btc"].reindex(index=at, columns=scores.columns),
        cap=cap,
    )
    if long_hedge:  # longs alts + couverture BTC/ETH (décision du 17/12/2026)
        target = portfolio.long_hedged(
            target,
            d.feats["beta_btc"].reindex(index=at, columns=scores.columns),
            gross / 2,
            cap=cap,
        )
    return portfolio.apply_buffer(target, buffer)


def overlay(d: Dataset, target: pd.DataFrame, vol_target: float | None) -> pd.DataFrame:
    """Surcouche de risque : levier ajusté d'après le P&L passé de la stratégie de base."""
    if vol_target is None:
        return target
    maker = settings.load_costs().venues["binance_um"].maker_bp
    base = portfolio.simulate(target, d.p["close"], d.fe, maker)
    k = portfolio.risk_scale(base["net"], pd.DatetimeIndex(target.index), vol_target)
    return target.mul(k, axis=0)


def labels(d: Dataset, h: int) -> tuple[pd.Series, pd.Series]:
    """Cible d'apprentissage (rang du rendement relatif net du funding, ajusté du risque)
    et rendement relatif brut pour l'IC."""
    y_raw = forward_relative(d.p["close"], d.mask, h, d.fe)
    y_adj = y_raw / (d.feats["vol_168h"] * float(np.sqrt(h)))
    y = model.stack({"y": xs_rank(y_adj, d.mask)}, d.times)["y"].reindex(d.X.index)
    y_ic = model.stack({"y": y_raw}, d.times)["y"].reindex(d.X.index)
    return y, y_ic


def run(
    top: int = 50,
    horizons: tuple[int, ...] = (8, 24),
    models: tuple[str, ...] = ("ridge", "hgb"),
    rebalance_h: int = 8,
    gross: float = 2.0,
    first_test: str = "2023-01-01",
    n_trials_extra: int = 0,
    cap: float = 0.10,
    buffer: float = 0.0,
    tag: str = "",
    funding_floor: float | None = None,
    min_short_age_h: int | None = None,
    neutralize: bool = False,
    vol_target: float | None = None,
    long_hedge: bool = False,
    progress: Callable[[str], None] = print,
) -> dict[str, Any]:
    end = final_block_start()
    ds = build_dataset(top, end, rebalance_h)
    p, feats, X, fe = ds.p, ds.feats, ds.X, ds.fe
    idx = pd.DatetimeIndex(p["close"].index)
    progress(
        f"panel : {p['close'].shape[1]} contrats éligibles au moins une fois, fin {end:%Y-%m-%d}"
    )
    folds = model.quarterly_folds(pd.Timestamp(first_test, tz="UTC"), end)
    costs = settings.load_costs().venues["binance_um"]
    cost_levels = {
        "maker": costs.maker_bp,
        "taker": costs.taker_bp + costs.half_spread_bp + costs.slippage_bp,
        "stress": costs.taker_bp + costs.half_spread_bp + costs.slippage_bp + 5.0,
    }
    data_hash = trials.config_hash(
        {"symbols": list(p["close"].columns), "end": str(end), "n": len(idx)}
    )
    results: dict[str, Any] = {
        "end": str(end),
        "n_symbols": int(p["close"].shape[1]),
        "n_rows": int(len(X)),
        "features": sorted(feats),
        "configs": {},
    }
    curves = {}
    for h in horizons:
        y, y_ic = labels(ds, h)
        for name in models:
            n_smooth = max(1, h // rebalance_h)
            cfg = {
                "model": name,
                "target": "relatif_net_funding_ajuste_vol",
                "smooth": n_smooth,
                "cap": cap,
                "weights": "rang/vol, neutre somme et beta BTC",
                "horizon_h": h,
                "top": top,
                "rebalance_h": rebalance_h,
                "gross": gross,
                "first_test": first_test,
                "features": sorted(feats),
                "buffer": buffer,
                **({"funding_floor_h": funding_floor} if funding_floor is not None else {}),
                **({"min_short_age_h": min_short_age_h} if min_short_age_h is not None else {}),
                **({"neutralize": "taille, volatilite"} if neutralize else {}),
                **({"vol_target": vol_target, "dd_limit_30j": 0.10} if vol_target else {}),
                **({"jambes": "longs alts, courts BTC/ETH"} if long_hedge else {}),
                "execution": "ideal + limite simulee (T-10.4)",
            }
            tid = trials.start(HYPOTHESIS, cfg, data_hash)
            try:
                pred = model.walk_forward(X, y, folds, h, MODELS[name])
                ic = model.rank_ic(pred, y_ic)
                target = target_and_weights(
                    ds,
                    pred,
                    h,
                    rebalance_h,
                    gross,
                    cap,
                    buffer,
                    funding_floor,
                    min_short_age_h,
                    neutralize,
                    long_hedge,
                )
                target = overlay(ds, target, vol_target)
                n_trials = trials.n_trials() + n_trials_extra
                res: dict[str, Any] = {
                    "trial_id": tid,
                    "ic_mean": float(ic.mean()),
                    "ic_t": float(ic.mean() / ic.std() * np.sqrt(len(ic))),
                    "ic_by_year": _by(ic, "Y"),
                    "ic_by_fold": _by(ic, "Q"),
                }
                start = pd.Timestamp(first_test, tz="UTC")
                sims = {
                    lvl: portfolio.simulate(target, p["close"], fe, c)
                    for lvl, c in cost_levels.items()
                }
                for lvl, th in (("limite", 0.0), ("limite_file", 2.0)):
                    sims[lvl] = portfolio.simulate_limit(
                        target,
                        p["close"],
                        p["high"],
                        p["low"],
                        fe,
                        cost_levels["maker"],
                        cost_levels["taker"],
                        through_bp=th,
                    )
                for lvl, sim in sims.items():
                    c = cost_levels.get(lvl, cost_levels["maker"])
                    sim = sim[sim.index >= start]
                    d = daily(sim["net"])
                    rep = metrics.evaluate(d, 365, n_trials)
                    res[lvl] = {
                        "cost_bp_side": c,
                        "sharpe": round(rep.sharpe_annual, 3),
                        "dsr": round(rep.dsr, 3),
                        "ann_return": round(float(d.mean() * 365), 4),
                        "max_drawdown": round(rep.max_drawdown, 4),
                        "sharpe_by_year": _sharpe_by_year(d),
                        "turnover_daily": round(float(sim["turnover"].sum() / max(len(d), 1)), 3),
                        "gross_ann": round(float(daily(sim["gross"]).mean() * 365), 4),
                        "funding_ann": round(float(daily(sim["funding"]).mean() * 365), 4),
                        "cost_ann": round(float(daily(sim["cost"]).mean() * 365), 4),
                    }
                    if "filled" in sim:
                        res[lvl]["fill_rate"] = round(
                            float(sim["filled"].sum() / sim["turnover"].sum()), 3
                        )
                    curves[f"{name}_h{h}_{lvl}"] = (1 + d).cumprod()
                trials.finish(
                    tid,
                    "done",
                    sharpe_net=res["limite"]["sharpe"],
                    dsr=res["limite"]["dsr"],
                    n_trades=int(len(target)),
                )
            except Exception:
                trials.finish(tid, "failed")
                raise
            results["configs"][f"{name}_h{h}"] = res
            progress(
                f"{name} h={h} : IC {res['ic_mean']:.4f} (t={res['ic_t']:.1f}), "
                f"Sharpe net maker idéal {res['maker']['sharpe']}, limite simulée "
                f"{res['limite']['sharpe']} (remplis {res['limite']['fill_rate']:.0%}), "
                f"taker {res['taker']['sharpe']}"
            )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"rapport{tag}.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    pd.DataFrame(curves).to_csv(OUT / f"courbes{tag}.csv")
    return results


def report_path() -> Path:
    return OUT / "rapport.json"
