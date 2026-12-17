"""Backtest d'une hypothèse : règle de la fiche, walk-forward, registre, verdict (EPIC-5).

Règle « écart extrême » (retour à la moyenne ou suivi de tendance) :
- entrée à la clôture de t quand |signal| > seuil (hors régime exclu, connu à t, et
  seulement aux heures UTC autorisées si ``hours`` est donné) ;
  position = −signe(signal) pour un retour à la moyenne, +signe pour une tendance ;
- sortie après ``hold`` minutes, ou dès que le signal repasse de l'autre côté de 0 ;
- exécution par le moteur (ouverture de t+1, coûts de la venue, funding s'il y a lieu).

Le signal est la première colonne de la feature, ou ``column`` si elle est donnée
(ex. ``z`` pour ``funding``, dont la première colonne est le taux brut).

Mesures hors échantillon : rendements nets journaliers des blocs de test walk-forward
(le premier bloc ne sert jamais de test). Sharpe annualisé (365 j), DSR avec le N global
du registre, nombre de trades = entrées. Le bloc final n'est jamais lu ici.
"""

from __future__ import annotations

import json
from typing import Any, Literal

import numpy as np
import pandas as pd

from quant.backtest import events as ev
from quant.backtest import market
from quant.backtest import vectorized as vb
from quant.lab import ic, journal, metrics, split, trials, verdict, walkforward

Direction = Literal["reversion", "tendance"]
Side = Literal["deux", "long", "court"]
Orders = Literal["marche", "limite"]
LIMIT_TTL = 5  # barres avant annulation d'un ordre limite non rempli
LIMIT_PENETRATION_BP = 1.0  # file d'attente : le prix doit traverser la limite d'1 pb
# Entrées en limite (un signal peut être manqué) ; sorties en limite, puis au marché.
DAYS_PER_YEAR = 365.0


class ExtremeRule:
    """Machine à états d'une position, pas à pas : la même règle sert au backtest
    (``extreme_rule``) et au paper trading (une décision par barre close)."""

    def __init__(
        self,
        threshold: float,
        hold: int,
        direction: Direction = "reversion",
        size: float = 1.0,
        side: Side = "deux",
    ) -> None:
        self.threshold, self.hold, self.size, self.side = threshold, hold, size, side
        self.sgn = -1.0 if direction == "reversion" else 1.0
        self.pos, self.since = 0.0, 0

    def step(self, v: float, blocked: bool = False) -> float:
        if self.pos != 0.0:
            self.since += 1
            crossed = np.isfinite(v) and (v * self.pos * self.sgn) <= 0  # revenu de l'autre côté
            if self.since >= self.hold or crossed:
                self.pos = 0.0
        if self.pos == 0.0 and np.isfinite(v) and abs(v) > self.threshold and not blocked:
            new = self.sgn * np.sign(v) * self.size
            if (self.side == "long" and new < 0) or (self.side == "court" and new > 0):
                new = 0.0
            self.pos, self.since = float(new), 0
        return self.pos


def extreme_rule(
    signal: pd.Series,
    threshold: float,
    hold: int,
    direction: Direction = "reversion",
    blocked: pd.Series | None = None,
    size: float = 1.0,
    side: Side = "deux",
) -> pd.Series:
    """Position cible décidée à chaque clôture (machine à états, causale).

    ``side`` limite les entrées aux positions longues ou courtes (« deux » : les deux).
    """
    z = signal.to_numpy(dtype="float64")
    block = (
        blocked.reindex(signal.index).fillna(False).to_numpy(dtype=bool)
        if blocked is not None
        else np.zeros(len(z), dtype=bool)
    )
    rule = ExtremeRule(threshold, hold, direction, size, side)
    out = np.array([rule.step(float(v), bool(b)) for v, b in zip(z, block, strict=True)])
    return pd.Series(out, index=signal.index, name="target")


def pick(frame: pd.DataFrame, column: str | None) -> pd.Series:
    """Colonne du signal : ``column`` si donnée, sinon la première."""
    if column is None:
        return frame.iloc[:, 0]
    hits = [c for c in frame.columns if c == column or str(c).endswith(f":{column}")]
    if len(hits) != 1:
        raise KeyError(f"colonne {column!r} absente ; colonnes : {list(frame.columns)}")
    return frame[hits[0]]


def daily(r: pd.Series) -> pd.Series:
    return r.resample("1D").sum()


def run(
    hypothesis_id: str,
    feature: str,
    threshold: float,
    hold: int,
    direction: Direction = "reversion",
    venue: str | None = None,
    symbols: list[str] | None = None,
    exclude_regime: str | None = None,
    hours: list[int] | None = None,
    column: str | None = None,
    side: Side = "deux",
    orders: Orders = "marche",
) -> dict[str, Any]:
    """Backtest net de coûts sur la partie recherche ; essai inscrit, verdict régénéré."""
    from quant import settings
    from quant.data.panel import build_panel, fingerprint

    hyp = journal.require_testable(hypothesis_id)
    syms = symbols or hyp.instruments
    ven = venue or str(hyp.parametres.get("venue", "binance_spot"))
    spec = ic.parse_spec(feature)
    cfg = {
        "kind": "backtest",
        "feature": spec.to_dict(),
        "seuil": threshold,
        "hold_min": hold,
        "direction": direction,
        "venue": ven,
        "symbols": syms,
        "exclude_regime": exclude_regime,
        "heures_utc": sorted(hours) if hours else None,
        "colonne": column,
        "cote": side,
        "ordres": orders,
    }
    panels = {s: split.research_part(build_panel(s)) for s in syms}
    tid = trials.start(hyp.id, cfg, "|".join(fingerprint(p) for p in panels.values()))
    try:
        out = _evaluate(hyp.id, spec, panels, cfg, ven, threshold, hold, direction)
    except Exception:
        trials.finish(tid, "failed")
        raise
    m = out["oos"]
    trials.finish(tid, "done", sharpe_net=m["sharpe_net"], dsr=m["dsr"], n_trades=m["n_trades"])
    out["trial_id"] = tid
    dest = settings.REPORTS / "lab" / hyp.id
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "backtest.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    verdict.build(hyp.id)
    return out


def _evaluate(
    hyp_id: str,
    spec: Any,
    panels: dict[str, pd.DataFrame],
    cfg: dict[str, Any],
    venue: str,
    threshold: float,
    hold: int,
    direction: Direction,
    signals: dict[str, pd.Series] | None = None,
) -> dict[str, Any]:
    """``signals`` : signaux déjà calculés par instrument (combinaison), sinon ``spec``."""
    from quant import settings

    size = 1.0 / len(panels)
    max_lev = settings.load_risk().max_leverage
    per: dict[str, Any] = {}
    nets, grosses, costs, funds = [], [], [], []
    n_trades = 0
    for sym, panel in panels.items():
        mk = market.load(sym, venue)
        bars = split.research_part(mk.bars)
        raw = signals[sym] if signals is not None else pick(spec.compute(panel), cfg.get("colonne"))
        sig = raw.reindex(bars.index)
        blocked = None
        if cfg["exclude_regime"]:
            probs = ic.latest_regimes(sym)
            if probs is not None:
                reg = ic.regime_at(probs, pd.DatetimeIndex(bars.index))
                blocked = reg == cfg["exclude_regime"]
        if cfg["heures_utc"]:
            off = ~pd.Series(
                pd.DatetimeIndex(bars.index).hour.isin(cfg["heures_utc"]), index=bars.index
            )
            blocked = off if blocked is None else (blocked | off)
        tgt = extreme_rule(sig, threshold, hold, direction, blocked, size, cfg.get("cote", "deux"))
        limit = cfg.get("ordres", "marche") == "limite"
        if limit:
            pol = ev.OrderPolicy(
                kind="limit",
                ttl=LIMIT_TTL,
                penetration_bp=LIMIT_PENETRATION_BP,
                fallback_exit=True,
            )
            res: vb.Result = ev.run(
                bars, tgt, mk.cost, policy=pol, funding=mk.funding, max_leverage=max_lev
            )
        else:
            res = vb.run(bars, tgt, mk.cost, funding=mk.funding, max_leverage=max_lev)
        held = res.held
        entries = int(((held != 0) & (held.shift(fill_value=0.0) == 0)).sum())
        n_trades += entries
        s = res.summary()
        per[sym] = {
            "trades": entries,
            "brut": round(s["gross"], 5),
            "couts": round(s["costs"], 5),
            "funding": round(s["funding"], 5),
            "net": round(s["net"], 5),
            "brut_par_trade_pb": round(s["gross"] / max(entries, 1) / size * 1e4, 2),
            "cout_aller_retour_pb": round(2 * mk.cost.rate("maker" if limit else "taker") * 1e4, 2),
            "signaux": int(((tgt != 0) & (tgt.shift(fill_value=0.0) == 0)).sum()),
        }
        nets.append(daily(res.net))
        grosses.append(daily(res.gross))
        costs.append(daily(res.costs))
        funds.append(daily(res.funding))
    net = pd.concat(nets, axis=1).fillna(0).sum(axis=1)
    gross = pd.concat(grosses, axis=1).fillna(0).sum(axis=1)
    fl = list(walkforward.folds(pd.DatetimeIndex(net.index), horizon="1D", embargo="1D"))
    oos_mask = np.zeros(len(net), dtype=bool)
    folds_out = []
    for f in fl:
        oos_mask |= f.test
        r = net[f.test]
        folds_out.append(
            {
                **f.to_dict(),
                "net": round(float(r.sum()), 5),
                "sharpe": round(metrics.sharpe(r) * np.sqrt(DAYS_PER_YEAR), 3),
            }
        )
    oos = net[oos_mask]
    n_all = trials.n_trials()  # inclut l'essai en cours, inscrit avant le calcul
    rep = metrics.evaluate(oos, DAYS_PER_YEAR, n_all)
    oos_trades = round(n_trades * oos_mask.mean())
    return {
        "hypothesis_id": hyp_id,
        "config": cfg,
        "research_end": split.final_block_start().isoformat(),
        "instruments": per,
        "folds": folds_out,
        "oos": {
            "sharpe_net": round(rep.sharpe_annual, 4),
            "dsr": round(rep.dsr, 4),
            "psr": round(rep.psr, 4),
            "n_trades": int(oos_trades),
            "jours": rep.n_obs,
            "perte_max": round(rep.max_drawdown, 4),
            "n_essais": n_all,
        },
        "courbe": {
            "jour": [d.strftime("%Y-%m-%d") for d in net.index],
            "brut": np.round(gross.cumsum().to_numpy(), 5).tolist(),
            "net": np.round(net.cumsum().to_numpy(), 5).tolist(),
            "oos": oos_mask.astype(int).tolist(),
        },
    }
