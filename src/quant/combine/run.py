"""Backtest du modèle combiné (UC-4, T-6.1) : registre -> ridge walk-forward -> règle.

Pour chaque instrument : signaux admis (orientés par leur signe, standardisés par leur
écart-type glissant passé), cible = rendement futur sur ``horizon`` minutes (module
labels), poids ridge estimés sur l'apprentissage de chaque pli, prévision sur son test
seulement. La prévision, en z-score glissant passé, passe par la même règle « écart
extrême » et le même moteur que les hypothèses ; l'essai est inscrit avant le calcul.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from quant.combine import model, registry
from quant.lab import backtest, ic, journal, split, trials, verdict, walkforward
from quant.labels.forward import forward_return

Z_WINDOW = 30 * 1440


def _zscore(s: pd.Series, window: int = Z_WINDOW) -> pd.Series:
    """Division par l'écart-type glissant passé (aucune donnée future)."""
    return s / s.rolling(window, min_periods=window // 3).std()


def signal_frame(
    panel: pd.DataFrame, symbol: str, entries: list[registry.SignalEntry]
) -> pd.DataFrame:
    cols = {}
    for e in entries:
        if symbol not in e.instruments:
            continue
        raw = backtest.pick(ic.parse_spec(e.feature).compute(panel), e.column)
        cols[e.id] = _zscore(e.sign * raw)
    return pd.DataFrame(cols, index=panel.index)


def forecasts(
    panels: dict[str, pd.DataFrame],
    entries: list[registry.SignalEntry],
    horizon: int,
    alpha: float,
) -> tuple[dict[str, pd.Series], dict[str, pd.DataFrame]]:
    out, weights = {}, {}
    for sym, panel in panels.items():
        x = signal_frame(panel, sym, entries)
        if x.empty:
            continue
        y = forward_return(panel["close"], horizon)
        fl = list(
            walkforward.folds(pd.DatetimeIndex(x.index), horizon=f"{horizon}min", embargo="1D")
        )
        comb = model.walk_forward(x, y, fl, fit=lambda a, b: model.ridge(a, b, alpha))
        out[sym] = _zscore(comb.forecast)
        weights[sym] = comb.weights
    return out, weights


def run(
    hypothesis_id: str,
    threshold: float,
    hold: int,
    horizon: int,
    alpha: float = 1.0,
    venue: str | None = None,
    orders: backtest.Orders = "limite",
    allow_candidates: bool = True,
) -> dict[str, Any]:
    from quant import settings
    from quant.data.panel import build_panel, fingerprint

    hyp = journal.require_testable(hypothesis_id)
    entries = registry.eligible(
        registry.load(), [str(f) for f in hyp.features], allow_candidates=allow_candidates
    )
    ven = venue or str(hyp.parametres.get("venue", "binance_spot"))
    cfg: dict[str, Any] = {
        "kind": "combinaison",
        "signaux": [{"id": e.id, "version": e.version, "statut": e.statut} for e in entries],
        "alpha": alpha,
        "horizon_min": horizon,
        "seuil": threshold,
        "hold_min": hold,
        "direction": "tendance",
        "venue": ven,
        "symbols": hyp.instruments,
        "exclude_regime": None,
        "heures_utc": None,
        "cote": "deux",
        "ordres": orders,
    }
    panels = {s: split.research_part(build_panel(s)) for s in hyp.instruments}
    tid = trials.start(hyp.id, cfg, "|".join(fingerprint(p) for p in panels.values()))
    try:
        sig, weights = forecasts(panels, entries, horizon, alpha)
        panels = {s: p for s, p in panels.items() if s in sig}
        out = backtest._evaluate(
            hyp.id, None, panels, cfg, ven, threshold, hold, "tendance", signals=sig
        )
    except Exception:
        trials.finish(tid, "failed")
        raise
    m = out["oos"]
    trials.finish(tid, "done", sharpe_net=m["sharpe_net"], dsr=m["dsr"], n_trades=m["n_trades"])
    out["trial_id"] = tid
    out["poids"] = {
        s: w.assign(test_start=w["test_start"].astype(str)).round(6).to_dict(orient="records")
        for s, w in weights.items()
    }
    dest = settings.REPORTS / "lab" / hyp.id
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "backtest.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    verdict.build(hyp.id)
    return out
