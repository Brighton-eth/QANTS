"""IC de Spearman par horizon et par régime (FR-LAB-04, T-3.3).

L'IC est la corrélation de rang entre la valeur d'une feature à la clôture de la minute t
et le rendement log de t à t + h. Les fenêtres se chevauchent : la statistique t utilise
n_eff = n / h observations indépendantes (approximation prudente).
Le régime est celui connu à t : probabilités walk-forward de l'heure close précédente.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from quant.labels.forward import forward_return

HORIZONS = (1, 5, 15, 60, 240)
REGIMES = ("Calme", "Actif", "Stress")
MIN_OBS = 500


def spearman(x: pd.Series, y: pd.Series) -> tuple[float, int]:
    """Corrélation de rang sur les paires finies ; (nan, n) si trop peu de points."""
    m = np.isfinite(x.to_numpy(dtype="float64")) & np.isfinite(y.to_numpy(dtype="float64"))
    n = int(m.sum())
    if n < 3:
        return float("nan"), n
    rx = x[m].rank().to_numpy()
    ry = y[m].rank().to_numpy()
    if rx.std() == 0 or ry.std() == 0:
        return float("nan"), n
    return float(np.corrcoef(rx, ry)[0, 1]), n


def ic_row(signal: pd.Series, target: pd.Series, h: int) -> dict[str, Any]:
    ic, n = spearman(signal, target)
    n_eff = n / h
    t = ic * np.sqrt(max(n_eff - 2, 1.0)) / np.sqrt(max(1 - ic**2, 1e-12)) if n else float("nan")
    ok = n >= MIN_OBS and np.isfinite(ic)
    return {
        "h": h,
        "ic": round(ic, 5) if ok else None,
        "n": n,
        "n_eff": round(n_eff, 1),
        "t": round(float(t), 2) if ok else None,
    }


def ic_by_horizon(
    signal: pd.Series, close: pd.Series, horizons: tuple[int, ...] = HORIZONS
) -> list[dict[str, Any]]:
    sig = signal.reindex(close.index)
    return [ic_row(sig, forward_return(close, h), h) for h in horizons]


def regime_at(probs: pd.DataFrame, index: pd.DatetimeIndex) -> pd.Series:
    """Régime dominant connu à chaque minute.

    ``probs`` : colonnes ts, p_calme, p_actif, p_stress ; la ligne ts = H résume l'heure
    [H, H+1h) et n'est connue qu'à H + 1 h : on décale d'une heure avant l'appariement.
    """
    p = probs.sort_values("ts")
    cols = ["p_calme", "p_actif", "p_stress"]
    known = pd.DataFrame(
        {
            "ts": pd.to_datetime(p["ts"], utc=True) + pd.Timedelta(hours=1),
            "regime": np.asarray(REGIMES)[p[cols].to_numpy().argmax(axis=1)],
        }
    )
    left = pd.DataFrame({"ts": pd.DatetimeIndex(index)})
    out = pd.merge_asof(left, known, on="ts", direction="backward")
    return pd.Series(out["regime"].to_numpy(), index=index, name="regime")


def ic_by_regime(
    signal: pd.Series,
    close: pd.Series,
    regime: pd.Series,
    horizons: tuple[int, ...] = HORIZONS,
) -> dict[str, list[dict[str, Any]]]:
    sig = signal.reindex(close.index)
    reg = regime.reindex(close.index)
    fwd = {h: forward_return(close, h) for h in horizons}
    out: dict[str, list[dict[str, Any]]] = {}
    for name in REGIMES:
        m = (reg == name).to_numpy()
        out[name] = [ic_row(sig[m], fwd[h][m], h) for h in horizons]
    return out


def ic_by_fold(
    signal: pd.Series,
    close: pd.Series,
    test_masks: list[np.ndarray],
    horizons: tuple[int, ...] = HORIZONS,
) -> dict[str, Any]:
    """IC sur chaque bloc de test walk-forward, et stabilité du signe entre blocs.

    ``stable`` : part des blocs (IC calculable) dont le signe est celui de l'IC moyen.
    """
    sig = signal.reindex(close.index)
    fwd = {h: forward_return(close, h) for h in horizons}
    per = [[ic_row(sig[m], fwd[h][m], h) for h in horizons] for m in test_masks]
    stable = []
    for j, h in enumerate(horizons):
        vals = [row[j]["ic"] for row in per if row[j]["ic"] is not None]
        mean = float(np.mean(vals)) if vals else float("nan")
        same = sum(np.sign(v) == np.sign(mean) for v in vals) / len(vals) if vals else None
        stable.append(
            {
                "h": h,
                "ic_mean": round(mean, 5) if vals else None,
                "stable": round(float(same), 2) if same is not None else None,
            }
        )
    return {"per_fold": per, "summary": stable}


def report(
    features: pd.DataFrame,
    close: pd.Series,
    regime: pd.Series | None = None,
    horizons: tuple[int, ...] = HORIZONS,
    test_masks: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """IC de chaque colonne par horizon, par régime et par bloc walk-forward si fournis."""
    out: dict[str, Any] = {"horizons": list(horizons), "features": {}}
    for col in features.columns:
        entry: dict[str, Any] = {"all": ic_by_horizon(features[col], close, horizons)}
        if regime is not None:
            entry["regime"] = ic_by_regime(features[col], close, regime, horizons)
        if test_masks:
            entry["folds"] = ic_by_fold(features[col], close, test_masks, horizons)
        out["features"][str(col)] = entry
    if regime is not None:
        share = regime.reindex(close.index).value_counts(normalize=True)
        out["regime_share"] = {k: round(float(share.get(k, 0.0)), 4) for k in REGIMES}
    return out


def parse_spec(text: str) -> Any:
    """« ret_z:h=240,window=1440 » -> FeatureSpec (entiers et réels reconnus)."""
    from quant.features import FeatureSpec

    name, _, args = text.partition(":")
    params: dict[str, Any] = {}
    for kv in filter(None, args.split(",")):
        k, _, v = kv.partition("=")
        try:
            params[k.strip()] = int(v)
        except ValueError:
            params[k.strip()] = float(v)
    return FeatureSpec.of(name.strip(), **params)


def latest_regimes(symbol: str) -> pd.DataFrame | None:
    """Probabilités walk-forward les plus récentes (data/regimes/<version>/), si présentes."""
    from quant import settings

    files = sorted(
        (settings.DATA / "regimes").glob(f"*/instrument={symbol}.parquet"),
        key=lambda p: p.stat().st_mtime,
    )
    return pd.read_parquet(files[-1]) if files else None


def _evaluate(
    hyp_id: str,
    fs: list[Any],
    sym: str,
    panel: pd.DataFrame,
    with_folds: bool,
    horizons: tuple[int, ...] = HORIZONS,
) -> dict[str, Any]:
    from quant.lab import walkforward

    feats = pd.concat([f.compute(panel) for f in fs], axis=1)
    probs = latest_regimes(sym)
    regime = regime_at(probs, pd.DatetimeIndex(panel.index)) if probs is not None else None
    masks = None
    fold_info: list[dict[str, object]] = []
    if with_folds:
        fl = list(
            walkforward.folds(
                pd.DatetimeIndex(panel.index), horizon=f"{max(horizons)}min", embargo="1D"
            )
        )
        masks = [f.test for f in fl]
        fold_info = [f.to_dict() for f in fl]
    rep = report(feats, panel["close"], regime, horizons=horizons, test_masks=masks)
    if fold_info:
        rep["folds"] = fold_info
    rep["period"] = [str(panel.index[0]), str(panel.index[-1])]
    return rep


def _write(hyp_id: str, name: str, out: dict[str, Any]) -> None:
    import json

    from quant import settings

    dest = settings.REPORTS / "lab" / hyp_id
    dest.mkdir(parents=True, exist_ok=True)
    (dest / name).write_text(json.dumps(out, indent=1, ensure_ascii=False))


def run(
    hypothesis_id: str,
    specs: list[str],
    symbols: list[str] | None = None,
    horizons: tuple[int, ...] = HORIZONS,
) -> dict[str, Any]:
    """IC d'une hypothèse sur la partie recherche ; essai inscrit au registre, rapport JSON.
    ``horizons`` en minutes (défaut 1 à 240 ; signaux lents : jusqu'à 1440)."""
    from quant.data.panel import build_panel, fingerprint
    from quant.lab import journal, split, trials, verdict

    hyp = journal.require_testable(hypothesis_id)
    fs = [parse_spec(s) for s in specs]
    syms = symbols or hyp.instruments
    boundary = split.final_block_start()
    out: dict[str, Any] = {
        "hypothesis_id": hyp.id,
        "features": [f.to_dict() for f in fs],
        "research_end": boundary.isoformat(),
        "instruments": {},
    }
    for sym in syms:
        panel = split.research_part(build_panel(sym))
        tid = trials.start(
            hyp.id,
            {"kind": "ic", "symbol": sym, "features": out["features"], "horizons": horizons},
            fingerprint(panel),
        )
        try:
            rep = _evaluate(hyp.id, fs, sym, panel, with_folds=True, horizons=horizons)
        except Exception:
            trials.finish(tid, "failed")
            raise
        trials.finish(tid, "done")
        out["instruments"][sym] = {**rep, "trial_id": tid}
    _write(hyp.id, "ic.json", out)
    verdict.build(hyp.id)
    return out


def run_final(
    hypothesis_id: str, specs: list[str], symbols: list[str] | None = None, *, confirm: bool
) -> dict[str, Any]:
    """IC sur le bloc final : une seule lecture par signal, inscrite avant lecture."""
    from quant.data.panel import build_panel
    from quant.lab import final, journal, split, trials, verdict

    hyp = journal.require_testable(hypothesis_id)
    fs = [parse_spec(s) for s in specs]
    syms = sorted(symbols or hyp.instruments)
    feats = [f.to_dict() for f in fs]
    tid = final.unlock(
        hyp.id, {"symbols": syms, "features": feats, "horizons": HORIZONS}, confirm=confirm
    )
    out: dict[str, Any] = {
        "hypothesis_id": hyp.id,
        "features": feats,
        "final_start": split.final_block_start().isoformat(),
        "trial_id": tid,
        "instruments": {},
    }
    try:
        for sym in syms:
            panel = final.final_part(build_panel(sym))
            out["instruments"][sym] = _evaluate(hyp.id, fs, sym, panel, with_folds=False)
    except Exception:
        trials.finish(tid, "failed")
        raise
    trials.finish(tid, "done")
    _write(hyp.id, "ic_final.json", out)
    verdict.build(hyp.id)
    return out
