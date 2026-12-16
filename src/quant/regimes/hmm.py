"""Régimes de marché : HMM gaussien sur rendements horaires (FR-REG-01, FR-REG-02).

Paramètres estimés avant ``TRAIN_END`` ; ensuite probabilités filtrées par l'algorithme
forward, P(s_t | r_1..r_t). Jamais de lissage forward-backward. États ordonnés par volatilité.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
from scipy.stats import norm

from quant import settings
from quant.data import store

NAMES = ["Calme", "Actif", "Stress"]
TRAIN_END = "2025-12-01"
SEED = 7


@dataclass(frozen=True)
class HmmParams:
    start: np.ndarray
    trans: np.ndarray
    mu: np.ndarray
    sd: np.ndarray


def hourly_returns(close: pd.Series) -> pd.Series:
    """Rendements log horaires à partir des clôtures 1 min indexées par ts."""
    px = close.resample("1h").last().dropna()
    return np.log(px).diff().dropna()


def fit(r: np.ndarray, k: int = 3, seed: int = SEED) -> HmmParams:
    """Estime le HMM et ordonne les états par écart-type croissant."""
    m = GaussianHMM(n_components=k, covariance_type="diag", n_iter=200, random_state=seed)
    m.fit(r.reshape(-1, 1))
    sd = np.sqrt(m.covars_.reshape(-1))
    order = np.argsort(sd)
    return HmmParams(
        start=m.startprob_[order],
        trans=m.transmat_[np.ix_(order, order)],
        mu=m.means_.reshape(-1)[order],
        sd=sd[order],
    )


def filtered(r: np.ndarray, p: HmmParams) -> np.ndarray:
    """Probabilités filtrées P(s_t | r_1..r_t), récursion forward en log."""
    tiny = np.finfo(float).tiny  # une probabilité nulle estimée ne doit pas donner log(0)
    log_a = np.log(np.maximum(p.trans, tiny))
    la = np.log(np.maximum(p.start, tiny)) + norm.logpdf(r[0], p.mu, p.sd)
    out = np.empty((len(r), len(p.mu)))
    la -= logsumexp(la)
    out[0] = np.exp(la)
    for t in range(1, len(r)):
        la = logsumexp(la[:, None] + log_a, axis=0) + norm.logpdf(r[t], p.mu, p.sd)
        la -= logsumexp(la)
        out[t] = np.exp(la)
    return out


def regime_report(sym: str, r: pd.Series, train_end: str = TRAIN_END) -> dict[str, Any]:
    p = fit(r[r.index < train_end].to_numpy() * 100)
    probs = pd.DataFrame(filtered(r.to_numpy() * 100, p), index=r.index, columns=NAMES)
    last90 = probs.resample("D").mean().iloc[-90:]
    last365 = probs[probs.index >= probs.index[-1] - pd.Timedelta(days=365)]
    return {
        "instrument": sym,
        "as_of": probs.index[-1].isoformat(),
        "current": {k: round(float(v), 3) for k, v in probs.iloc[-1].items()},
        "states": [
            {
                "name": n,
                "mu_pct_h": round(float(a), 4),
                "sd_pct_h": round(float(b), 3),
                "stay": round(float(p.trans[i, i]), 4),
                "duration_h": round(float(1 / (1 - p.trans[i, i])), 1),
            }
            for i, (n, a, b) in enumerate(zip(NAMES, p.mu, p.sd, strict=True))
        ],
        "share_12m": {
            str(k): round(float(v), 3)
            for k, v in last365.idxmax(axis=1).value_counts(normalize=True).items()
        },
        "daily_90": [
            {
                "day": pd.Timestamp(str(d)).strftime("%Y-%m-%d"),
                "calme": round(float(x.Calme), 3),
                "actif": round(float(x.Actif), 3),
                "stress": round(float(x.Stress), 3),
            }
            for d, x in last90.iterrows()
        ],
        "train_end": train_end,
    }


def run_walk_forward() -> list[str]:
    """Régimes walk-forward -> data/regimes/<version>/ (probabilités et paramètres datés)."""
    from quant.regimes.walkforward import WalkForwardConfig, walk_forward

    cfg = WalkForwardConfig()
    out_dir = settings.DATA / "regimes" / cfg.version
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for inst in settings.instruments().of_kind("crypto"):
        if not store.has_bars(inst.symbol):
            continue
        close = store.read_bars(inst.symbol, ["ts", "close"]).set_index("ts")["close"]
        probs, params = walk_forward(hourly_returns(close), cfg)
        probs = probs.rename(columns={n: f"p_{n.lower()}" for n in NAMES})
        probs.insert(0, "instrument", inst.symbol)
        probs.rename_axis("ts").reset_index().to_parquet(
            out_dir / f"instrument={inst.symbol}.parquet", index=False
        )
        (out_dir / f"params_{inst.symbol}.json").write_text(
            json.dumps({"config": cfg.__dict__, "version": cfg.version, "fits": params}, indent=1)
        )
        last = probs.iloc[-1]
        lines.append(
            f"{inst.symbol} [{cfg.version}] {len(params)} estimations ; au {probs.index[-1]} : "
            f"calme {last.p_calme:.3f}, actif {last.p_actif:.3f}, stress {last.p_stress:.3f}"
        )
    return lines


def run() -> dict[str, Any]:
    out: dict[str, Any] = {"regimes": []}
    for inst in settings.instruments().of_kind("crypto"):
        if store.has_bars(inst.symbol):
            close = store.read_bars(inst.symbol, ["ts", "close"]).set_index("ts")["close"]
            out["regimes"].append(regime_report(inst.symbol, hourly_returns(close)))
    settings.ensure_dirs()
    (settings.REPORTS / "regimes.json").write_text(json.dumps(out, indent=1))
    return out
