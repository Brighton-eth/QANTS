"""Verdict automatique et rapport par hypothèse (FR-LAB-07, FR-UI-03, T-3.6).

Critères de passage (PRD) : Sharpe déflaté >= 0,95 hors échantillon, au moins 300 trades,
rentable après coûts. Les seuils viennent de la fiche (critere_succes).

Tant qu'aucun backtest net de coûts n'est inscrit au registre, le verdict est
« en attente de backtest » ; on publie alors un pré-filtre IC : un horizon passe si son IC
a |t| >= 3 sur chaque instrument, le même signe sur au moins 80 % des plis walk-forward,
ET un IC encore significatif (|t| >= 2, même signe) sur le pli le plus récent : un effet
qui s'est éteint ne passe pas.
Le pré-filtre n'est jamais un critère de validation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from quant.lab import journal, trials

Status = Literal["valide", "rejete", "en_attente"]
T_MIN = 3.0
STABLE_MIN = 0.8
T_RECENT_MIN = 2.0


@dataclass(frozen=True)
class Check:
    name: str
    threshold: float
    value: float | None
    ok: bool | None  # None : pas encore mesurable

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "seuil": self.threshold, "valeur": self.value, "ok": self.ok}


def decide(
    criteria: journal.Hypothesis, backtest: dict[str, Any] | None
) -> tuple[Status, list[Check]]:
    """Statut et détail des critères ; ``backtest`` : sharpe_net, dsr, n_trades hors échantillon."""
    c = criteria.critere_succes
    b = backtest or {}

    def chk(name: str, thr: float, key: str) -> Check:
        v = b.get(key)
        ok = None if v is None or not np.isfinite(v) else bool(v >= thr)
        return Check(name, thr, None if v is None else float(v), ok)

    checks = [
        chk("Sharpe déflaté hors échantillon", c.dsr_min, "dsr"),
        chk("Nombre de trades", float(c.trades_min), "n_trades"),
        chk("Sharpe net de coûts", c.sharpe_net_min, "sharpe_net"),
    ]
    if any(x.ok is None for x in checks):
        return "en_attente", checks
    return ("valide" if all(x.ok for x in checks) else "rejete"), checks


def ic_screen(ic_report: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Pré-filtre IC par feature et horizon, tous instruments confondus."""
    if not ic_report:
        return []
    insts = list(ic_report["instruments"].values())
    if not insts:
        return []
    out = []
    for feat in insts[0]["features"]:
        for j, h in enumerate(insts[0]["horizons"]):
            cells = []
            for r in insts:
                e = r["features"].get(feat)
                if e is None:
                    continue
                row = e["all"][j]
                folds = e.get("folds")
                stab = folds["summary"][j]["stable"] if folds else None
                last = folds["per_fold"][-1][j] if folds and folds["per_fold"] else None
                recent = last is not None and _alive(row["ic"], last)
                cells.append((row["ic"], row["t"], stab, recent))
            ok = bool(cells) and all(
                t is not None and abs(t) >= T_MIN and s is not None and s >= STABLE_MIN and rec
                for _, t, s, rec in cells
            )
            signs = {np.sign(c[0]) for c in cells if c[0] is not None}
            out.append(
                {
                    "feature": feat,
                    "h": h,
                    "ic": [c[0] for c in cells],
                    "t": [c[1] for c in cells],
                    "stable": [c[2] for c in cells],
                    "pli_recent": [c[3] for c in cells],
                    "passe": ok and len(signs) == 1,
                }
            )
    return out


def _alive(ic_all: float | None, last: dict[str, Any]) -> bool:
    """Le pli le plus récent confirme-t-il l'IC global (même signe, |t| >= 2) ?"""
    ic, t = last.get("ic"), last.get("t")
    if ic_all is None or ic is None or t is None:
        return False
    return bool(np.sign(ic) == np.sign(ic_all) and abs(t) >= T_RECENT_MIN)


def latest_backtest(hypothesis_id: str, trial_id: str | None = None) -> dict[str, Any] | None:
    """Essai de backtest retenu : ``trial_id`` s'il est donné (celui du rapport publié),
    sinon le dernier essai terminé avec des métriques (registre, ajout seul)."""
    cur = trials.current()
    cur = cur[(cur["hypothesis_id"] == hypothesis_id) & (cur["status"] == "done")]
    cur = cur.dropna(subset=["dsr", "sharpe_net", "n_trades"])
    if trial_id is not None and (cur["trial_id"] == trial_id).any():
        cur = cur[cur["trial_id"] == trial_id]
    if cur.empty:
        return None
    r = cur.iloc[-1]
    return {
        "trial_id": str(r["trial_id"]),
        "dsr": float(r["dsr"]),
        "sharpe_net": float(r["sharpe_net"]),
        "n_trades": float(r["n_trades"]),
    }


def build(hypothesis_id: str) -> dict[str, Any]:
    """Rapport de l'hypothèse : fiche, IC, plis, bloc final, verdict -> verdict.json."""
    from quant import settings

    hyp = journal.load(hypothesis_id)
    folder = settings.REPORTS / "lab" / hyp.id

    def read(name: str) -> dict[str, Any] | None:
        p = folder / name
        return json.loads(p.read_text()) if p.exists() else None

    ic_rep, ic_final = read("ic.json"), read("ic_final.json")
    bt_rep = read("backtest.json")
    bt = latest_backtest(hyp.id, bt_rep.get("trial_id") if bt_rep else None)
    status, checks = decide(hyp, bt)
    screen = ic_screen(ic_rep)
    out = {
        "id": hyp.id,
        "fiche": {
            "titre": hyp.titre,
            "intuition": hyp.intuition,
            "famille": hyp.famille,
            "instruments": hyp.instruments,
            "statut": hyp.statut,
            "horizon_min": hyp.etiquette.horizon_min,
        },
        "verdict": status,
        "criteres": [c.to_dict() for c in checks],
        "backtest": bt,
        "ic_prefiltre": screen,
        "ic_prefiltre_passe": any(s["passe"] for s in screen),
        "ic": ic_rep,
        "ic_final": ic_final,
        "backtest_rapport": bt_rep,
        "n_essais": trials.n_trials(hypothesis_id=hyp.id),
    }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "verdict.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out
