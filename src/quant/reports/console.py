"""Assemble les rapports JSON et les injecte dans la console HTML (FR-UI-01)."""

from __future__ import annotations

import json
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from quant import settings

KEEP = (
    "instrument",
    "type",
    "first",
    "last",
    "bars",
    "coverage",
    "missing_minutes",
    "gap_episodes",
    "duplicates",
    "ohlc_errors",
    "extreme_moves",
    "extreme_top",
    "suspect_spikes",
    "zero_volume_bars",
    "top_gaps",
    "monthly_coverage",
    "status",
)


def console_data(
    quality: dict[str, Any],
    explore: dict[str, Any],
    regimes: dict[str, Any],
    period: tuple[str, str],
    forex: list[str],
    now: datetime,
) -> dict[str, Any]:
    inst = [{k: r[k] for k in KEEP} for r in quality["instruments"]]
    present = {r["instrument"] for r in inst}
    return {
        "generated": now.strftime("%Y-%m-%d %H:%M UTC"),
        "period": {"start": period[0], "end": period[1]},
        "instruments": inst,
        "pending": [p for p in forex if p not in present],
        "funding_checks": quality["funding"],
        "explore": explore["crypto"],
        "regimes": regimes["regimes"],
    }


EPIC_RE = re.compile(r"^\*\*(EPIC-\d+) · (.+?)\.\*\*\s*(.*)$")
TASK_RE = re.compile(r"^- \[([ xX])\] (T-\d+\.\d+) (.+)$")
TASK_ID = re.compile(r"T-\d+\.\d+")
PR_RE = re.compile(r"Merge pull request #(\d+)")


def parse_plan(prd: str) -> list[dict[str, Any]]:
    """EPIC et tâches du « Plan de livraison » du PRD, cases cochées comprises."""
    epics: list[dict[str, Any]] = []
    for line in prd.splitlines():
        if m := EPIC_RE.match(line.strip()):
            goal = m.group(3).removeprefix("Terminé quand : ").strip()
            epics.append({"id": m.group(1), "title": m.group(2), "goal": goal, "tasks": []})
        elif epics and (t := TASK_RE.match(line.strip())):
            epics[-1]["tasks"].append(
                {"id": t.group(2), "title": t.group(3), "done": t.group(1) != " ", "prs": []}
            )
    return epics


def parse_merges(log: str) -> list[dict[str, Any]]:
    """Fusions de PR GitHub lues dans ``git log --merges`` (sujet, corps, date)."""
    out = []
    for rec in log.split("\x1e"):
        parts = rec.strip("\n").split("\x1f")
        if len(parts) < 3 or not (m := PR_RE.search(parts[0])):
            continue
        body, date = parts[1].strip(), parts[2].strip()
        title = body.splitlines()[0] if body else parts[0]
        out.append(
            {
                "pr": int(m.group(1)),
                "title": title,
                "date": date[:10],
                "tasks": TASK_ID.findall(title),
            }
        )
    return sorted(out, key=lambda x: x["pr"])


def _git(root: Path, *args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True, timeout=20
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def git_merges(root: Path) -> list[dict[str, Any]]:
    return parse_merges(_git(root, "log", "--merges", "--format=%s%x1f%b%x1f%cI%x1e"))


def repo_url(remote: str) -> str | None:
    """URL web GitHub à partir de l'adresse du dépôt distant (https ou ssh)."""
    m = re.search(r"github\.com[:/]([^/\s]+)/([^/\s]+?)(?:\.git)?/?$", remote.strip())
    return f"https://github.com/{m.group(1)}/{m.group(2)}" if m else None


def progress(epics: list[dict[str, Any]], merges: list[dict[str, Any]]) -> dict[str, Any]:
    """Relie les PR aux tâches et calcule l'avancement par EPIC et global."""
    by_task: dict[str, list[int]] = {}
    for m in merges:
        for t in m["tasks"]:
            by_task.setdefault(t, []).append(m["pr"])
    n_done = n_all = 0
    for e in epics:
        for t in e["tasks"]:
            t["prs"] = by_task.get(t["id"], [])
        done = sum(t["done"] for t in e["tasks"])
        e["done"], e["total"] = done, len(e["tasks"])
        n_done, n_all = n_done + done, n_all + len(e["tasks"])
    started = [e["id"] for e in epics if 0 < e["done"] < e["total"]]
    current = (
        started[-1] if started else next((e["id"] for e in epics if e["done"] < e["total"]), None)
    )
    return {
        "epics": epics,
        "merges": merges[::-1],
        "done": n_done,
        "total": n_all,
        "current": current,
    }


DAILY_SQL = """
SELECT date_trunc('day', ts) AS d, arg_min(open, ts) AS o, arg_max(close, ts) AS c,
       max(high) AS h, min(low) AS l,
       sum(volume) AS v
FROM bars WHERE instrument = {sym} AND venue = {venue} GROUP BY 1 ORDER BY 1
"""
HOURLY_SQL = """
SELECT date_trunc('hour', ts) AS d, arg_min(open, ts) AS o, arg_max(close, ts) AS c,
       max(high) AS h, min(low) AS l,
       sum(volume) AS v
FROM bars WHERE instrument = {sym} AND venue = {venue}
  AND ts >= (SELECT max(ts) FROM bars WHERE instrument = {sym} AND venue = {venue})
            - INTERVAL 30 DAY
GROUP BY 1 ORDER BY 1
"""


def _rows(df: Any, fmt: str) -> dict[str, list[Any]]:
    return {
        "t": [x.strftime(fmt) for x in df["d"]],
        "o": [round(float(x), 6) for x in df["o"]],
        "c": [round(float(x), 6) for x in df["c"]],
        "h": [round(float(x), 6) for x in df["h"]],
        "l": [round(float(x), 6) for x in df["l"]],
        "v": [round(float(x), 2) for x in df["v"]],
    }


def prices(symbols: list[tuple[str, str]], root: Path | None = None) -> dict[str, Any]:
    """Clôture et volume journaliers (tout l'historique) et horaires (30 derniers jours)."""
    from quant.data import store

    out: dict[str, Any] = {}
    for sym, venue in symbols:
        if not store.has_bars(sym, venue, root):
            continue
        args = {"sym": store._lit(sym), "venue": store._lit(venue)}
        daily = store.query(DAILY_SQL.format(**args), root)
        hourly = store.query(HOURLY_SQL.format(**args), root)
        out[sym] = {
            "venue": venue,
            "daily": _rows(daily, "%Y-%m-%d"),
            "hourly": _rows(hourly, "%Y-%m-%dT%H:00"),
        }
    return out


def keep_missing_prices(new: dict[str, Any], previous: dict[str, Any]) -> dict[str, Any]:
    """Garde les prix publiés d'un instrument dont les barres manquent sur cette machine
    (forex HistData présent seulement sur le PC de l'utilisateur, pas dans le cloud)."""
    return {**{k: v for k, v in previous.items() if k not in new}, **new}


def hypotheses(folder: Path | None = None) -> list[dict[str, Any]]:
    """Fiches du journal (FR-LAB-01) : résumé pour la console, fiche invalide signalée."""
    from quant.lab import journal

    out: list[dict[str, Any]] = []
    for hid, h in journal.load_all(folder).items():
        if isinstance(h, str):
            out.append({"id": hid, "titre": h, "statut": "invalide"})
            continue
        out.append(
            {
                "id": h.id,
                "titre": h.titre,
                "famille": h.famille,
                "instruments": h.instruments,
                "statut": h.statut,
                "horizon_min": h.etiquette.horizon_min,
                "dsr_min": h.critere_succes.dsr_min,
                "trades_min": h.critere_succes.trades_min,
            }
        )
    return out


def lab_pages(folder: Path | None = None) -> dict[str, Any]:
    """Page par hypothèse (FR-UI-03) : verdict.json régénéré pour chaque fiche valide."""
    from quant.lab import journal, verdict

    out: dict[str, Any] = {}
    for hid, h in journal.load_all(folder).items():
        if not isinstance(h, str):
            out[hid] = verdict.build(hid)
    return out


def trials_summary(path: Path | None = None) -> dict[str, Any]:
    """Registre des essais (FR-LAB-02) : N total pour le Sharpe déflaté, meilleurs résultats."""
    from quant.lab import trials

    cur = trials.current(path)
    by_h: dict[str, int] = {}
    for hid in cur["hypothesis_id"]:
        by_h[str(hid)] = by_h.get(str(hid), 0) + 1
    done = cur[cur["status"] == "done"].dropna(subset=["dsr"]).sort_values("dsr", ascending=False)
    best = [
        {
            "trial_id": str(r["trial_id"]),
            "hypothesis_id": str(r["hypothesis_id"]),
            "sharpe_net": round(float(r["sharpe_net"]), 3),
            "dsr": round(float(r["dsr"]), 4),
            "n_trades": int(r["n_trades"]),
        }
        for r in done.head(5).to_dict("records")
    ]
    return {"n": len(cur), "by_hypothesis": by_h, "best": best}


def costs_summary(cfg: settings.CostsConfig) -> list[dict[str, Any]]:
    """Coût aller-retour par venue, en points de base (taker et maker)."""
    from quant.backtest.costs import CostModel

    return [
        {
            "venue": v,
            "taker_rt_bp": round(2 * CostModel.for_venue(v, cfg).rate("taker") * 1e4, 2),
            "maker_rt_bp": round(2 * CostModel.for_venue(v, cfg).rate("maker") * 1e4, 2),
        }
        for v in cfg.venues
    ]


def risk_limits(cfg: settings.RiskConfig) -> dict[str, Any]:
    """Limites de risk.yaml affichées telles quelles (aucune position : consommation nulle)."""
    return {
        "mode": cfg.mode,
        "risk_per_trade": cfg.risk_per_trade,
        "daily_loss_limit": cfg.daily_loss_limit,
        "max_leverage": cfg.max_leverage,
        "drawdown_to_paper": cfg.drawdown_to_paper,
        "capital_cap_eur": cfg.capital_cap_eur,
        "capital_tiers_eur": cfg.capital_tiers_eur,
    }


def risk_simulations(folder: Path | None = None) -> list[dict[str, Any]]:
    """Résumés de quant risk simulate (data/reports/risk/), sans les courbes."""
    d = folder or settings.REPORTS / "risk"
    keys = ("hypothesis_id", "capital_eur", "final_eur", "final_sans_risque_eur", "perte_max")
    out = []
    for f in sorted(d.glob("*.json")) if d.exists() else []:
        r = json.loads(f.read_text())
        out.append({**{k: r[k] for k in keys}, "evenements": r["evenements"]})
    return out


def render(template: str, data: dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    if "/*DATA*/null" not in template:
        raise ValueError("marqueur /*DATA*/null absent du gabarit de la console")
    return template.replace("/*DATA*/null", payload.replace("</", "<\\/"))


def build() -> Path:
    rep = settings.REPORTS
    cfg = settings.instruments()
    data = console_data(
        json.loads((rep / "quality.json").read_text()),
        json.loads((rep / "explore.json").read_text()),
        json.loads((rep / "regimes.json").read_text()),
        (cfg.period.start, cfg.period.end),
        [i.symbol for i in cfg.of_kind("forex")],
        datetime.now(UTC),
    )
    prd = settings.ROOT / "PRD.md"
    if prd.exists():
        data["progress"] = progress(parse_plan(prd.read_text()), git_merges(settings.ROOT))
        data["progress"]["repo"] = repo_url(_git(settings.ROOT, "remote", "get-url", "origin"))
    data["hypotheses"] = hypotheses()
    data["lab"] = lab_pages()
    data["risk"] = risk_limits(settings.load_risk())
    data["risk_sim"] = risk_simulations()
    data["trials"] = trials_summary()
    data["costs"] = costs_summary(settings.load_costs())
    data["prices"] = prices([(i.symbol, i.venue) for i in cfg.instruments])
    dest = rep / "console_data.json"
    if dest.exists():
        old = json.loads(dest.read_text(encoding="utf-8")).get("prices") or {}
        data["prices"] = keep_missing_prices(data["prices"], old)
    dest.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    out = settings.CONSOLE / "index.html"
    template = (settings.CONSOLE / "console.template.html").read_text(encoding="utf-8")
    out.write_text(render(template, data), encoding="utf-8")
    return out
