"""Mesure de la qualité d'exécution du paper trading (FR-EXE-04, T-7.3).

Lit le journal JSON lignes d'une journée (``data/paper/<jour>.jsonl``) et calcule, pour
chaque exécution et chaque décision :

- glissement : écart entre le prix d'exécution et le prix attendu, en pb, positif = coût ;
- markout à +1, +5 et +30 min : variation du prix après l'exécution dans le sens du trade,
  en pb, positif = favorable (un markout négatif signale une sélection adverse) ;
- implementation shortfall : coût total d'une décision par rapport au prix de décision
  (prix d'exécution, frais, et part non exécutée valorisée au prix suivant), en pb du
  notionnel visé.

Les écarts de rapprochement et les coupures sont repris tels quels.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HORIZONS = (1, 5, 30)  # minutes


def load(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _ts(v: Any) -> pd.Timestamp:
    t = pd.Timestamp(v)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _closes(events: list[dict[str, Any]]) -> dict[str, pd.Series]:
    rows = [(e["symbol"], _ts(e["ts"]), float(e["close"])) for e in events if e["event"] == "barre"]
    if not rows:
        return {}
    df = pd.DataFrame(rows, columns=["symbol", "ts", "close"]).drop_duplicates(["symbol", "ts"])
    return {
        str(s): g.set_index("ts")["close"].sort_index() for s, g in df.groupby("symbol", sort=True)
    }


def _price_at(closes: pd.Series | None, t: pd.Timestamp) -> float:
    """Clôture de la barre close à ``t`` (ou la dernière avant), NaN au-delà du journal."""
    if closes is None or closes.empty or t > closes.index[-1]:
        return float("nan")
    i = closes.index.searchsorted(t, side="right") - 1
    return float(closes.iloc[i]) if i >= 0 else float("nan")


def executions(events: list[dict[str, Any]]) -> pd.DataFrame:
    closes = _closes(events)
    rows = []
    for e in events:
        if e["event"] != "execution" or not float(e.get("qty") or 0):
            continue
        t, sym = _ts(e["ts"]), str(e["symbol"])
        qty, px, exp = float(e["qty"]), float(e["prix"]), float(e.get("attendu", np.nan))
        side = float(np.sign(qty))
        row: dict[str, Any] = {
            "ts": t,
            "symbol": sym,
            "qty": qty,
            "prix": px,
            "attendu": exp,
            "notionnel": abs(qty) * px,
            "frais": float(e.get("frais") or 0.0),
            "maker": bool(e.get("maker")),
            "glissement_pb": side * (px - exp) / exp * 1e4 if np.isfinite(exp) else np.nan,
        }
        for h in HORIZONS:
            later = _price_at(closes.get(sym), t + pd.Timedelta(minutes=h))
            row[f"markout_{h}m_pb"] = side * (later - px) / px * 1e4
        rows.append(row)
    return pd.DataFrame(rows)


def decisions(events: list[dict[str, Any]]) -> pd.DataFrame:
    """Une ligne par décision (événement ``cible`` suivi d'un ordre) : quantité visée,
    quantité exécutée avant la décision suivante, implementation shortfall."""
    closes = _closes(events)
    out: list[dict[str, Any]] = []
    open_: dict[str, dict[str, Any]] = {}

    def close(sym: str, t_end: pd.Timestamp | None) -> None:
        d = open_.pop(sym, None)
        if d is None or not d["vise"]:
            return
        p0, side = d["prix"], float(np.sign(d["vise"]))
        cost = sum(q * (p - p0) for q, p in d["fills"]) + d["frais"]
        done = sum(q for q, _ in d["fills"])
        missing = d["vise"] - done
        p_end = _price_at(closes.get(sym), t_end) if t_end is not None else float("nan")
        miss_cost = missing * (p_end - p0) if np.isfinite(p_end) else 0.0
        notional = abs(d["vise"]) * p0
        out.append(
            {
                "ts": d["ts"],
                "symbol": sym,
                "sens": side,
                "vise": d["vise"],
                "execute": done,
                "taux_execution": done / d["vise"],
                "abandonnee": d["abandon"],
                "is_execution_pb": (cost / notional * 1e4) if done else np.nan,
                "is_total_pb": (cost + miss_cost) / notional * 1e4,
            }
        )

    for e in events:
        ev, sym = e["event"], str(e.get("symbol", "*"))
        t = _ts(e["ts"])
        if ev == "cible":
            close(sym, t)
            open_[sym] = {
                "ts": t,
                "prix": float(e.get("prix", np.nan)),
                "vise": 0.0,
                "fills": [],
                "frais": 0.0,
                "abandon": False,
            }
        elif sym in open_:
            d = open_[sym]
            if ev == "ordre":
                d["vise"] += float(e["qty"])
            elif ev == "execution" and float(e.get("qty") or 0):
                d["fills"].append((float(e["qty"]), float(e["prix"])))
                d["frais"] += float(e.get("frais") or 0.0)
            elif ev == "entree_abandonnee":
                d["abandon"] = True
                close(sym, t)
    for sym in list(open_):
        last = closes.get(sym)
        close(sym, last.index[-1] if last is not None and len(last) else None)
    return pd.DataFrame(out)


def _mean(s: pd.Series) -> float | None:
    s = s.dropna()
    return round(float(s.mean()), 2) if len(s) else None


def summarize(events: list[dict[str, Any]]) -> dict[str, Any]:
    ex, dec = executions(events), decisions(events)
    rep: dict[str, Any] = {
        "executions": len(ex),
        "decisions": len(dec),
        "entrees_abandonnees": sum(e["event"] == "entree_abandonnee" for e in events),
        "ecarts_rapprochement": sum(e["event"] == "ecart_rapprochement" for e in events),
        "coupures": [e.get("raison") for e in events if e["event"] == "coupe_circuit"],
    }
    if len(ex):
        rep |= {
            "notionnel": round(float(ex["notionnel"].sum()), 2),
            "frais": round(float(ex["frais"].sum()), 4),
            "part_maker": round(float(ex["maker"].mean()), 3),
            "glissement_moyen_pb": _mean(ex["glissement_pb"]),
            "glissement_max_pb": round(float(ex["glissement_pb"].max()), 2)
            if ex["glissement_pb"].notna().any()
            else None,
        }
        rep |= {f"markout_{h}m_pb": _mean(ex[f"markout_{h}m_pb"]) for h in HORIZONS}
    if len(dec):
        rep |= {
            "taux_execution_moyen": round(float(dec["taux_execution"].mean()), 3),
            "is_execution_pb": _mean(dec["is_execution_pb"]),
            "is_total_pb": _mean(dec["is_total_pb"]),
        }
    return rep


def build(day: str, journal_dir: Path, out_dir: Path) -> dict[str, Any]:
    events = load(journal_dir / f"{day}.jsonl")
    ex = executions(events)
    rep = {"jour": day, **summarize(events)}
    rep["detail"] = [
        {k: (v.isoformat() if isinstance(v, pd.Timestamp) else v) for k, v in r.items()}
        for r in ex.replace({np.nan: None}).to_dict("records")
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{day}.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8"
    )
    return rep
