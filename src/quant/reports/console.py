"""Assemble les rapports JSON et les injecte dans la console HTML (FR-UI-01)."""

from __future__ import annotations

import json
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
    (rep / "console_data.json").write_text(
        json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    )
    out = settings.CONSOLE / "index.html"
    out.write_text(render((settings.CONSOLE / "console.template.html").read_text(), data))
    return out
