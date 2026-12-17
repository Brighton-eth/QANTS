"""Paper trading du modèle panel (T-10.6) sur le compte démo Binance ou le simulateur.

Cycle toutes les 8 h, à la clôture des barres 07, 15 et 23 h UTC :
1. barres closes et funding depuis l'API publique, décision par ``quant.xs.live`` ;
2. ordres limites (maker seulement) au dernier prix pour chaque écart de poids ;
3. 55 min plus tard : annulation du reste et ordres au marché (exécution de T-10.4).
Chaque minute : remontée des exécutions, rapprochement, coupe-circuit. Contrôle de risque
par contrat, avec un stop égal à la volatilité sur 8 h (horizon de révision).
Journal : data/paper/xs-AAAA-MM-JJ.jsonl.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from quant import settings
from quant.execution.broker import Broker, Kind, SimBroker
from quant.execution.router import Router
from quant.risk.killswitch import KillConfig, KillSwitch
from quant.risk.limits import RiskManager
from quant.xs.live import Decision, decide

MARKET_AFTER = pd.Timedelta(minutes=55)
KILL = KillConfig(max_data_age_s=600, max_heartbeat_age_s=600, max_slippage_bp=150)


def stop_fraction(daily_vol: float, rebalance_h: int = 8) -> float:
    """Perte plausible avant la prochaine révision : volatilité sur ``rebalance_h`` heures."""
    v = daily_vol * np.sqrt(rebalance_h / 24) if np.isfinite(daily_vol) else 0.05
    return float(max(v, 0.005))


@dataclass
class XsPaper:
    broker: Broker
    router: Router
    model: Any
    design: dict[str, Any]
    simulated: bool
    fetch: Callable[[pd.Timestamp], tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]]
    prices: Callable[[list[str]], dict[str, float]]
    events: list[dict[str, Any]] = field(default_factory=list)
    decision: Decision | None = None
    market_at: pd.Timestamp | None = None
    logged: int = 0

    def write(self, event: dict[str, Any]) -> None:
        e = {k: (str(v) if isinstance(v, pd.Timestamp) else v) for k, v in event.items()}
        self.events.append(e)
        folder = settings.DATA / "paper"
        folder.mkdir(parents=True, exist_ok=True)
        day = str(e.get("ts", ""))[:10] or "inconnu"
        with (folder / f"xs-{day}.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(e, ensure_ascii=False, default=str) + "\n")

    def flush_router(self) -> None:
        for e in self.router.journal[self.logged :]:
            self.write(e)
        self.logged = len(self.router.journal)

    def _symbols(self) -> list[str]:
        held = set(self.broker.positions())
        want = set(self.decision.weights.index) if self.decision else set()
        return sorted(held | want)

    def _send(self, now: pd.Timestamp, px: dict[str, float], kind: Kind) -> None:
        assert self.decision is not None
        rb = int(self.design["rebalance_h"])
        for sym in self._symbols():
            if sym not in px:
                self.write({"ts": now, "event": "prix_absent", "symbol": sym})
                continue
            frac = float(self.decision.weights.get(sym, 0.0))
            vol = float(self.decision.daily_vol.get(sym, np.nan))
            try:
                self.router.rebalance(
                    now, {sym: frac}, {sym: px[sym]}, stop_fraction(vol, rb), kind
                )
            except Exception as e:  # refus du compte (précision, contrat absent) : on journalise
                self.write({"ts": now, "event": "ordre_refuse", "symbol": sym, "raison": str(e)})
        self.flush_router()

    def on_decision(self, now: pd.Timestamp) -> None:
        bars, fund = self.fetch(now)
        self.decision = decide(self.model, self.design, bars, fund, now)
        d = self.decision
        self.write(
            {
                "ts": now,
                "event": "decision",
                "barre": d.ts,
                "univers": d.universe,
                "positions": len(d.weights),
                "levier_brut": round(float(d.weights.abs().sum()), 3),
                "poids": {k: round(float(v), 5) for k, v in d.weights.items()},
            }
        )
        px = self.prices(self._symbols())
        self._mark(now, px)
        self._send(now, px, "limit")
        self.market_at = now + MARKET_AFTER

    def on_market_leg(self, now: pd.Timestamp) -> None:
        for sym in self._symbols():
            try:
                self.broker.cancel(sym)
            except Exception as e:
                self.write(
                    {"ts": now, "event": "annulation_refusee", "symbol": sym, "raison": str(e)}
                )
        self.router.sync(now)
        px = self.prices(self._symbols())
        self._mark(now, px)
        self._send(now, px, "market")
        self.market_at = None

    def _mark(self, now: pd.Timestamp, px: dict[str, float]) -> None:
        if isinstance(self.broker, SimBroker):
            for s, p in px.items():
                self.broker.set_price(s, p, now)
        self.router.kill.on_data(now)
        self.router.kill.on_heartbeat(now)

    def on_minute(self, now: pd.Timestamp) -> None:
        if self.simulated:
            self._mark(now, self.prices(self._symbols()))
        else:
            self.router.kill.on_heartbeat(now)
            self.router.kill.on_data(now)
        self.router.sync(now)
        self.router.reconcile(now)
        reason = self.router.kill.tick(now)
        self.flush_router()
        if reason:
            self.write({"ts": now, "event": "coupe_circuit", "raison": reason})


def next_decision_time(now: pd.Timestamp, rebalance_h: int = 8, delay_s: int = 90) -> pd.Timestamp:
    """Prochaine clôture d'une barre de décision (00, 08, 16 h UTC) + délai de publication."""
    t = now.floor("h")
    while t.hour % rebalance_h != 0 or t + pd.Timedelta(seconds=delay_s) <= now:
        t += pd.Timedelta(hours=1)
    return t + pd.Timedelta(seconds=delay_s)


def make(
    broker: Broker,
    model: Any,
    design: dict[str, Any],
    simulated: bool,
    fetch: Callable[[pd.Timestamp], tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]],
    prices: Callable[[list[str]], dict[str, float]],
    now: pd.Timestamp,
) -> XsPaper:
    risk = RiskManager(settings.load_risk(), broker.equity(), now)
    alerts: list[str] = []
    kill = KillSwitch(broker, alerts.append, now, KILL)
    router = Router(broker, risk, kill, kind="limit", simulated=simulated)
    held = broker.positions()
    router.expected_qty.update(held)  # positions déjà là : point de départ du rapprochement
    p = XsPaper(broker, router, model, design, simulated, fetch, prices)
    p.write(
        {"ts": now, "event": "demarrage", "positions_existantes": held, "capital": risk.capital}
    )
    return p


def run(
    paper: XsPaper,
    hours: float | None = None,
    clock: Callable[[], pd.Timestamp] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Boucle principale : décision immédiate, puis toutes les 8 h ; s'arrête sur coupe-circuit."""
    now_fn = clock or (lambda: pd.Timestamp.now(tz="UTC"))
    start = now_fn()
    end = start + pd.Timedelta(hours=hours) if hours else None
    paper.on_decision(start)
    nxt = next_decision_time(start, int(paper.design["rebalance_h"]))
    last_min = start
    while not paper.router.kill.tripped and (end is None or now_fn() < end):
        now = now_fn()
        try:
            if now >= nxt:
                nxt = next_decision_time(now, int(paper.design["rebalance_h"]))
                paper.on_decision(now)
            if paper.market_at is not None and now >= paper.market_at:
                paper.on_market_leg(now)
            if now - last_min >= pd.Timedelta(minutes=1):
                last_min = now
                paper.on_minute(now)
        except Exception as e:  # réseau, API : journalisé, la boucle continue
            paper.market_at = (
                None if paper.market_at and now >= paper.market_at else paper.market_at
            )
            paper.write({"ts": now, "event": "erreur", "raison": f"{type(e).__name__}: {e}"})
        sleep(5)
    paper.write({"ts": now_fn(), "event": "arret", "coupe_circuit": paper.router.kill.reason})
