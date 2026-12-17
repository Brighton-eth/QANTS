"""Boucle de paper trading du signal de foule (S-001), en direct ou en rejeu.

À chaque barre 1 min close : z-score de la foule (``LiveCrowd``) -> position cible
(``ExtremeRule``, la règle du backtest) -> couche de risque -> courtier. Le coupe-circuit
est vérifié chaque seconde en direct. Chaque minute, les exécutions du courtier sont
remontées et les positions rapprochées (T-7.3). Tout est journalisé en JSON lignes, un
fichier par jour, rejouable et lu par ``quant paper report``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant import settings
from quant.execution.broker import Broker, SimBroker
from quant.execution.feed import Bar, BarBook
from quant.execution.live import LiveCrowd
from quant.execution.router import Router
from quant.lab.backtest import ExtremeRule
from quant.risk import sizing
from quant.risk.killswitch import KillSwitch
from quant.risk.limits import RiskManager

THRESHOLD, HOLD, K_SIGMA = 2.0, 480, 2.0  # fiche H-006 : |z| > 2, 8 h, barrière à 2 sigma
LIMIT_TTL = 5  # minutes : entrée abandonnée, sortie passée au marché (comme le backtest)


@dataclass
class PaperTrader:
    symbols: list[str]
    router: Router
    journal_dir: Path | None = None
    crowd: dict[str, LiveCrowd] = field(default_factory=dict)
    rules: dict[str, ExtremeRule] = field(default_factory=dict)
    rets: dict[str, deque[float]] = field(default_factory=dict)
    book: BarBook = field(default_factory=BarBook)
    targets: dict[str, float] = field(default_factory=dict)
    sides: dict[str, float] = field(default_factory=dict)
    stops: dict[str, float] = field(default_factory=dict)
    pending: dict[str, pd.Timestamp] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    checked: pd.Timestamp | None = None  # dernière minute rapprochée

    def __post_init__(self) -> None:
        for s in self.symbols:
            self.crowd.setdefault(s, LiveCrowd())
            self.rules.setdefault(s, ExtremeRule(THRESHOLD, HOLD, "reversion"))
            self.rets.setdefault(s, deque(maxlen=1440))

    def write(self, event: dict[str, Any]) -> None:
        self.events.append(event)
        if self.journal_dir is None:
            return
        day = pd.Timestamp(event["ts"]).strftime("%Y-%m-%d")
        self.journal_dir.mkdir(parents=True, exist_ok=True)
        with (self.journal_dir / f"{day}.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")

    def flush_router(self, start: int) -> None:
        """Recopie dans le journal les événements du routeur ajoutés depuis ``start``."""
        for e in self.router.journal[start:]:
            self.write(e)

    def stop_frac(self, symbol: str) -> float:
        """Distance au stop : 2 sigma du rendement sur 8 h (volatilité des dernières 24 h)."""
        r = np.fromiter(self.rets[symbol], dtype="float64")
        sd = r.std(ddof=1) if len(r) > 60 else 0.003
        return float(max(K_SIGMA * sd * np.sqrt(HOLD), 0.005))

    def on_bar(self, bar: Bar) -> None:
        prev = self.book.last.get(bar.symbol)
        if not self.book.add(bar):
            return
        now = bar.ts + pd.Timedelta("1min")  # la barre est close : décision à sa clôture
        self.router.kill.on_data(now)
        if prev is not None:
            self.rets[bar.symbol].append(float(np.log(bar.close / prev.close)))
        self.write({"ts": now, "event": "barre", "symbol": bar.symbol, "close": bar.close})
        broker = self.router.broker
        if isinstance(broker, SimBroker):
            broker.set_price(bar.symbol, bar.close, now)  # remplit les ordres limites croisés
        k = len(self.router.journal)
        self.router.sync(now)  # exécutions du courtier, y compris limites remplies
        if self.checked != now:  # rapprochement une fois par minute (FR-EXE-03)
            self.checked = now
            self.router.reconcile(now)
        self.flush_router(k)
        z = self.crowd[bar.symbol].update(bar.ts)
        pos = self.rules[bar.symbol].step(z)
        self._expire(bar, now)
        if pos == self.sides.get(bar.symbol, 0.0):
            return
        # nouvelle décision : taille fixée à l'entrée, conservée jusqu'à la sortie
        stop = self.stop_frac(bar.symbol)
        size = min(sizing.trade_fraction(self.router.risk.cfg, stop), 1.0 / len(self.symbols))
        self.sides[bar.symbol], self.stops[bar.symbol] = pos, stop
        self._send(bar, now, pos * size, stop, "limit", z)

    def _send(
        self, bar: Bar, now: pd.Timestamp, target: float, stop: float, kind: str, z: float
    ) -> None:
        self.write(
            {
                "ts": now,
                "event": "cible",
                "symbol": bar.symbol,
                "z": z,
                "cible": target,
                "prix": bar.close,  # prix de décision (implementation shortfall)
            }
        )
        n = len(self.router.journal)
        self.router.broker.cancel(bar.symbol)
        self.router.rebalance(now, {bar.symbol: target}, {bar.symbol: bar.close}, stop, kind)  # type: ignore[arg-type]
        self.flush_router(n)
        self.targets[bar.symbol] = target
        if kind == "limit":
            self.pending[bar.symbol] = now
        else:
            self.pending.pop(bar.symbol, None)

    def _expire(self, bar: Bar, now: pd.Timestamp) -> None:
        """Ordre limite non rempli après LIMIT_TTL minutes : une entrée est abandonnée,
        une sortie part au marché."""
        since = self.pending.get(bar.symbol)
        if since is None or now - since < pd.Timedelta(minutes=LIMIT_TTL):
            return
        held = self.router.broker.positions().get(bar.symbol, 0.0) * bar.close
        target = self.targets.get(bar.symbol, 0.0)
        cap = self.router.risk.capital
        if abs(held - target * cap) < 5.0:  # déjà rempli
            self.pending.pop(bar.symbol, None)
        elif abs(target * cap) < abs(held):  # sortie non remplie : au marché
            self._send(bar, now, target, self.stops.get(bar.symbol, 0.01), "market", float("nan"))
        else:  # entrée non remplie : abandonnée
            self.router.broker.cancel(bar.symbol)
            self.pending.pop(bar.symbol, None)
            self.write({"ts": now, "event": "entree_abandonnee", "symbol": bar.symbol})


def make_router(broker: Broker, now: pd.Timestamp, simulated: bool) -> Router:
    risk = RiskManager(settings.load_risk(), broker.equity(), now)
    alerts: list[str] = []
    kill = KillSwitch(broker, alerts.append, now)
    return Router(broker, risk, kill, kind="limit", simulated=simulated)


def replay(
    symbols: list[str], start: str, end: str, capital: float = 1000.0
) -> tuple[PaperTrader, SimBroker]:
    """Rejoue l'historique (barres des perpétuels + archives de positionnement) dans la
    boucle de paper trading, avec le simulateur : doit retrouver les décisions du backtest."""
    from quant.data import store

    t0 = pd.Timestamp(start, tz="UTC")
    broker = SimBroker(cash=capital, now=t0)
    trader = PaperTrader(symbols, make_router(broker, t0, simulated=True))
    warm = (t0 - pd.Timedelta(days=31)).strftime("%Y-%m-%d")
    frames = []
    for s in symbols:
        m = store.read_metrics(s)
        for ts, v in zip(m["ts"], m["ls_accounts"], strict=True):
            if np.isfinite(v):
                trader.crowd[s].add_snapshot(pd.Timestamp(ts), float(v))
        b = store.read_bars(
            s, ["ts", "open", "high", "low", "close", "volume"], "binance_um", warm, end
        )
        frames.append(b.assign(symbol=s))
    bars = pd.concat(frames).sort_values(["ts", "symbol"])
    cols = [bars[c].to_numpy() for c in ("symbol", "ts", "open", "high", "low", "close", "volume")]
    for sym, ts, o, h, lo, c, v in zip(*cols, strict=True):
        bar = Bar(str(sym), pd.Timestamp(ts), float(o), float(h), float(lo), float(c), float(v))
        if bar.ts < t0:  # préchauffage : historique du signal, sans ordre
            trader.crowd[bar.symbol].update(bar.ts)
            trader.rules[bar.symbol].step(float("nan"))
            prev = trader.book.last.get(bar.symbol)
            trader.book.add(bar)
            if prev is not None:
                trader.rets[bar.symbol].append(float(np.log(bar.close / prev.close)))
            broker.set_price(bar.symbol, bar.close, bar.ts)
            continue
        trader.on_bar(bar)
    return trader, broker


async def _pause(stop: asyncio.Event, seconds: float) -> None:
    """Attente interrompue dès l'arrêt (coupe-circuit, fin de durée)."""
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(stop.wait(), timeout=seconds)


def warm_up(trader: PaperTrader, now: pd.Timestamp) -> None:
    """Remplit 30 jours d'historique du signal : archives locales (``quant data metrics``)
    puis API publique pour les dernières 41 h. Les positions repartent à plat."""
    from quant.data import store
    from quant.execution import feed

    start = now.floor("1min") - pd.Timedelta(days=30)
    for s in trader.symbols:
        if store.has_metrics(s):
            m = store.read_metrics(s)
            m = m[m["ts"] >= start - pd.Timedelta(days=1)]
            for ts, v in zip(m["ts"], m["ls_accounts"], strict=True):
                trader.crowd[s].add_snapshot(pd.Timestamp(ts), float(v))
        try:
            for ts, v in feed.fetch_ls(s).items():
                trader.crowd[s].add_snapshot(pd.Timestamp(str(ts)), float(v))
        except OSError as e:
            trader.write({"ts": now, "event": "erreur_ls", "msg": str(e)})
        for t in pd.date_range(start, now.floor("1min") - pd.Timedelta("1min"), freq="1min"):
            trader.crowd[s].update(t)
    trader.write({"ts": now, "event": "prechauffage", "symboles": trader.symbols})


def flatten_leftovers(trader: PaperTrader, now: pd.Timestamp) -> None:
    """Positions laissées par une session précédente : fermées au démarrage, pour que le
    rapprochement parte d'un compte à plat (les fermetures remontent comme exécutions)."""
    router = trader.router
    left = router.broker.positions()
    if not left:
        return
    router.expected_qty.update(left)
    router.broker.close_all()
    k = len(router.journal)
    router.sync(now)
    trader.write({"ts": now, "event": "fermeture_demarrage", "positions": left})
    trader.flush_router(k)


async def run_live(
    symbols: list[str], broker: Broker, simulated: bool, minutes: int | None = None
) -> PaperTrader:
    """Direct : flux du compte démo, positionnement rafraîchi toutes les 5 min."""
    from quant.execution import feed

    now = pd.Timestamp.now(tz="UTC")
    trader = PaperTrader(
        symbols, make_router(broker, now, simulated), journal_dir=settings.DATA / "paper"
    )
    flatten_leftovers(trader, now)
    warm_up(trader, now)
    stop = asyncio.Event()

    async def refresh_ls() -> None:
        while not stop.is_set():
            for s in symbols:
                try:
                    for ts, v in feed.fetch_ls(s).items():
                        trader.crowd[s].add_snapshot(pd.Timestamp(str(ts)), float(v))
                except OSError as e:
                    trader.write(
                        {"ts": pd.Timestamp.now(tz="UTC"), "event": "erreur_ls", "msg": str(e)}
                    )
            await _pause(stop, 300)

    async def guard() -> None:
        while not stop.is_set():
            reason = trader.router.kill.tick(pd.Timestamp.now(tz="UTC"))
            if reason:
                trader.write(
                    {"ts": pd.Timestamp.now(tz="UTC"), "event": "coupe_circuit", "raison": reason}
                )
                stop.set()
            await asyncio.sleep(1)

    async def on_bar(bar: Bar) -> None:
        trader.on_bar(bar)

    async def timer() -> None:
        if minutes is not None:
            await _pause(stop, minutes * 60)
            stop.set()

    await asyncio.gather(
        feed.stream_bars(
            symbols,
            on_bar,
            trader.router.kill.on_heartbeat,
            stop,
            on_data=trader.router.kill.on_data,
        ),
        refresh_ls(),
        guard(),
        timer(),
    )
    return trader
