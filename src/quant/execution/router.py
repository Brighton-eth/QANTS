"""Routage des ordres : cible d'exposition -> contrôle du risque -> courtier (FR-EXE-01).

Chaque cible (fraction du capital engageable, signée) passe par le gestionnaire de risque ;
un refus est journalisé, jamais contourné. Chaque exécution alimente le coupe-circuit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from quant.execution.broker import Broker, Kind
from quant.risk.killswitch import KillSwitch
from quant.risk.limits import Order, RiskManager

MIN_NOTIONAL = 5.0  # en USDT, minimum Binance pour un ordre sur perpétuel


@dataclass
class Router:
    broker: Broker
    risk: RiskManager
    kill: KillSwitch
    kind: Kind = "limit"
    simulated: bool = False  # True : le courtier est le simulateur local
    journal: list[dict[str, object]] = field(default_factory=list)

    def _log(self, now: pd.Timestamp, symbol: str, event: str, **info: object) -> None:
        self.journal.append({"ts": now.isoformat(), "symbol": symbol, "event": event, **info})

    def rebalance(
        self,
        now: pd.Timestamp,
        targets: dict[str, float],
        prices: dict[str, float],
        stop_frac: float,
        kind: Kind | None = None,
    ) -> None:
        if self.kill.tripped:
            self._log(now, "*", "coupe_circuit_actif", raison=self.kill.reason)
            return
        self.risk.mark(now, self.broker.equity())
        held = self.broker.positions()
        for sym, frac in targets.items():
            price = prices[sym]
            notional = frac * self.risk.capital
            delta = notional / price - held.get(sym, 0.0)
            if abs(delta) * price < MIN_NOTIONAL:
                continue
            d = self.risk.check(Order(sym, notional, stop_frac))
            if not d.ok:
                self._log(now, sym, "refus_risque", raison=d.reason)
                continue
            if d.paper and not self.simulated:
                self._log(now, sym, "mode_paper", raison="ordre non envoyé au compte")
                continue
            k = kind or self.kind
            limit = price if k == "limit" else None
            fill = self.broker.place(sym, delta, k, expected=price, price=limit)
            self._log(now, sym, "ordre", qty=round(delta, 8), kind=k, prix=price)
            if fill is not None:
                self.on_fill(now, fill.symbol, fill.qty, fill.price, fill.expected)

    def on_fill(
        self, now: pd.Timestamp, symbol: str, qty: float, price: float, expected: float
    ) -> None:
        pos = self.broker.positions().get(symbol, 0.0)
        self.risk.fill(symbol, pos * price)
        self._log(now, symbol, "execution", qty=qty, prix=price, attendu=expected)
        self.kill.on_fill(now, expected, price)
