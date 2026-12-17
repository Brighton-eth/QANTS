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
RECONCILE_STRIKES = 2  # écarts consécutifs (une vérification par minute) avant coupure


@dataclass
class Router:
    broker: Broker
    risk: RiskManager
    kill: KillSwitch
    kind: Kind = "limit"
    simulated: bool = False  # True : le courtier est le simulateur local
    journal: list[dict[str, object]] = field(default_factory=list)
    expected_qty: dict[str, float] = field(default_factory=dict)
    strikes: int = 0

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
            self.broker.place(sym, delta, k, expected=price, price=limit)
            self._log(now, sym, "ordre", qty=round(delta, 8), kind=k, prix=price)
        self.sync(now)

    def sync(self, now: pd.Timestamp) -> None:
        """Remonte les exécutions du courtier (marché immédiat, limites remplies plus tard)."""
        for f in self.broker.poll_fills():
            self.on_fill(now, f.symbol, f.qty, f.price, f.expected, fee=f.fee, maker=f.maker)

    def reconcile(self, now: pd.Timestamp) -> str | None:
        """Positions attendues (somme des exécutions) contre positions du compte (FR-EXE-03).
        Deux écarts consécutifs déclenchent le coupe-circuit."""
        held = self.broker.positions()
        diffs = {
            s: (self.expected_qty.get(s, 0.0), held.get(s, 0.0))
            for s in set(held) | set(self.expected_qty)
            if abs(self.expected_qty.get(s, 0.0) - held.get(s, 0.0))
            > 1e-9 + 1e-6 * abs(held.get(s, 0.0))
        }
        if not diffs:
            self.strikes = 0
            return None
        self.strikes += 1
        detail = "; ".join(
            f"{s} attendu {a:g}, compte {b:g}" for s, (a, b) in sorted(diffs.items())
        )
        self._log(now, "*", "ecart_rapprochement", detail=detail, essai=self.strikes)
        if self.strikes >= RECONCILE_STRIKES:
            self.kill.trip(now, f"écart de rapprochement : {detail}")
        return detail

    def on_fill(
        self,
        now: pd.Timestamp,
        symbol: str,
        qty: float,
        price: float,
        expected: float,
        fee: float = 0.0,
        maker: bool = False,
    ) -> None:
        self.expected_qty[symbol] = self.expected_qty.get(symbol, 0.0) + qty
        if abs(self.expected_qty[symbol]) < 1e-12:
            del self.expected_qty[symbol]
        self.risk.fill(symbol, self.expected_qty.get(symbol, 0.0) * price)
        self._log(
            now, symbol, "execution", qty=qty, prix=price, attendu=expected, frais=fee, maker=maker
        )
        if expected == expected:  # NaN : fermeture d'urgence, sans prix attendu
            self.kill.on_fill(now, expected, price)
