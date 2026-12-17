"""Limites dures et paliers de perte (FR-RISK-02, 03, 05).

Une limite atteinte bloque tout nouvel ordre qui augmente le risque ; un ordre qui réduit
une position est toujours accepté (on doit pouvoir sortir). Chaque changement d'état est
journalisé.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import pandas as pd

from quant.settings import RiskConfig


class Mode(StrEnum):
    ACTIF = "actif"  # ordres autorisés dans les limites
    PAPER = "paper"  # perte cumulée >= drawdown_to_paper : ordres simulés seulement
    ARRET = "arret"  # perte cumulée >= drawdown_to_research : plus aucun nouvel ordre


@dataclass(frozen=True)
class Order:
    symbol: str
    notional: float  # exposition visée après l'ordre, en devise (signée)
    stop_frac: float  # perte relative au stop (risque = |notional| x stop_frac)


@dataclass(frozen=True)
class Decision:
    ok: bool
    reason: str
    paper: bool = False


@dataclass
class RiskManager:
    cfg: RiskConfig
    equity: float
    now: pd.Timestamp
    positions: dict[str, float] = field(default_factory=dict)
    mode: Mode = Mode.ACTIF
    journal: list[dict[str, object]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.peak = self.equity
        self.day = self.now.normalize()
        self.day_start = self.equity

    # --- état -------------------------------------------------------------------------
    @property
    def capital(self) -> float:
        """Capital engageable : plafonné par le palier actif (FR-RISK-05)."""
        return min(self.equity, self.cfg.capital_cap_eur)

    @property
    def drawdown(self) -> float:
        return 1 - self.equity / self.peak

    @property
    def day_loss(self) -> float:
        return 1 - self.equity / self.day_start

    def _log(self, event: str, **info: object) -> None:
        self.journal.append({"ts": self.now.isoformat(), "event": event, **info})

    def mark(self, now: pd.Timestamp, equity: float) -> None:
        """Nouvelle valeur du capital : changement de jour, sommet, paliers de perte."""
        self.now = now
        if now.normalize() != self.day:
            self.day, self.day_start = now.normalize(), self.equity
        self.equity = equity
        self.peak = max(self.peak, equity)
        dd = self.drawdown
        if dd >= self.cfg.drawdown_to_research and self.mode != Mode.ARRET:
            self.mode = Mode.ARRET
            self._log("arret", drawdown=round(dd, 4))
        elif dd >= self.cfg.drawdown_to_paper and self.mode == Mode.ACTIF:
            self.mode = Mode.PAPER
            self._log("retour_paper", drawdown=round(dd, 4))

    def resume(self, reason: str) -> None:
        """Retour manuel en mode actif (jamais automatique) ; le sommet repart d'ici."""
        self.mode, self.peak = Mode.ACTIF, self.equity
        self._log("reprise_manuelle", raison=reason)

    # --- contrôle des ordres ----------------------------------------------------------
    def check(self, order: Order) -> Decision:
        cur = self.positions.get(order.symbol, 0.0)
        reduces = abs(order.notional) <= abs(cur) and order.notional * cur >= 0
        if reduces:
            return Decision(True, "réduction de position", paper=self.mode != Mode.ACTIF)
        if self.mode == Mode.ARRET:
            return self._refuse("arrêt : perte cumulée au-delà du second palier")
        if self.day_loss >= self.cfg.daily_loss_limit:
            return self._refuse(f"perte du jour {self.day_loss:.2%} >= limite")
        risk = abs(order.notional) * order.stop_frac / self.capital
        if risk > self.cfg.risk_per_trade + 1e-12:
            return self._refuse(f"risque du trade {risk:.2%} > {self.cfg.risk_per_trade:.2%}")
        gross = sum(abs(v) for k, v in self.positions.items() if k != order.symbol)
        lev = (gross + abs(order.notional)) / self.capital
        if lev > self.cfg.max_leverage + 1e-12:
            return self._refuse(f"levier {lev:.2f} > {self.cfg.max_leverage:g}")
        return Decision(True, "ok", paper=self.mode == Mode.PAPER)

    def _refuse(self, reason: str) -> Decision:
        self._log("ordre_refuse", raison=reason)
        return Decision(False, reason)

    def fill(self, symbol: str, notional: float) -> None:
        self.positions[symbol] = notional
        if notional == 0:
            del self.positions[symbol]
