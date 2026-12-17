"""Coupe-circuit (FR-RISK-04).

Trois déclencheurs : données absentes depuis trop longtemps, écart anormal entre le prix
attendu et le prix exécuté, perte de connexion (battement de cœur manquant). Au
déclenchement : toutes les positions sont fermées et une alerte part, une seule fois.
``tick`` est appelé au moins chaque seconde par la boucle principale.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import pandas as pd


class Broker(Protocol):
    def close_all(self) -> None: ...


@dataclass(frozen=True)
class KillConfig:
    max_data_age_s: float = 30.0  # aucune barre depuis 30 s
    max_heartbeat_age_s: float = 20.0  # aucune réponse de la connexion depuis 20 s
    max_slippage_bp: float = 50.0  # exécution à plus de 0,5 % du prix attendu


class KillSwitch:
    def __init__(
        self,
        broker: Broker,
        alert: Callable[[str], None],
        now: pd.Timestamp,
        cfg: KillConfig | None = None,
    ) -> None:
        self.cfg = cfg or KillConfig()
        self.broker, self.alert = broker, alert
        self.last_data = self.last_heartbeat = now
        self.tripped_at: pd.Timestamp | None = None
        self.reason: str | None = None

    def on_data(self, ts: pd.Timestamp) -> None:
        self.last_data = max(self.last_data, ts)

    def on_heartbeat(self, ts: pd.Timestamp) -> None:
        self.last_heartbeat = max(self.last_heartbeat, ts)

    def on_fill(self, now: pd.Timestamp, expected: float, executed: float) -> None:
        slip = abs(executed / expected - 1) * 1e4
        if slip > self.cfg.max_slippage_bp:
            self._trip(now, f"écart d'exécution {slip:.0f} pb > {self.cfg.max_slippage_bp:g} pb")

    def tick(self, now: pd.Timestamp) -> str | None:
        data_age = (now - self.last_data).total_seconds()
        hb_age = (now - self.last_heartbeat).total_seconds()
        if data_age > self.cfg.max_data_age_s:
            self._trip(now, f"données absentes depuis {data_age:.0f} s")
        elif hb_age > self.cfg.max_heartbeat_age_s:
            self._trip(now, f"connexion perdue depuis {hb_age:.0f} s")
        return self.reason

    def trip(self, now: pd.Timestamp, reason: str) -> None:
        """Déclenchement externe (ex. écart de rapprochement)."""
        self._trip(now, reason)

    def _trip(self, now: pd.Timestamp, reason: str) -> None:
        if self.tripped_at is not None:
            return
        self.tripped_at, self.reason = now, reason
        self.broker.close_all()
        self.alert(f"COUPE-CIRCUIT : {reason} ; positions fermées")

    @property
    def tripped(self) -> bool:
        return self.tripped_at is not None
