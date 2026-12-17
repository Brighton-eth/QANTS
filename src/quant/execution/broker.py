"""Courtiers d'exécution (FR-EXE-01, 02) : simulateur local et compte démo Binance.

Le compte démo (``demo-fapi.binance.com``) est le seul compte réel accessible : aucun
chemin de ce module n'atteint le marché en argent réel. Les clés de démo restent sur la
machine de l'utilisateur (variables d'environnement ou fichier ``.env``, ignoré par git).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import pandas as pd

from quant import settings

Kind = Literal["market", "limit"]
KEY_VAR, SECRET_VAR = "BINANCE_DEMO_API_KEY", "BINANCE_DEMO_API_SECRET"
DEMO_HOST = "demo-fapi.binance.com"


class BrokerError(RuntimeError):
    pass


@dataclass(frozen=True)
class Fill:
    symbol: str
    qty: float  # signée : + achat, - vente
    price: float
    expected: float  # prix attendu à la décision (markout, coupe-circuit)
    ts: pd.Timestamp
    maker: bool
    fee: float = 0.0  # frais payés, en USDT


class Broker(Protocol):
    def positions(self) -> dict[str, float]: ...
    def equity(self) -> float: ...
    def place(
        self, symbol: str, qty: float, kind: Kind, expected: float, price: float | None = None
    ) -> Fill | None: ...
    def close_all(self) -> None: ...
    def cancel(self, symbol: str) -> None: ...
    def poll_fills(self) -> list[Fill]: ...


# --- simulateur ---------------------------------------------------------------------------
@dataclass
class SimBroker:
    """Exécution simulée : marché au dernier prix connu (taker), limite remplie quand le prix
    la traverse (maker). Sert au paper trading sans connexion et aux tests."""

    cash: float
    taker: float = 0.00065  # 6,5 pb par côté (13 pb aller-retour)
    maker: float = 0.0002
    prices: dict[str, float] = field(default_factory=dict)
    pos: dict[str, float] = field(default_factory=dict)
    pending: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    fills: list[Fill] = field(default_factory=list)
    polled: int = 0
    now: pd.Timestamp = field(default_factory=lambda: pd.Timestamp.now(tz="UTC"))

    def set_price(self, symbol: str, price: float, now: pd.Timestamp) -> None:
        self.prices[symbol], self.now = price, now
        if symbol in self.pending:
            qty, limit, expected = self.pending[symbol]
            if (qty > 0 and price <= limit) or (qty < 0 and price >= limit):
                del self.pending[symbol]
                self._fill(symbol, qty, limit, expected, maker=True)

    def _fill(self, symbol: str, qty: float, price: float, expected: float, maker: bool) -> Fill:
        fee = abs(qty) * price * (self.maker if maker else self.taker)
        self.cash -= qty * price + fee
        self.pos[symbol] = self.pos.get(symbol, 0.0) + qty
        if abs(self.pos[symbol]) < 1e-12:
            del self.pos[symbol]
        f = Fill(symbol, qty, price, expected, self.now, maker, fee)
        self.fills.append(f)
        return f

    def poll_fills(self) -> list[Fill]:
        """Exécutions pas encore remontées (marché immédiat ou limite traversée)."""
        new, self.polled = self.fills[self.polled :], len(self.fills)
        return new

    def positions(self) -> dict[str, float]:
        return dict(self.pos)

    def equity(self) -> float:
        return self.cash + sum(q * self.prices[s] for s, q in self.pos.items())

    def place(
        self, symbol: str, qty: float, kind: Kind, expected: float, price: float | None = None
    ) -> Fill | None:
        if kind == "market":
            return self._fill(symbol, qty, self.prices[symbol], expected, maker=False)
        if price is None:
            raise BrokerError("ordre limite sans prix")
        self.pending[symbol] = (qty, price, expected)
        return None

    def cancel(self, symbol: str) -> None:
        self.pending.pop(symbol, None)

    def close_all(self) -> None:
        self.pending.clear()
        for s, q in list(self.pos.items()):
            self._fill(s, -q, self.prices[s], self.prices[s], maker=False)


# --- compte démo Binance (ccxt) -----------------------------------------------------------
def load_demo_keys(root: Path | None = None, env: dict[str, str] | None = None) -> tuple[str, str]:
    """Clés du compte démo : variables d'environnement, sinon fichier .env à la racine."""
    env = dict(os.environ) if env is None else env
    found = {k: env.get(k, "").strip() for k in (KEY_VAR, SECRET_VAR)}
    dotenv = (root or settings.ROOT) / ".env"
    if not all(found.values()) and dotenv.exists():
        for line in dotenv.read_text(encoding="utf-8").splitlines():
            key, sep, val = line.strip().partition("=")
            name = key.strip().removeprefix("export ").strip()
            if sep and name in found and not found[name]:
                found[name] = val.strip().strip("'\"")
    if not all(found.values()):
        raise BrokerError(
            f"clés du compte démo introuvables : ajoutez {KEY_VAR}=… et {SECRET_VAR}=… dans le "
            "fichier .env à la racine du dépôt (voir README, section Paper trading)"
        )
    return found[KEY_VAR], found[SECRET_VAR]


def _market(symbol: str) -> str:
    """BTCUSDT -> BTC/USDT:USDT (notation ccxt des perpétuels USDⓈ-M)."""
    base = symbol.removesuffix("USDT")
    return f"{base}/USDT:USDT"


class DemoBroker:
    """Perpétuels USDⓈ-M sur le compte démo Binance via ccxt. Refuse toute autre URL."""

    def __init__(self, exchange: Any = None, keys: tuple[str, str] | None = None) -> None:
        if exchange is None:
            import ccxt

            key, secret = keys or load_demo_keys()
            exchange = ccxt.binanceusdm({"apiKey": key, "secret": secret, "enableRateLimit": True})
            exchange.enable_demo_trading(True)
        urls = [str(v) for k, v in exchange.urls["api"].items() if str(k).startswith("fapi")]
        if not urls or any(DEMO_HOST not in u for u in urls):
            raise BrokerError("connexion refusée : seul le compte démo Binance est autorisé")
        self.ex = exchange
        self.expected: dict[str, float] = {}  # prix attendu par identifiant d'ordre
        self.watched: set[str] = set()
        self.seen: set[str] = set()
        self.since = int(pd.Timestamp.now(tz="UTC").value // 1_000_000)

    def positions(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for p in self.ex.fetch_positions():
            qty = float(p.get("contracts") or 0) * (1 if p.get("side") == "long" else -1)
            if qty:
                out[str(p["info"]["symbol"])] = qty
        return out

    def equity(self) -> float:
        return float(self.ex.fetch_balance()["total"]["USDT"])

    def place(
        self, symbol: str, qty: float, kind: Kind, expected: float, price: float | None = None
    ) -> Fill | None:
        """Envoie l'ordre ; ses exécutions remontent par ``poll_fills`` (même au marché)."""
        side = "buy" if qty > 0 else "sell"
        params = {"timeInForce": "GTX"} if kind == "limit" else {}  # GTX : maker seulement
        mkt = _market(symbol)
        amount: float = abs(qty)
        if hasattr(self.ex, "amount_to_precision"):  # pas de quantité au-delà de la précision
            self.ex.load_markets()
            amount = float(self.ex.amount_to_precision(mkt, amount))
            if price is not None:
                price = float(self.ex.price_to_precision(mkt, price))
        if amount <= 0:
            return None
        o = self.ex.create_order(mkt, kind, side, amount, price, params)
        self.expected[str(o.get("id"))] = expected
        self.watched.add(symbol)
        return None

    def poll_fills(self) -> list[Fill]:
        """Exécutions du compte démo depuis le démarrage, chacune remontée une fois."""
        out: list[Fill] = []
        for sym in sorted(self.watched):
            for t in self.ex.fetch_my_trades(_market(sym), self.since):
                tid = str(t["id"])
                if tid in self.seen:
                    continue
                self.seen.add(tid)
                sign = 1.0 if t["side"] == "buy" else -1.0
                price = float(t["price"])
                fee = float((t.get("fee") or {}).get("cost") or 0.0)
                out.append(
                    Fill(
                        sym,
                        sign * float(t["amount"]),
                        price,
                        self.expected.get(str(t.get("order")), price),
                        pd.Timestamp(int(t["timestamp"]), unit="ms", tz="UTC"),
                        t.get("takerOrMaker") == "maker",
                        fee,
                    )
                )
        return out

    def cancel(self, symbol: str) -> None:
        self.ex.cancel_all_orders(_market(symbol))

    def close_all(self) -> None:
        for sym, qty in self.positions().items():
            self.ex.cancel_all_orders(_market(sym))
            side = "sell" if qty > 0 else "buy"
            o = self.ex.create_order(
                _market(sym), "market", side, abs(qty), None, {"reduceOnly": True}
            )
            self.expected[str(o.get("id"))] = float("nan")
            self.watched.add(sym)
