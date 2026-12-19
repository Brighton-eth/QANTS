"""Configuration : chemins du dépôt et fichiers YAML validés par Pydantic (T-0.4)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config"
DATA = ROOT / "data"
RAW = DATA / "raw"
STORE = DATA / "parquet"
REPORTS = DATA / "reports"
CONSOLE = ROOT / "console"

Venue = Literal["binance_spot", "binance_um", "dukascopy", "oanda", "histdata", "hyperliquid"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Period(_Strict):
    start: str = Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")
    end: str = Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")

    @model_validator(mode="after")
    def _ordered(self) -> Period:
        if self.start > self.end:
            raise ValueError(f"période inversée : {self.start} > {self.end}")
        return self

    def months(self) -> list[str]:
        """Mois 'YYYY-MM' de start à end inclus."""
        y, m = map(int, self.start.split("-"))
        ye, me = map(int, self.end.split("-"))
        out = []
        while (y, m) <= (ye, me):
            out.append(f"{y:04d}-{m:02d}")
            y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        return out


class Sources(_Strict):
    binance_archive: str
    binance_api: str
    binance_um_api: str
    dukascopy: str
    oanda: str = "https://api-fxpractice.oanda.com/v3"  # compte démo


class Instrument(_Strict):
    symbol: str = Field(pattern=r"^[A-Z0-9]+$")
    kind: Literal["crypto", "forex"]
    venue: Venue
    funding: bool = False
    perp: bool = False  # barres 1 min des perpétuels USDⓈ-M aussi (FR-ING-02)
    price_factor: float | None = None

    @model_validator(mode="after")
    def _forex_factor(self) -> Instrument:
        if self.kind == "forex" and not self.price_factor:
            raise ValueError(f"{self.symbol} : price_factor requis pour le forex")
        return self


class InstrumentsConfig(_Strict):
    period: Period
    sources: Sources
    instruments: list[Instrument]

    @model_validator(mode="after")
    def _unique(self) -> InstrumentsConfig:
        syms = [i.symbol for i in self.instruments]
        if len(syms) != len(set(syms)):
            raise ValueError("symboles en double dans instruments.yaml")
        return self

    def of_kind(self, kind: str) -> list[Instrument]:
        return [i for i in self.instruments if i.kind == kind]


class VenueCosts(_Strict):
    maker_bp: float = Field(ge=0)
    taker_bp: float = Field(ge=0)
    half_spread_bp: float = Field(ge=0)
    slippage_bp: float = Field(ge=0)
    funding: bool


class CostsConfig(_Strict):
    venues: dict[Venue, VenueCosts]


class RiskConfig(_Strict):
    mode: Literal["paper", "live"]
    risk_per_trade: float = Field(gt=0, le=0.005)
    daily_loss_limit: float = Field(gt=0, le=0.02)
    max_leverage: float = Field(gt=0, le=3.0)
    kelly_fraction: float = Field(gt=0, le=0.25)
    drawdown_to_paper: float = Field(gt=0, lt=1)
    drawdown_to_research: float = Field(gt=0, lt=1)
    capital_tiers_eur: list[float] = Field(min_length=1)
    active_tier: int = Field(ge=0)

    @model_validator(mode="after")
    def _coherent(self) -> RiskConfig:
        if self.drawdown_to_paper >= self.drawdown_to_research:
            raise ValueError("drawdown_to_paper doit être inférieur à drawdown_to_research")
        if self.capital_tiers_eur != sorted(self.capital_tiers_eur):
            raise ValueError("paliers de capital non croissants")
        if max(self.capital_tiers_eur) > 5000:
            raise ValueError("capital plafonné à 5 000 €")
        if self.active_tier >= len(self.capital_tiers_eur):
            raise ValueError("active_tier hors des paliers définis")
        return self

    @property
    def capital_cap_eur(self) -> float:
        return self.capital_tiers_eur[self.active_tier]


def _load_yaml(path: Path) -> object:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_instruments(path: Path | None = None) -> InstrumentsConfig:
    return InstrumentsConfig.model_validate(_load_yaml(path or CONFIG / "instruments.yaml"))


def load_costs(path: Path | None = None) -> CostsConfig:
    return CostsConfig.model_validate(_load_yaml(path or CONFIG / "costs.yaml"))


def load_risk(path: Path | None = None) -> RiskConfig:
    return RiskConfig.model_validate(_load_yaml(path or CONFIG / "risk.yaml"))


class MacroEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ts: str
    type: Literal["fomc", "cpi"]


class MacroConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    events: list[MacroEvent]


def load_macro(path: Path | None = None) -> MacroConfig:
    """Calendrier des annonces macro programmées (heures UTC), connu à l'avance."""
    return MacroConfig.model_validate(_load_yaml(path or CONFIG / "macro_events.yaml"))


@lru_cache
def instruments() -> InstrumentsConfig:
    return load_instruments()


def ensure_dirs() -> None:
    for d in (RAW, STORE, REPORTS):
        d.mkdir(parents=True, exist_ok=True)
