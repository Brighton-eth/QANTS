"""Assemble le panel d'entrée des features pour un instrument (I/O, NFR-1).

Colonnes : close, high, low, volume (spot) ; funding_rate (dernier taux publié à t) ;
perp_close (perpétuel) ; ls_accounts, ls_top_positions, oi, oi_usd, taker_ratio
(positionnement 5 min, connu 5 min après l'instantané) ; macro_age (minutes depuis la
dernière annonce FOMC ou CPI programmée) ; lead_close (BTCUSDT pour les autres cryptos).
Les colonnes dont la source manque sont absentes. Index : ts, grille minute alignée sur
le spot.
"""

from __future__ import annotations

import pandas as pd

from quant import settings
from quant.data import store

LEAD = "BTCUSDT"


def asof_funding(index: pd.DatetimeIndex, funding: pd.DataFrame) -> pd.Series:
    """Taux connu à chaque barre : dernier paiement d'horodatage <= ts (jamais le suivant)."""
    f = funding.sort_values("ts")
    left = pd.DataFrame({"ts": index})
    out = pd.merge_asof(left, f[["ts", "funding_rate"]], on="ts", direction="backward")
    return pd.Series(out["funding_rate"].to_numpy(), index=index, name="funding_rate")


def macro_age(index: pd.DatetimeIndex, events: pd.DatetimeIndex) -> pd.Series:
    """Minutes écoulées depuis la dernière annonce programmée (NaN avant la première).

    Le calendrier est publié à l'avance : l'utiliser à t ne lit pas le futur.
    """
    ev = pd.DataFrame({"ev": events.sort_values()}).assign(ts=lambda d: d["ev"])
    left = pd.DataFrame({"ts": index})
    out = pd.merge_asof(left, ev, on="ts", direction="backward")
    age = (out["ts"] - out["ev"]).dt.total_seconds() / 60
    return pd.Series(age.to_numpy(), index=index, name="macro_age")


METRICS_DELAY = pd.Timedelta("5min")
METRICS = ("ls_accounts", "ls_top_positions", "oi", "oi_usd", "taker_ratio")


def asof_metrics(index: pd.DatetimeIndex, metrics: pd.DataFrame) -> pd.DataFrame:
    """Dernier instantané utilisable à chaque barre : publié (ts + 5 min) au plus tard à ts.

    Le délai de 5 min est prudent : l'horodatage Binance peut désigner la fin de la
    fenêtre ou l'heure de calcul ; on ne suppose jamais l'instantané connu plus tôt.
    """
    m = metrics.sort_values("ts").assign(ts=lambda d: d["ts"] + METRICS_DELAY)
    left = pd.DataFrame({"ts": index})
    out = pd.merge_asof(left, m[["ts", *METRICS]], on="ts", direction="backward")
    return out[list(METRICS)].set_axis(index)


def build_panel(
    symbol: str, start: str | None = None, end: str | None = None, lead: str | None = LEAD
) -> pd.DataFrame:
    bars = store.read_bars(symbol, ["ts", "close", "high", "low", "volume"], start=start, end=end)
    panel = bars.set_index("ts")
    idx = pd.DatetimeIndex(panel.index)
    if store.has_funding(symbol):
        panel["funding_rate"] = asof_funding(idx, store.read_funding(symbol))
    if store.has_bars(symbol, venue="binance_um"):
        perp = store.read_bars(symbol, ["ts", "close"], "binance_um", start, end).set_index("ts")
        panel["perp_close"] = perp["close"].reindex(idx)
    events = pd.DatetimeIndex(pd.to_datetime([e.ts for e in settings.load_macro().events]))
    panel["macro_age"] = macro_age(idx, events)
    if store.has_metrics(symbol):
        panel[list(METRICS)] = asof_metrics(idx, store.read_metrics(symbol)).to_numpy()
    if lead and lead != symbol and store.has_bars(lead):
        ld = store.read_bars(lead, ["ts", "close"], start=start, end=end).set_index("ts")
        panel["lead_close"] = ld["close"].reindex(idx)
    return panel


def fingerprint(panel: pd.DataFrame) -> str:
    """Empreinte légère des données d'entrée (taille, bornes, colonnes, somme des clôtures)."""
    return (
        f"{len(panel)}|{panel.index[0]}|{panel.index[-1]}|{','.join(panel.columns)}|"
        f"{float(panel['close'].sum()):.6f}"
    )
