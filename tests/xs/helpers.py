"""Panel synthétique horaire pour les tests du modèle en coupe transversale."""

from __future__ import annotations

import numpy as np
import pandas as pd

SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "AAAUSDT", "BBBUSDT", "CCCUSDT", "USDCUSDT"]


def synthetic(n: int = 1200, seed: int = 0) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=n, freq="1h", tz="UTC")
    k = len(SYMS)
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, k)), axis=0)), idx, SYMS)
    close.iloc[:300, 4] = np.nan  # BBB coté plus tard
    close.iloc[900:, 5] = np.nan  # CCC retiré de la cote
    qv = pd.DataFrame(rng.uniform(1e6, 5e6, (n, k)), idx, SYMS).where(close.notna())
    vol = qv / close
    return {
        "close": close,
        "high": close * 1.002,
        "low": close * 0.998,
        "quote_volume": qv,
        "volume": vol,
        "taker_buy_base": vol * rng.uniform(0.4, 0.6, (n, k)),
        "trades": (qv / 500).round(),
        "funding": pd.DataFrame(rng.normal(1e-4, 5e-5, (n, k)), idx, SYMS).where(close.notna()),
    }
