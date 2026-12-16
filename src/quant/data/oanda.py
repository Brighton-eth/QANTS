"""Forex 1 min depuis l'API v20 d'OANDA, compte démo (T-1.2, option ; source par défaut : HistData).

Dukascopy refuse les clients automatisés : on lit les bougies M1 d'OANDA sur
``api-fxpractice.oanda.com``. Le prix stocké est le milieu (mid) ; la colonne ``spread``
garde l'écart ask − bid à la clôture de chaque minute, pour calibrer les coûts.

Le jeton personnel n'est jamais écrit dans le dépôt : il est lu dans la variable
d'environnement ``OANDA_API_TOKEN`` ou dans le fichier ``.env`` à la racine (ignoré par git).
Une requête par jour (1 440 bougies au plus), un jour terminé est mis en cache dans
``data/raw/oanda/<PAIRE>/<jour>.parquet`` : la commande reprend là où elle s'est arrêtée.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterator
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from quant import settings

TOKEN_VAR = "OANDA_API_TOKEN"
PAUSE_S = 0.12  # bien en dessous de la limite publiée de l'API
COLS = ["ts", "open", "high", "low", "close", "volume", "spread"]


class OandaError(RuntimeError):
    pass


def pair(symbol: str) -> str:
    """EURUSD -> EUR_USD."""
    if len(symbol) != 6 or not symbol.isalpha():
        raise ValueError(f"paire forex attendue (6 lettres), reçu {symbol!r}")
    return f"{symbol[:3]}_{symbol[3:]}"


def load_token(root: Path | None = None, env: dict[str, str] | None = None) -> str:
    """Jeton OANDA : variable d'environnement, sinon ligne OANDA_API_TOKEN=… du fichier .env."""
    env = dict(os.environ) if env is None else env
    if tok := env.get(TOKEN_VAR, "").strip():
        return tok
    dotenv = (root or settings.ROOT) / ".env"
    if dotenv.exists():
        for line in dotenv.read_text(encoding="utf-8").splitlines():
            key, sep, val = line.strip().partition("=")
            name = key.strip().removeprefix("export ").strip()
            if sep and name == TOKEN_VAR and (tok := val.strip().strip("'\"")):
                return tok
    raise OandaError(
        f"jeton OANDA introuvable : ajoutez la ligne {TOKEN_VAR}=… dans le fichier .env "
        "à la racine du dépôt (voir README, section Forex)"
    )


def days(start: str, end: str) -> Iterator[date]:
    """Jours du mois start au mois end inclus, samedis exclus (marché fermé)."""
    y, m = map(int, start.split("-"))
    ye, me = map(int, end.split("-"))
    d = date(y, m, 1)
    last = date(ye + (me == 12), me % 12 + 1, 1) - timedelta(days=1)
    while d <= last:
        if d.weekday() != 5:
            yield d
        d += timedelta(days=1)


def parse_candles(payload: dict[str, Any]) -> pd.DataFrame:
    """Réponse JSON de /candles (price=MBA) -> barres 1 min complètes."""
    rows = []
    for c in payload.get("candles", []):
        if not c.get("complete"):
            continue
        m = c["mid"]
        spread = float(c["ask"]["c"]) - float(c["bid"]["c"]) if "ask" in c and "bid" in c else None
        rows.append((c["time"], m["o"], m["h"], m["l"], m["c"], c.get("volume", 0), spread))
    df = pd.DataFrame(rows, columns=COLS)
    df["ts"] = pd.to_datetime(df["ts"], utc=True).astype("datetime64[ns, UTC]")
    for k in ("open", "high", "low", "close", "spread"):
        df[k] = df[k].astype("float64")
    df["volume"] = df["volume"].astype("float64")
    return df


def _get(
    session: requests.Session,
    url: str,
    params: dict[str, str],
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    for attempt in range(8):
        sleep(PAUSE_S)
        try:
            r = session.get(url, params=params, timeout=60)
        except requests.RequestException:
            sleep(min(60, 2 * 2**attempt))
            continue
        if r.status_code == 200:
            out: dict[str, Any] = r.json()
            return out
        if r.status_code in (401, 403):
            raise OandaError(
                "OANDA refuse le jeton (401/403) : vérifiez qu'il vient bien du compte démo "
                "et qu'il n'a pas été révoqué"
            )
        if r.status_code == 429 or r.status_code >= 500:
            sleep(min(60, 2 * 2**attempt))
            continue
        raise OandaError(f"OANDA {r.status_code} sur {url} : {r.text[:200]}")
    raise OandaError(f"OANDA injoignable après plusieurs essais : {url}")


def session(token: str) -> requests.Session:
    s = requests.Session()
    s.headers.update({"Authorization": f"Bearer {token}", "Accept-Datetime-Format": "RFC3339"})
    return s


def day_bars(sess: requests.Session, symbol: str, d: date, base: str) -> pd.DataFrame:
    t0 = pd.Timestamp(d, tz="UTC")
    t1 = t0 + pd.Timedelta(days=1)
    payload = _get(
        sess,
        f"{base}/instruments/{pair(symbol)}/candles",
        {
            "price": "MBA",
            "granularity": "M1",
            "from": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "to": t1.strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
    )
    df = parse_candles(payload)
    return df[(df["ts"] >= t0) & (df["ts"] < t1)].reset_index(drop=True)


def bars(
    symbol: str,
    start: str,
    end: str,
    sess: requests.Session,
    base: str,
    cache: Path | None = None,
    today: date | None = None,
) -> pd.DataFrame:
    """Barres 1 min de start à end (mois inclus) ; seuls les jours terminés sont mis en cache."""
    cache = cache or settings.RAW / "oanda" / pair(symbol)
    today = today or pd.Timestamp.now(tz="UTC").date()
    parts = []
    for d in days(start, end):
        if d >= today:
            break
        f = cache / f"{d.isoformat()}.parquet"
        if f.exists():
            df = pd.read_parquet(f)
        else:
            df = day_bars(sess, symbol, d, base)
            f.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(f, index=False)
        if len(df):
            parts.append(df)
    if not parts:
        return pd.DataFrame(columns=COLS)
    return pd.concat(parts, ignore_index=True).sort_values("ts").reset_index(drop=True)


def check(sess: requests.Session, base: str) -> int:
    """Nombre de comptes visibles avec ce jeton (vérifie la connexion sans rien afficher)."""
    return len(_get(sess, f"{base}/accounts", {}).get("accounts", []))
