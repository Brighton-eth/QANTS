"""Panel de perpétuels USDⓈ-M pour le modèle en coupe transversale (FR-ING-07, T-10.1).

Univers candidat = tous les contrats USDT listés dans les archives data.binance.vision,
y compris ceux retirés de la cote : la sélection des instruments se fait plus tard, à
chaque heure, avec le seul passé (quant.xs.universe). Aucun biais du survivant.

Stockage : data/xs/bars_1h/instrument=<SYM>/data.parquet (barres 1 h, schéma des barres)
           data/xs/funding/instrument=<SYM>/data.parquet
Les archives zip restent dans data/raw/binance/um_klines_1h et um_funding ; une archive
présente n'est jamais retéléchargée.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from quant import settings
from quant.data import binance

LISTING = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
KLINES_PREFIX = "data/futures/um/monthly/klines/"
FUNDING_PREFIX = "data/futures/um/monthly/fundingRate/"
XS = settings.DATA / "xs"
INTERVAL = "1h"
_MONTH = re.compile(r"-(\d{4}-\d{2})\.zip$")


# ---------------------------------------------------------------- fonctions pures


def parse_listing(xml: str) -> tuple[list[str], list[str], str | None]:
    """Réponse S3 (ListObjects) : sous-dossiers, clés, marqueur suivant (None si fini)."""
    prefixes = re.findall(r"<CommonPrefixes><Prefix>([^<]+)</Prefix></CommonPrefixes>", xml)
    keys = re.findall(r"<Key>([^<]+)</Key>", xml)
    truncated = "<IsTruncated>true</IsTruncated>" in xml
    nxt = re.search(r"<NextMarker>([^<]+)</NextMarker>", xml)
    marker = (nxt.group(1) if nxt else (prefixes or keys or [None])[-1]) if truncated else None
    return prefixes, keys, marker


def usdt_symbols(prefixes: list[str]) -> list[str]:
    """Dossiers de contrats -> symboles USDT perpétuels (sans les contrats datés « _YYMMDD »)."""
    names = [p.rstrip("/").rsplit("/", 1)[-1] for p in prefixes]
    return sorted(n for n in names if n.endswith("USDT") and n.isascii() and n.isalnum())


def months_in(keys: list[str], first: str, last: str) -> list[str]:
    """Mois 'YYYY-MM' des archives zip présentes, bornés à la période."""
    out = {m.group(1) for k in keys if (m := _MONTH.search(k))}
    return sorted(m for m in out if first <= m <= last)


def wide(frames: dict[str, pd.DataFrame], field: str) -> pd.DataFrame:
    """Barres par symbole -> tableau large (index ts, une colonne par symbole)."""
    cols = {s: df.set_index("ts")[field] for s, df in frames.items() if len(df)}
    out = pd.DataFrame(cols).sort_index()
    out.columns.name = "symbol"
    return out


# ---------------------------------------------------------------- entrées-sorties


def _retry[T](fn: Callable[[], T], tries: int = 5, pause: float = 2.0) -> T:
    """Relance après une erreur réseau, attente doublée à chaque fois."""
    for i in range(tries):
        try:
            return fn()
        except requests.RequestException:
            if i == tries - 1:
                raise
            time.sleep(pause * 2**i)
    raise AssertionError("inaccessible")


def _list(prefix: str, session: requests.Session) -> tuple[list[str], list[str]]:
    prefixes: list[str] = []
    keys: list[str] = []
    marker: str | None = ""
    while marker is not None:
        params = {"delimiter": "/", "prefix": prefix, "marker": marker}

        def get(params: dict[str, str] = params) -> str:
            r = session.get(LISTING, params=params, timeout=60)
            r.raise_for_status()
            return r.text

        p, k, marker = parse_listing(_retry(get))
        prefixes += p
        keys += k
    return prefixes, keys


def list_symbols() -> list[str]:
    prefixes, _ = _list(KLINES_PREFIX, requests.Session())
    return usdt_symbols(prefixes)


def bars_path(symbol: str, root: Path | None = None) -> Path:
    return (root or XS) / f"bars_{INTERVAL}" / f"instrument={symbol}" / "data.parquet"


def funding_path(symbol: str, root: Path | None = None) -> Path:
    return (root or XS) / "funding" / f"instrument={symbol}" / "data.parquet"


def _download(
    symbol: str, prefix: str, folder: str, months: tuple[str, str], s: requests.Session
) -> list[Path]:
    _, keys = _list(prefix, s)
    ms = months_in(keys, *months)
    base = settings.instruments().sources.binance_archive.removesuffix("/data")
    out = []
    for k in keys:
        m = _MONTH.search(k)
        if not m or m.group(1) not in ms:
            continue
        dest = settings.RAW / "binance" / folder / symbol / k.rsplit("/", 1)[-1]
        url = f"{base}/{k}"

        def fetch(url: str = url, dest: Path = dest) -> bool:
            return binance._fetch(url, dest, s)

        if _retry(fetch):
            out.append(dest)
    return out


def ingest_symbol(symbol: str, months: tuple[str, str]) -> tuple[int, int]:
    """Barres 1 h et funding d'un contrat ; renvoie (nombre de barres, nombre de taux)."""
    s = requests.Session()
    zips = _download(
        symbol, f"{KLINES_PREFIX}{symbol}/{INTERVAL}/", f"um_klines_{INTERVAL}", months, s
    )
    n_bars = n_fund = 0
    if zips:
        frames = [
            binance.normalize_klines(
                binance.read_zip_csv(z.read_bytes(), binance.KLINE_COLS), "binance_um"
            )
            for z in zips
        ]
        bars = binance.concat_bars(frames)
        _write(bars_path(symbol), bars)
        n_bars = len(bars)
    fz = _download(symbol, f"{FUNDING_PREFIX}{symbol}/", "um_funding", months, s)
    if fz:
        fund = binance.normalize_funding(
            pd.concat([binance.read_zip_csv(z.read_bytes()) for z in fz], ignore_index=True)
        )
        _write(funding_path(symbol), fund.drop_duplicates("ts"))
        n_fund = len(fund)
    return n_bars, n_fund


def _write(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def ingest(
    symbols: list[str] | None = None,
    months: tuple[str, str] | None = None,
    workers: int = 8,
    progress: Callable[[str], None] = print,
) -> list[str]:
    """Télécharge le panel ; renvoie les symboles qui ont au moins une barre."""
    p = settings.instruments().period
    months = months or (p.start, p.end)
    syms = symbols or list_symbols()
    progress(f"{len(syms)} contrats USDT candidats")
    done: list[str] = []

    def one(sym: str) -> tuple[int, int]:
        try:
            return ingest_symbol(sym, months)
        except requests.RequestException as e:
            progress(f"{sym} : échec réseau ({type(e).__name__}), relancer la commande")
            return 0, 0

    with ThreadPoolExecutor(workers) as ex:
        for sym, (nb, nf) in zip(syms, ex.map(one, syms), strict=True):
            if nb:
                done.append(sym)
                progress(f"{sym} : {nb:,} barres, {nf:,} taux de funding")
    return done


def read_bars(
    symbols: list[str] | None = None, root: Path | None = None
) -> dict[str, pd.DataFrame]:
    base = (root or XS) / f"bars_{INTERVAL}"
    paths = sorted(base.glob("instrument=*/data.parquet"))
    out = {}
    for path in paths:
        sym = path.parent.name.removeprefix("instrument=")
        if symbols is None or sym in symbols:
            out[sym] = pd.read_parquet(path)
    return out


def read_funding(
    symbols: list[str] | None = None, root: Path | None = None
) -> dict[str, pd.DataFrame]:
    base = (root or XS) / "funding"
    out = {}
    for path in sorted(base.glob("instrument=*/data.parquet")):
        sym = path.parent.name.removeprefix("instrument=")
        if symbols is None or sym in symbols:
            out[sym] = pd.read_parquet(path)
    return out


def first_bar_times(root: Path | None = None) -> pd.Series:
    """Heure de la première barre de chaque contrat (date de cotation, ou début des archives)."""
    base = (root or XS) / f"bars_{INTERVAL}"
    out = {}
    for path in sorted(base.glob("instrument=*/data.parquet")):
        ts = pd.read_parquet(path, columns=["ts"])["ts"]
        if len(ts):
            out[path.parent.name.removeprefix("instrument=")] = ts.min()
    return pd.Series(out, dtype="datetime64[us, UTC]").sort_values()
