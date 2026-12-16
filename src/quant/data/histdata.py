"""Forex 1 min depuis les fichiers gratuits de HistData.com (T-1.2, sans compte).

Les fichiers se téléchargent à la main sur histdata.com (format « Generic ASCII »,
« 1 Minute Bar Quotes »), un par année, ou par mois pour l'année en cours, puis se déposent
tels quels (ZIP) dans ``data/raw/histdata/``. Aucun téléchargement automatique : on ne lit
que les fichiers que l'utilisateur a récupérés lui-même.

Format : ``DAT_ASCII_<PAIRE>_M1_<AAAA[MM]>.csv``, sans en-tête, séparateur « ; » :
``AAAAMMJJ HHMMSS;open;high;low;close;volume``. Prix BID ; volume toujours nul.
Horodatage en heure de New York fixe (UTC−5, sans heure d'été) : on ajoute 5 h pour l'UTC.
"""

from __future__ import annotations

import io
import re
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from quant import settings

NAME = re.compile(r"DAT_ASCII_([A-Z]{6})_M1_(\d{4,6})\.csv$", re.IGNORECASE)
EST_OFFSET = pd.Timedelta(hours=5)
COLS = ["ts", "open", "high", "low", "close", "volume"]


def parse_csv(raw: bytes | str) -> pd.DataFrame:
    """Contenu d'un fichier DAT_ASCII_…_M1 -> barres 1 min en UTC, triées, sans doublon."""
    text = raw.decode("utf-8-sig") if isinstance(raw, bytes) else raw
    df = pd.read_csv(io.StringIO(text), sep=";", header=None, names=COLS, dtype={"ts": str})
    df["ts"] = (
        pd.to_datetime(df["ts"].str.strip(), format="%Y%m%d %H%M%S").dt.tz_localize("UTC")
        + EST_OFFSET
    ).astype("datetime64[ns, UTC]")
    for k in COLS[1:]:
        df[k] = df[k].astype("float64")
    df = df.drop_duplicates("ts", keep="last").sort_values("ts")
    return df.reset_index(drop=True)


def _members(path: Path) -> Iterator[tuple[str, bytes]]:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                if NAME.search(Path(n).name):
                    yield Path(n).name, z.read(n)
    elif NAME.search(path.name):
        yield path.name, path.read_bytes()


def scan(folder: Path | None = None) -> dict[str, list[tuple[str, bytes]]]:
    """Fichiers M1 trouvés dans le dossier (ZIP ou CSV), regroupés par paire."""
    folder = folder or settings.RAW / "histdata"
    out: dict[str, list[tuple[str, bytes]]] = {}
    for p in sorted(folder.rglob("*")) if folder.exists() else []:
        if p.is_file():
            for name, blob in _members(p):
                m = NAME.search(name)
                assert m
                out.setdefault(m.group(1).upper(), []).append((name, blob))
    return out


def bars(files: list[tuple[str, bytes]]) -> pd.DataFrame:
    """Assemble les fichiers d'une paire (années et mois peuvent se recouvrir)."""
    if not files:
        return pd.DataFrame(columns=COLS)
    df = pd.concat([parse_csv(b) for _, b in sorted(files)], ignore_index=True)
    return df.drop_duplicates("ts", keep="last").sort_values("ts").reset_index(drop=True)


def coverage(df: pd.DataFrame) -> list[str]:
    """Mois présents (YYYY-MM), pour dire à l'utilisateur ce qui manque."""
    return sorted(df["ts"].dt.strftime("%Y-%m").unique().tolist()) if len(df) else []
