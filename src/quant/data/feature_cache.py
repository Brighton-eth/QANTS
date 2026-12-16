"""Cache des features en Parquet (FR-FEAT-03).

data/features/<hash>/instrument=<SYMBOL>/data.parquet, hash = définition des features.
Changer un paramètre change le hash, donc invalide le cache ; des données d'entrée
différentes (empreinte) forcent aussi le recalcul.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from quant import settings
from quant.data.panel import fingerprint
from quant.features import FeatureSpec, compute_all, specs_hash


def cache_dir(specs: list[FeatureSpec], symbol: str, root: Path | None = None) -> Path:
    return (root or settings.DATA) / "features" / specs_hash(specs) / f"instrument={symbol}"


def load_or_compute(
    panel: pd.DataFrame, specs: list[FeatureSpec], symbol: str, root: Path | None = None
) -> tuple[pd.DataFrame, bool]:
    """Retourne (features, lu_depuis_le_cache)."""
    d = cache_dir(specs, symbol, root)
    meta_p, data_p = d / "meta.json", d / "data.parquet"
    fp = fingerprint(panel)
    if meta_p.exists() and data_p.exists():
        meta = json.loads(meta_p.read_text())
        if meta.get("fingerprint") == fp:
            return pd.read_parquet(data_p), True
    feats = compute_all(panel, specs)
    d.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(data_p)
    meta_p.write_text(
        json.dumps({"specs": [s.to_dict() for s in specs], "fingerprint": fp}, indent=1)
    )
    return feats, False
