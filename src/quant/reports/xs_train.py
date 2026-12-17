"""Modèle figé pour le paper trading (T-10.6) : entraîné sur les données révélées seulement.

Limite d'entraînement = fin du dernier mois du bloc final déjà lu (``quant xs final``),
sinon début du bloc final : jamais un mois non lu.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import pandas as pd
import sklearn

from quant import settings
from quant.lab import final
from quant.lab.split import final_block_start
from quant.reports import xs_final, xs_model

MODELS_DIR = settings.DATA / "models"
NAME = "xs_h017"


def revealed_until() -> pd.Timestamp:
    opened = {str(o.get("mois")) for o in final.openings(xs_model.HYPOTHESIS) if o.get("mois")}
    done = [m for m in xs_final.months() if m in opened]
    return xs_final.bounds(done[-1])[1] if done else final_block_start()


def model_paths(folder: Path | None = None) -> tuple[Path, Path]:
    d = folder or MODELS_DIR
    return d / f"{NAME}.pkl", d / f"{NAME}.json"


def train(until: pd.Timestamp | None = None) -> dict[str, Any]:
    until = until or revealed_until()
    if until > revealed_until():
        raise final.FinalBlockLocked(f"entraînement au-delà des mois révélés ({revealed_until()})")
    d = xs_final.DESIGN
    h, rb = int(d["horizon_h"]), int(d["rebalance_h"])
    ds = xs_model.build_dataset(int(d["top"]), until, rb)
    y, _ = xs_model.labels(ds, h)
    ts = ds.X.index.get_level_values("ts")
    tr = (ts <= until - pd.Timedelta(hours=h + 2)) & y.notna().to_numpy()
    m = xs_model.MODELS[str(d["model"])]()
    m.fit(ds.X[tr].to_numpy(), y[tr].to_numpy())
    meta = {
        "design": d,
        "features": list(ds.X.columns),
        "trained_until": str(until),
        "rows": int(tr.sum()),
        "sklearn": sklearn.__version__,
        "trained_at": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    pkl, js = model_paths()
    pkl.parent.mkdir(parents=True, exist_ok=True)
    pkl.write_bytes(pickle.dumps(m))
    js.write_text(json.dumps(meta, indent=2))
    return meta


def load(folder: Path | None = None) -> tuple[Any, dict[str, Any]]:
    pkl, js = model_paths(folder)
    if not pkl.exists():
        raise FileNotFoundError("modèle absent : lancer `quant xs train`")
    meta = json.loads(js.read_text())
    if meta.get("sklearn") != sklearn.__version__:
        raise RuntimeError(f"modèle entraîné avec scikit-learn {meta.get('sklearn')} : réentraîner")
    return pickle.loads(pkl.read_bytes()), meta  # noqa: S301 (fichier produit localement)
