"""Découpage recherche / bloc final verrouillé (FR-LAB-05).

La frontière est fixée par la période de instruments.yaml, pas par la dernière donnée :
elle ne bouge pas quand la mise à jour quotidienne ajoute des jours. Tout ce qui est
à partir de la frontière (y compris après la période) appartient au bloc final.
"""

from __future__ import annotations

import pandas as pd

from quant import settings

FINAL_FRACTION = 0.2


def final_block_start(period: settings.Period | None = None) -> pd.Timestamp:
    """Début du bloc final : 80 % de la période configurée, arrondi au jour (UTC)."""
    p = period or settings.instruments().period
    start = pd.Timestamp(f"{p.start}-01", tz="UTC")
    end = pd.Timestamp(f"{p.end}-01", tz="UTC") + pd.offsets.MonthBegin(1)
    return (start + (end - start) * (1 - FINAL_FRACTION)).floor("D")


def research_part[T: (pd.Series, pd.DataFrame)](obj: T, period: settings.Period | None = None) -> T:
    """Partie recherche : horodatages strictement antérieurs au bloc final."""
    return obj[pd.DatetimeIndex(obj.index) < final_block_start(period)]
