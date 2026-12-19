"""Univers éligible à chaque heure, calculé avec le seul passé (FR-FEAT-04)."""

from __future__ import annotations

import pandas as pd

# Contrats sans risque de prix propre (stablecoins) ou indices : exclus de l'univers.
EXCLUDED = frozenset(
    {"USDCUSDT", "BUSDUSDT", "TUSDUSDT", "FDUSDUSDT", "USDPUSDT", "BTCDOMUSDT", "DEFIUSDT"}
)

# Perpétuels sur actifs non crypto (métaux, énergie, actions, ETF, change), d'après les
# annonces de cotation Binance : exclus sur option (H-030). Catégorie connue à la cotation,
# indépendante des rendements. Liste à compléter quand Binance en cote de nouveaux.
_NON_CRYPTO = """
PAXG XAUT XAU XAG XPD XPT COPPER NATGAS CL BZ USDBRL
TSLA INTC HOOD MSTR CRCL AMZN COIN PLTR META GOOGL NVDA AAPL TSM SNDK MU BABA MSFT AVGO QCOM
AMD DIS ORCL CSCO UBER MRVL BRKB V WMT CRWV JPM RKLB NBIS WDC ARM COHR ASTS LLY NOK NVO CRM
ONDS IREN IBM NOW DELL AXTI CRDO AAOI AMAT HPE BX CRWD EBAY NFLX COST HIMS DKNG GME RIVN ZM
ADBE GLW ASML BMNR LRCX KLAC ALAB SMCI SONY TER CAT TTWO TXN FLEX APP SNOW GEV VRT SOFI PANW
PYPL GS RDDT KO VST SHOP NET DJT MRNA TEM PDD IONQ MARA MRK DDOG GTLB MDB ZS TEAM GPRO PATH
APLD ANET HUT AMC RUM TWST OKLO CVNA XOM UNH ACN NKE MP VKTX MCD AKAM RDW SNPS CEG IBKR BAC
EQT ABBV STM AMGN MELI PFE OXY SMR CCJ ETN JNJ NIO BE FLNC FRHC
HYUNDAI SKHYNIX SAMSUNG SAMSUNGEM LGELECTRONICS HANMI NAVER KODEX200 TENCENT MEITUAN
KUAISHOU XIAOMI POPMART BYD ZHONGJI HK1810 HK0700 HK0625 HK0992 HK1888
SPY QQQ IWM SOXL SOXS SQQQ TQQQ TZA UVXY TMF TBT SMH SOXX IGV XLE XBI GDX URNM IBIT BITO
EWY EWJ EWT EWZ EWZS EIDO NVDL TSLL MSTU AMDL CSOPSKHYNIX2L CSOPSAMSUNG2L
HD LITE USAR CIEN O KORU SLX DRAM SPCX OPENAI ANTHROPIC CBRS
"""
NON_CRYPTO = frozenset(f"{s}USDT" for s in _NON_CRYPTO.split())


def eligible(
    close: pd.DataFrame,
    quote_volume: pd.DataFrame,
    top: int = 50,
    min_history_h: int = 720,
    liquidity_window_h: int = 720,
    exclude: frozenset[str] = frozenset(),
) -> pd.DataFrame:
    """Masque booléen (ts × symbole) : coté à t, historique suffisant, top N en liquidité.

    Liquidité = volume en USDT des ``liquidity_window_h`` dernières heures (jusqu'à t
    inclus). Un contrat retiré de la cote sort de l'univers dès sa première heure sans barre.
    """
    cols = [c for c in close.columns if c not in EXCLUDED and c not in exclude]
    c, qv = close[cols], quote_volume[cols]
    listed = c.notna()
    history = listed.cumsum() >= min_history_h
    liq = qv.fillna(0).rolling(liquidity_window_h, min_periods=1).sum()
    ok = listed & history
    rank = liq.where(ok).rank(axis=1, ascending=False, method="first")
    out = ok & (rank <= top)
    return out.reindex(columns=close.columns, fill_value=False)
