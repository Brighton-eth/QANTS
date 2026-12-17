from quant.xs.universe import eligible

from .helpers import synthetic


def test_eligible_rules() -> None:
    p = synthetic()
    m = eligible(p["close"], p["quote_volume"], top=4, min_history_h=100, liquidity_window_h=50)
    assert not m["USDCUSDT"].any()  # stablecoin exclu
    assert not m.iloc[:99].any().any()  # historique insuffisant
    assert (m.iloc[150:].sum(axis=1) <= 4).all()
    assert not m["BBBUSDT"].iloc[:399].any()  # coté à 300 : éligible à 399
    assert not m["CCCUSDT"].iloc[900:].any()  # retiré de la cote
