import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from quant.xs.model import Fold, quarterly_folds, rank_ic, stack, walk_forward
from quant.xs.portfolio import funding_events, simulate, weights


def test_quarterly_folds_cover_period() -> None:
    f = quarterly_folds(pd.Timestamp("2023-01-01", tz="UTC"), pd.Timestamp("2023-08-15", tz="UTC"))
    assert [x.test_start.month for x in f] == [1, 4, 7]
    assert f[-1].test_end == pd.Timestamp("2023-08-15", tz="UTC")


def _toy(n: int = 3000, k: int = 10, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=n, freq="1h", tz="UTC")
    syms = [f"S{i}" for i in range(k)]
    f = pd.DataFrame(rng.normal(size=(n, k)), idx, syms)
    y = 0.3 * f + pd.DataFrame(rng.normal(size=(n, k)), idx, syms)
    X = stack({"f": f}, idx)
    return X, y.stack(future_stack=True).rename("y")


def test_walk_forward_purges_and_finds_signal() -> None:
    X, y = _toy()
    folds = [Fold(pd.Timestamp("2023-03-01", tz="UTC"), pd.Timestamp("2023-04-01", tz="UTC"))]
    seen: list[int] = []

    class Spy(Ridge):
        def fit(self, X, y):  # type: ignore[no-untyped-def]
            seen.append(len(X))
            return super().fit(X, y)

    p = walk_forward(X, y, folds, horizon_h=24, make_model=lambda: Spy(alpha=1.0))
    ts = X.index.get_level_values("ts")
    cutoff = folds[0].test_start - pd.Timedelta(hours=26)
    assert seen == [int((ts <= cutoff).sum())]  # rien après ts - h - 2
    assert p.index.get_level_values("ts").min() == folds[0].test_start
    assert rank_ic(p, y).mean() > 0.2


def test_weights_neutral_and_gross() -> None:
    s = pd.DataFrame([[1.0, 2.0, 3.0, np.nan]], columns=list("ABCD"))
    w = weights(s, gross=2.0)
    assert np.isclose(w.sum(axis=1).iloc[0], 0) and np.isclose(w.abs().sum(axis=1).iloc[0], 2)
    assert w["D"].iloc[0] == 0 and w["C"].iloc[0] > 0 > w["A"].iloc[0]


def test_simulate_timing_costs_funding() -> None:
    idx = pd.date_range("2024-01-01", periods=6, freq="1h", tz="UTC")
    close = pd.DataFrame({"A": [100, 100, 100, 110, 110, 110.0], "B": [100.0] * 6}, idx)
    target = pd.DataFrame({"A": [1.0], "B": [-1.0]}, index=idx[:1])  # décidé à la barre 0
    fe = pd.DataFrame({"A": [0.001]}, index=idx[3:4])
    out = simulate(target, close, fe, cost_bp=10)
    # position tenue à partir de la barre 2 : la hausse de la barre 3 est captée
    assert out["gross"].iloc[:3].sum() == 0 and np.isclose(out["gross"].iloc[3], 0.10)
    assert np.isclose(out["cost"].sum(), 2 * 10 / 1e4)  # entrée seulement, 2 jambes
    assert np.isclose(out["funding"].iloc[3], -0.001)  # le long paie


def test_simulate_ignores_future_targets() -> None:
    idx = pd.date_range("2024-01-01", periods=6, freq="1h", tz="UTC")
    close = pd.DataFrame({"A": [100, 101, 99, 103, 104, 100.0], "B": [100.0] * 6}, idx)
    t1 = pd.DataFrame({"A": [1.0, -1.0], "B": [-1.0, 1.0]}, index=idx[[0, 3]])
    t2 = t1.copy()
    t2.iloc[1] = [5.0, -5.0]
    a = simulate(t1, close, pd.DataFrame(), 5)["net"].iloc[:5]
    b = simulate(t2, close, pd.DataFrame(), 5)["net"].iloc[:5]
    pd.testing.assert_series_equal(a, b)  # décision à 3 : effet à partir de la barre 5


def test_funding_events_floor_hour() -> None:
    idx = pd.date_range("2024-01-01", periods=10, freq="1h", tz="UTC")
    f = pd.DataFrame(
        {"ts": pd.to_datetime(["2024-01-01 08:00:00.005"], utc=True), "funding_rate": [0.2]}
    )
    assert funding_events(idx, {"A": f})["A"].iloc[8] == 0.2


def test_weights_vol_beta_neutral_and_capped() -> None:
    rng = np.random.default_rng(1)
    cols = [f"S{i}" for i in range(20)]
    s = pd.DataFrame(rng.normal(size=(3, 20)), columns=cols)
    vol = pd.DataFrame(rng.uniform(0.01, 0.05, (3, 20)), columns=cols)
    beta = pd.DataFrame(rng.uniform(0.5, 2.0, (3, 20)), columns=cols)
    w = weights(s, gross=2.0, vol=vol, beta=beta, cap=0.15)
    assert np.allclose(w.abs().sum(axis=1), 2.0, rtol=0.01)
    assert (w.abs() <= 0.15 + 1e-9).all().all()
    assert np.allclose(w.sum(axis=1), 0, atol=0.05)
    assert np.allclose((w * beta).sum(axis=1), 0, atol=0.1)


def test_smooth_uses_past_only() -> None:
    from quant.xs.portfolio import smooth

    s = pd.DataFrame([[1.0, 2.0], [2.0, 1.0], [1.0, 2.0]], columns=["A", "B"])
    a = smooth(s, 2)
    s2 = s.copy()
    s2.iloc[2] = [5.0, -5.0]
    pd.testing.assert_frame_equal(smooth(s2, 2).iloc[:2], a.iloc[:2])
    assert a.iloc[1].tolist() == [0.0, 0.0]


def test_label_net_of_funding() -> None:
    from quant.labels.xs import forward_relative

    idx = pd.date_range("2024-01-01", periods=6, freq="1h", tz="UTC")
    close = pd.DataFrame({"A": [1.0] * 6, "B": [1.0] * 6}, idx)
    mask = pd.DataFrame(True, index=idx, columns=close.columns)
    fe = pd.DataFrame({"A": [0, 0, 0.01, 0, 0, 0.0]}, idx)  # payé pendant la barre 2
    y = forward_relative(close, mask, 2, fe)
    assert np.isclose(y["A"].iloc[0], -0.005) and np.isclose(y["A"].iloc[1], 0.0)


def _bars() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DatetimeIndex]:
    idx = pd.date_range("2024-01-01", periods=6, freq="1h", tz="UTC")
    close = pd.DataFrame({"A": [100, 100, 100, 110, 110, 110.0]}, idx)
    return close, close * 1.001, close * 0.999, idx


def test_limit_filled_when_price_trades_through() -> None:
    from quant.xs.portfolio import simulate_limit

    close, high, low, idx = _bars()
    low.iloc[2, 0] = 99.0  # la barre 2 traverse le prix de l'ordre (100)
    target = pd.DataFrame({"A": [1.0]}, index=idx[:1])
    out = simulate_limit(target, close, high, low, pd.DataFrame(), maker_bp=2, taker_bp=6)
    assert out["filled"].iloc[2] == 1.0 and np.isclose(out["cost"].iloc[2], 2e-4)
    assert np.isclose(out["gross"].iloc[3], 0.10)


def test_limit_missed_goes_taker_one_bar_late() -> None:
    from quant.xs.portfolio import simulate_limit

    close, high, low, idx = _bars()
    close.iloc[2, 0] = 105.0  # la barre 2 monte sans revenir : achat non rempli
    high, low = close * 1.001, close.copy()
    low.iloc[2, 0] = 100.0  # touche le prix sans le traverser : file d'attente, pas rempli
    target = pd.DataFrame({"A": [1.0]}, index=idx[:1])
    out = simulate_limit(target, close, high, low, pd.DataFrame(), maker_bp=2, taker_bp=6)
    assert out["filled"].sum() == 0 and np.isclose(out["cost"].iloc[2], 6e-4)
    assert out["gross"].iloc[2] == 0  # hausse de la barre 2 manquée
    assert np.isclose(out["gross"].iloc[3], 110 / 105 - 1)


def test_buffer_skips_small_changes() -> None:
    from quant.xs.portfolio import apply_buffer

    t = pd.DataFrame({"A": [0.10, 0.105, 0.20], "B": [-0.10, -0.08, -0.20]})
    b = apply_buffer(t, 0.01)
    assert b["A"].tolist() == [0.10, 0.10, 0.20] and b["B"].tolist() == [-0.10, -0.08, -0.20]


def test_no_short_where_blocked() -> None:
    from quant.reports.xs_model import no_short_where

    idx = pd.date_range("2024-01-01", periods=2, freq="8h", tz="UTC")
    s = pd.DataFrame({"A": [-1.0, -1.0], "B": [0.0, 0.0], "C": [1.0, 1.0]}, idx)
    blocked = pd.DataFrame({"A": [True, False], "B": [True, True], "C": [True, True]}, idx)
    out = no_short_where(s, blocked)
    assert out.loc[idx[0], "A"] == 0.0  # ramené à la médiane : pas de court
    assert out.loc[idx[1], "A"] == -1.0  # non bloqué : inchangé
    assert out.loc[idx[0], "C"] == 1.0  # les longs ne sont jamais touchés


def test_funding_paid_per_hour_is_past_only() -> None:
    import pytest

    from quant.reports.xs_model import funding_paid_per_hour

    idx = pd.date_range("2024-01-01", periods=200, freq="1h", tz="UTC")
    fe = pd.DataFrame({"A": 0.0}, idx)
    fe.iloc[::8, 0] = -0.001  # règlement toutes les 8 h
    base = funding_paid_per_hour(fe)
    fut = fe.copy()
    fut.iloc[150:, 0] = -0.5
    pd.testing.assert_frame_equal(base.iloc[:150], funding_paid_per_hour(fut).iloc[:150])
    assert base.iloc[100, 0] == pytest.approx(-0.001 * 9 / 72)


def test_listing_age_counts_listed_hours_only() -> None:
    from quant.reports.xs_model import listing_age_h

    idx = pd.date_range("2024-01-01", periods=5, freq="1h", tz="UTC")
    c = pd.DataFrame({"A": [1.0, 1, 1, 1, 1], "B": [np.nan, np.nan, 2.0, 2, 2]}, idx)
    age = listing_age_h(c)
    assert age["A"].tolist() == [1, 2, 3, 4, 5]
    assert age["B"].isna().iloc[:2].all() and age["B"].iloc[2:].tolist() == [1, 2, 3]


def test_residualize_removes_factor() -> None:
    from quant.xs.portfolio import residualize

    rng = np.random.default_rng(1)
    idx = pd.date_range("2024-01-01", periods=3, freq="8h", tz="UTC")
    cols = [f"S{i}" for i in range(20)]
    size = pd.DataFrame(rng.normal(size=(3, 20)), idx, cols)
    noise = pd.DataFrame(rng.normal(size=(3, 20)), idx, cols)
    out = residualize(2 * size + noise, [size])
    for t in idx:
        assert abs(np.corrcoef(out.loc[t], size.loc[t])[0, 1]) < 1e-9


def test_risk_scale_past_only_and_halves_after_loss() -> None:
    import pytest

    from quant.xs.portfolio import risk_scale

    idx = pd.date_range("2024-01-01", periods=2000, freq="1h", tz="UTC")
    rng = np.random.default_rng(2)
    net = pd.Series(rng.normal(0.0002, 0.002, len(idx)), idx)  # pas de perte
    at = pd.DatetimeIndex(idx[::8])
    base = risk_scale(net, at, 0.2)
    fut = net.copy()
    fut.iloc[1500:] = -0.05  # krach futur
    after = risk_scale(fut, at, 0.2)
    early = at[at < idx[1500]]
    pd.testing.assert_series_equal(base[early], after[early])
    late = at[at > idx[1600]]
    assert (after[late] <= 0.5 * 1.5 + 1e-12).all()  # perte > 10 % : levier divisé par deux
    expected = 0.2 / (0.002 * np.sqrt(24 * 365))
    assert base.iloc[-1] == pytest.approx(min(max(expected, 0.25), 1.5), rel=0.15)


def test_long_hedged_no_alt_short_and_beta_neutral() -> None:
    from quant.xs.portfolio import long_hedged

    idx = pd.date_range("2024-01-01", periods=2, freq="8h", tz="UTC")
    cols = ["BTCUSDT", "ETHUSDT", "AUSDT", "BUSDT", "CUSDT"]
    t = pd.DataFrame([[0.1, -0.2, 0.3, -0.4, 0.2]] * 2, idx, cols)
    beta = pd.DataFrame([[1.0, 1.2, 1.5, 1.0, 0.8]] * 2, idx, cols)
    w = long_hedged(t, beta, gross_long=1.0, cap=None)
    assert (w[["AUSDT", "BUSDT", "CUSDT"]] >= 0).all().all()
    assert w[["AUSDT", "CUSDT"]].sum(axis=1).iloc[0] == 1.0
    assert ((w * beta).sum(axis=1).abs() < 1e-12).all()
    assert (w[["BTCUSDT", "ETHUSDT"]] < 0).all().all()
