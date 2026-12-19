import numpy as np
import pandas as pd
import pytest

from quant.xs import engines


def _panel(n=800, k=3, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=n, freq="1h", tz="UTC")
    r = rng.normal(0.0002, 0.01, (n, k))
    close = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=idx, columns=list("ABC")[:k])
    return close, pd.DataFrame(True, index=idx, columns=close.columns)


def test_trend_scores_bounds_and_direction():
    idx = pd.date_range("2023-01-01", periods=400, freq="1h", tz="UTC")
    close = pd.DataFrame({"UP": np.linspace(1, 2, 400), "DN": np.linspace(2, 1, 400)}, index=idx)
    s = engines.trend_scores(close, pd.DataFrame(True, index=idx, columns=close.columns))
    assert s["UP"].iloc[-1] == 1.0 and s["DN"].iloc[-1] == -1.0
    assert s.abs().max().max() <= 1.0


def test_trend_scores_past_only():
    close, mask = _panel()
    base = engines.trend_scores(close, mask)
    t = 500
    fut = close.copy()
    fut.iloc[t + 1 :] *= 3.0
    pert = engines.trend_scores(fut, mask)
    pd.testing.assert_frame_equal(base.iloc[: t + 1], pert.iloc[: t + 1])
    v0, v1 = engines.realized_vol(close), engines.realized_vol(fut)
    pd.testing.assert_frame_equal(v0.iloc[: t + 1], v1.iloc[: t + 1])


def test_trend_weights_caps():
    close, mask = _panel()
    s = engines.trend_scores(close, mask)
    w = engines.trend_weights(s, engines.realized_vol(close), target_vol=5.0, cap=0.4, gross=1.0)
    assert w.abs().max().max() <= 0.4 + 1e-12
    assert (w.abs().sum(axis=1) <= 1.0 + 1e-9).all()


def test_carry_state_hysteresis():
    idx = pd.date_range("2023-01-01", periods=6, freq="8h", tz="UTC")
    f = pd.DataFrame({"A": [1, 3, 2, 1.5, 0.5, 3]}, index=idx) * 1e-5
    st = engines.carry_state(f, enter=2.5e-5, exit=1e-5)
    assert st["A"].tolist() == [False, True, True, True, False, True]
    with pytest.raises(ValueError):
        engines.carry_state(f, enter=1e-5, exit=2e-5)


def test_carry_state_nan_exits():
    idx = pd.date_range("2023-01-01", periods=3, freq="8h", tz="UTC")
    f = pd.DataFrame({"A": [3e-5, np.nan, 3e-5]}, index=idx)
    assert engines.carry_state(f, 2e-5, 1e-5)["A"].tolist() == [True, False, True]


def test_carry_weights_budget_and_cap():
    idx = pd.date_range("2023-01-01", periods=2, freq="8h", tz="UTC")
    st = pd.DataFrame({"A": [True, True], "B": [False, True]}, index=idx)
    w = engines.carry_weights(st, cap=0.6, budget=1.0)
    assert w.loc[idx[0], "A"] == 0.6 and w.loc[idx[1]].tolist() == [0.5, 0.5]


def _rets(n=200, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=n, freq="D", tz="UTC")
    return pd.DataFrame(
        {"a": rng.normal(0, 0.02, n), "b": rng.normal(0, 0.01, n), "c": rng.normal(0, 0.001, n)},
        index=idx,
    )


def test_allocate_inverse_vol_sums_to_one_and_caps():
    r = _rets()
    a = engines.allocate(r, window_d=60, caps={"c": 1 / 3})
    assert np.allclose(a.sum(axis=1), 1.0)
    late = a.iloc[-1]
    assert late["c"] <= 1 / 3 + 1e-9 and late["b"] > late["a"]


def test_allocate_past_only():
    r = _rets()
    base = engines.allocate(r, window_d=60)
    fut = r.copy()
    fut.iloc[150:] *= 10
    pert = engines.allocate(fut, window_d=60)
    pd.testing.assert_frame_equal(base.iloc[:151], pert.iloc[:151])


def test_combine_cost_on_reallocation():
    r = _rets(5)
    s = pd.DataFrame({"a": [1, 1, 0, 0, 0], "b": 0.0, "c": [0, 0, 1, 1, 1]}, index=r.index)
    out = engines.combine(r, s, pd.Series({"a": 2.0, "b": 2.0, "c": 2.0}), 10.0)
    assert out["cost"].iloc[2] == pytest.approx(2 * 2.0 * 10 / 1e4)
    assert out["cost"].iloc[3] == 0.0


def test_e1_history_requires_read_month(tmp_path, monkeypatch):
    import json

    from quant.reports import xs_engines, xs_final

    idx = pd.date_range("2025-12-01", periods=3, freq="D", tz="UTC")
    pd.DataFrame({"hgb_h24_limite": [1.01, 1.02, 1.03]}, index=idx).to_csv(
        tmp_path / "courbes-E1-neutre.csv"
    )
    monkeypatch.setattr(xs_engines, "OUT", tmp_path)
    first = xs_final.months()[0]
    with pytest.raises(FileNotFoundError):
        xs_engines._e1_history(first)
    (tmp_path / f"diagnostic-{first}-neutre.json").write_text(
        json.dumps({"limite": {"daily": {"2025-12-08": 0.01}}})
    )
    h = xs_engines._e1_history(first)
    assert h.index[-1] == pd.Timestamp("2025-12-08", tz="UTC") and len(h) == 4


def test_portfolio_final_order_starts_in_may():
    from quant.lab.final import FinalBlockLocked
    from quant.reports import xs_engines, xs_final

    xs_final.check_order("2026-05", set(), xs_engines.COMBO_FIRST_MONTH)
    with pytest.raises(FinalBlockLocked):
        xs_final.check_order("2026-06", set(), xs_engines.COMBO_FIRST_MONTH)


def test_annualized_basis():
    t = pd.Timestamp("2025-01-01", tz="UTC")
    e = t + pd.Timedelta(days=73)
    assert engines.annualized_basis(101.0, 100.0, t, e) == pytest.approx(0.05)
    assert np.isnan(engines.annualized_basis(101.0, 100.0, e, e))


def test_basis_positions_enter_hold_and_exit_before_expiry():
    at = pd.date_range("2025-01-01", periods=10, freq="D", tz="UTC")
    spot = pd.Series(100.0, index=at)
    e = {"A": at[0] + pd.Timedelta(days=60), "B": at[0] + pd.Timedelta(days=8)}
    futs = pd.DataFrame({"A": [102.0] * 3 + [100.1] * 7, "B": [103.0] * 10}, index=at)
    w = engines.basis_positions(spot, futs, e, at, 0.08, 0.02, 14, 120, 2, 0.5)
    # A : base 12 %/an au départ -> tenu ; puis la base tombe sous 2 % -> sortie
    assert w["A"].iloc[:3].tolist() == [0.5, 0.5, 0.5] and w["A"].iloc[3] == 0.0
    assert (w["B"] == 0).all()  # trop proche de l'échéance (< 14 j)


def test_basis_positions_past_only():
    at = pd.date_range("2025-01-01", periods=20, freq="D", tz="UTC")
    spot = pd.Series(np.linspace(100, 110, 20), index=at)
    e = {"A": at[0] + pd.Timedelta(days=90)}
    futs = pd.DataFrame({"A": spot.to_numpy() * 1.03}, index=at)
    base = engines.basis_positions(spot, futs, e, at, 0.08, 0.02, 14, 120, 2, 0.5)
    f2 = futs.copy()
    f2.iloc[11:] = 50.0
    pert = engines.basis_positions(spot, f2, e, at, 0.08, 0.02, 14, 120, 2, 0.5)
    pd.testing.assert_frame_equal(base.iloc[:11], pert.iloc[:11])


def _listings(n=1200):
    idx = pd.date_range("2023-01-01", periods=n, freq="1h", tz="UTC")
    rng = np.random.default_rng(1)
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.005, (n, 4)), axis=0)), idx, ["OLD", "A", "B", "C"]
    )
    close.iloc[:100, 1] = np.nan  # A coté à 100
    close.iloc[:200, 2] = np.nan  # B coté à 200
    close.iloc[:300, 3] = np.nan  # C coté à 300
    return close


def test_listing_shorts_enters_after_delay_and_holds():
    close = _listings()
    w = engines.listing_shorts(close, close.index[1], delay_h=72, hold_h=500, cap=0.1)
    assert (w["OLD"] == 0).all()  # coté avant la date : jamais vendu
    a = w["A"]
    assert (a.iloc[:172] == 0).all() and a.iloc[172] < 0
    assert (a.iloc[172:672] == a.iloc[172]).all() and (a.iloc[672:] == 0).all()
    assert (w <= 0).all().all() and w.abs().max().max() <= 0.1


def test_listing_shorts_stop_no_reentry_and_delisting():
    close = _listings()
    close.iloc[250:, 1] = close.iloc[249, 1] * 1.5  # A : +50 % après l'entrée -> coupé
    close.iloc[400:, 2] = np.nan  # B : retiré de la cote à 400
    w = engines.listing_shorts(close, close.index[1], delay_h=72, hold_h=700, stop_up=0.3)
    assert w["A"].iloc[249] < 0 and (w["A"].iloc[250:] == 0).all()
    assert w["B"].iloc[399] < 0 and (w["B"].iloc[400:] == 0).all()


def test_listing_shorts_gross_cap_serves_first_come():
    close = _listings()
    w = engines.listing_shorts(
        close, close.index[1], delay_h=72, hold_h=1000, cap=0.4, vol_budget=10.0, gross_max=1.0
    )
    assert np.isclose(w.abs().sum(axis=1).max(), 1.0)
    assert np.isclose(w["A"].iloc[200], -0.4) and np.isclose(w["C"].iloc[400], -0.2)


def test_listing_positions_stop_fills_inside_the_bar():
    close = _listings()
    high, open_ = close * 1.001, close.copy()
    p_in = close.iloc[173, 1]  # A coté à 100, décision à 172, entrée à la clôture de 173
    high.iloc[250, 1] = p_in * 1.5  # mèche au-dessus du stop dans la barre 250
    held, ret = engines.listing_positions(
        close, high, open_, close.index[1], delay_h=72, hold_h=500, stop_slip=0.005
    )
    a = held["A"]
    assert (a.iloc[:174] == 0).all() and a.iloc[174] < 0  # tenu à partir de e + 2
    assert a.iloc[250] < 0 and (a.iloc[251:] == 0).all()  # racheté dans la barre 250
    assert np.isclose(ret["A"].iloc[250], p_in * 1.3 * 1.005 / close.iloc[249, 1] - 1)
    assert (held["OLD"] == 0).all()


def test_listing_positions_gap_fills_at_open_and_time_exit():
    close = _listings()
    high, open_ = close * 1.001, close.copy()
    p_in = close.iloc[273, 2]  # B : décision à 272, entrée à 273
    open_.iloc[300, 2] = high.iloc[300, 2] = p_in * 2.0  # saut au-dessus du stop
    held, ret = engines.listing_positions(
        close, high, open_, close.index[1], delay_h=72, hold_h=100, gross_max=1.0
    )
    assert np.isclose(ret["B"].iloc[300], p_in * 2.0 * 1.005 / close.iloc[299, 2] - 1)
    assert held["A"].iloc[274] == 0 and (held["A"].iloc[174:274] < 0).all()  # 172 + 100 + 1


def test_simulate_held_charges_turnover_and_funding():
    from quant.xs import portfolio

    idx = pd.date_range("2024-01-01", periods=4, freq="1h", tz="UTC")
    held = pd.DataFrame({"X": [0.0, -0.5, -0.5, 0.0]}, idx)
    ret = pd.DataFrame({"X": [0.0, 0.02, -0.04, 0.01]}, idx)
    fe = pd.DataFrame({"X": [0.0, 0.0, 0.001, 0.0]}, idx)
    out = portfolio.simulate_held(held, ret, fe, cost_bp=10)
    assert np.isclose(out["gross"].sum(), -0.5 * 0.02 + 0.5 * 0.04)
    assert np.isclose(out["cost"].sum(), 1.0 * 10 / 1e4)
    assert np.isclose(out["funding"].sum(), 0.5 * 0.001)


def test_frozen_v2_and_h031_read_from_june_in_order():
    from quant.lab.final import FinalBlockLocked
    from quant.reports import xs_engines, xs_final

    for name in ("portefeuille-v2", "cotations-stop"):
        _, first, _, _ = xs_engines.FINAL_ENGINES[name]
        assert first == "2026-06"
        xs_final.check_order("2026-06", set(), first)
        with pytest.raises(FinalBlockLocked):
            xs_final.check_order("2026-07", set(), first)
        with pytest.raises(FinalBlockLocked):
            xs_final.check_order("2026-05", set(), first)


def test_final_engine_month_refuses_without_confirm(monkeypatch):
    from quant.lab.final import FinalBlockLocked
    from quant.reports import xs_engines

    monkeypatch.setattr("quant.lab.final.openings", lambda hyp: [])
    with pytest.raises(FinalBlockLocked):
        xs_engines.run_final_engine_month("portefeuille-v2", "2026-06", confirm=False)


def test_allocate_idle_engine_gets_nothing_and_floor_caps_share():
    idx = pd.date_range("2024-01-01", periods=200, freq="D", tz="UTC")
    rng = np.random.default_rng(0)
    r = pd.DataFrame(
        {"a": rng.normal(0, 0.01, 200), "b": rng.normal(0, 0.001, 200), "c": 0.0}, index=idx
    )
    r.loc[r.index[-105:], "b"] = rng.normal(0, 1e-10, 105)  # b à l'arrêt : bruit de calcul seul
    old = engines.allocate(r, 90)
    assert old["b"].iloc[-1] > 0.99  # défaut d'H-026 : tout sur le moteur à l'arrêt
    new = engines.allocate(r, 90, vol_floor=0.02 / np.sqrt(365), idle_days=3)
    assert new["b"].iloc[-1] == 0 and new["c"].iloc[-1] == 0
    assert np.isclose(new["a"].iloc[-1], 1.0)
    early = new.iloc[80]  # b actif : plancher -> part bornée
    assert 0 < early["b"] < 0.99 and np.isclose(early.sum(), 1.0)


def test_allocate_all_idle_stays_in_cash():
    idx = pd.date_range("2024-01-01", periods=120, freq="D", tz="UTC")
    r = pd.DataFrame({"a": 0.0, "b": 0.0}, index=idx)
    r.iloc[:40] = 0.001 * np.sin(np.arange(40))[:, None]
    out = engines.allocate(r, 30, min_obs=10, vol_floor=1e-4, idle_days=3)
    assert (out.iloc[-1] == 0).all()


def test_corrected_portfolio_reads_from_july():
    from quant.lab.final import FinalBlockLocked
    from quant.reports import xs_engines, xs_final

    _, first, _, _ = xs_engines.FINAL_ENGINES["portefeuille-v3"]
    assert first == "2026-07"
    with pytest.raises(FinalBlockLocked):
        xs_final.check_order("2026-06", set(), first)  # juin déjà lu pour H-026 : jamais pour H-032
