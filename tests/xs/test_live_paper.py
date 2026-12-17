"""T-10.6 : décision en direct du modèle panel et boucle de paper trading (sans réseau)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from quant import settings
from quant.data import xs_api
from quant.execution import xs_paper
from quant.execution.broker import SimBroker
from quant.xs import live

SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT"]
START = pd.Timestamp("2026-11-01", tz="UTC")
N = 1000
DESIGN = {"top": 50, "horizon_h": 24, "rebalance_h": 8, "gross": 2.0, "cap": 0.5}


def kline_rows(seed: int = 0, n: int = N) -> dict[str, list[list[Any]]]:
    """Réponses /klines synthétiques (chaînes, comme l'API)."""
    rng = np.random.default_rng(seed)
    out: dict[str, list[list[Any]]] = {}
    for j, s in enumerate(SYMS):
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.004 * (1 + j / 3), n)))
        rows = []
        for i in range(n):
            t = int((START + pd.Timedelta(hours=i)).value // 1_000_000)
            qv = float(rng.uniform(1e6, 5e6))
            vol = qv / close[i]
            c = f"{close[i]:.6f}"
            rows.append(
                [t, c, f"{close[i] * 1.002:.6f}", f"{close[i] * 0.998:.6f}", c, f"{vol:.4f}",
                 t + 3_599_999, f"{qv:.2f}", 500, f"{vol / 2:.4f}", f"{qv / 2:.2f}", "0"]
            )  # fmt: skip
        out[s] = rows
    return out


def panel(now: pd.Timestamp, seed: int = 0) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    rows = kline_rows(seed)
    bars = {s: xs_api.klines_frame(r, now) for s, r in rows.items()}
    fund_rows = [
        {"fundingTime": int((START + pd.Timedelta(hours=8 * i)).value // 1_000_000),
         "fundingRate": "0.0001"}
        for i in range(N // 8)
    ]  # fmt: skip
    fund = {s: xs_api.funding_frame(fund_rows) for s in SYMS}
    fund = {s: f[f["ts"] <= now] for s, f in fund.items()}
    return bars, fund


class FirstFeature:
    """Modèle trivial : prédiction = première feature (rendement résiduel 1 h)."""

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.nan_to_num(x[:, 0])


NOW = START + pd.Timedelta(hours=N - 1, minutes=2)  # avant-dernière barre close


# ------------------------------------------------------------------ API publique (pur)


def test_perpetual_filter_and_top() -> None:
    info = {
        "symbols": [
            {"symbol": "BTCUSDT", "contractType": "PERPETUAL", "quoteAsset": "USDT",
             "status": "TRADING"},
            {"symbol": "USDCUSDT", "contractType": "PERPETUAL", "quoteAsset": "USDT",
             "status": "TRADING"},
            {"symbol": "ETHUSDT_260327", "contractType": "CURRENT_QUARTER", "quoteAsset": "USDT",
             "status": "TRADING"},
            {"symbol": "OLDUSDT", "contractType": "PERPETUAL", "quoteAsset": "USDT",
             "status": "SETTLING"},
            {"symbol": "ETHUSDT", "contractType": "PERPETUAL", "quoteAsset": "USDT",
             "status": "TRADING"},
        ]
    }  # fmt: skip
    allowed = xs_api.perpetual_usdt(info)
    assert allowed == ["BTCUSDT", "ETHUSDT"]
    tickers = [
        {"symbol": "BTCUSDT", "quoteVolume": "10"},
        {"symbol": "ETHUSDT", "quoteVolume": "20"},
    ]
    assert xs_api.top_by_volume(tickers, allowed, 1) == ["ETHUSDT"]


def test_klines_frame_drops_open_bar() -> None:
    rows = kline_rows()["BTCUSDT"][:5]
    now = START + pd.Timedelta(hours=4, minutes=30)  # barre de 04 h en cours
    df = xs_api.klines_frame(rows, now)
    assert len(df) == 4
    assert df["ts"].iloc[-1] == START + pd.Timedelta(hours=3)


def test_decision_clock() -> None:
    t = pd.Timestamp("2026-12-17 08:01:30", tz="UTC")
    assert live.last_decision_bar(t) == pd.Timestamp("2026-12-17 07:00", tz="UTC")
    assert live.last_decision_bar(t - pd.Timedelta(minutes=2)) == pd.Timestamp(
        "2026-12-16 23:00", tz="UTC"
    )
    assert xs_paper.next_decision_time(pd.Timestamp("2026-12-17 08:00:10", tz="UTC")) == (
        pd.Timestamp("2026-12-17 08:01:30", tz="UTC")
    )
    assert xs_paper.next_decision_time(pd.Timestamp("2026-12-17 08:05", tz="UTC")) == (
        pd.Timestamp("2026-12-17 16:01:30", tz="UTC")
    )


def test_stop_fraction() -> None:
    assert xs_paper.stop_fraction(0.06) == pytest.approx(0.06 * np.sqrt(8 / 24))
    assert xs_paper.stop_fraction(0.001) == 0.005
    assert xs_paper.stop_fraction(float("nan")) == 0.05


# ------------------------------------------------------------------ décision


def test_decide_neutral_and_causal() -> None:
    bars, fund = panel(NOW)
    d = live.decide(FirstFeature(), DESIGN, bars, fund, NOW)
    assert d.ts == live.last_decision_bar(NOW)
    assert len(d.weights) >= 4
    assert abs(d.weights.sum()) < 0.05  # neutre au marché
    assert d.weights.abs().sum() == pytest.approx(2.0, rel=0.02)
    assert d.prices.notna().all() and (d.daily_vol > 0).all()
    # Les barres postérieures à la décision (même closes) ne changent rien.
    later = NOW + pd.Timedelta(hours=6)
    bars2, fund2 = panel(later)
    d2 = live.decide(FirstFeature(), DESIGN, bars2, fund2, NOW)
    pd.testing.assert_series_equal(d.weights, d2.weights)


def test_decide_refuses_missing_bar() -> None:
    bars, fund = panel(NOW)
    with pytest.raises(RuntimeError):
        live.decide(FirstFeature(), DESIGN, bars, fund, NOW + pd.Timedelta(days=3))


# ------------------------------------------------------------------ boucle paper (simulateur)


def make_paper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> xs_paper.XsPaper:
    monkeypatch.setattr(settings, "DATA", tmp_path)
    bars, fund = panel(NOW)
    last = {s: float(b["close"].iloc[-1]) for s, b in bars.items()}
    broker = SimBroker(cash=1000.0)
    return xs_paper.make(
        broker,
        FirstFeature(),
        DESIGN,
        True,
        lambda now: (bars, fund),
        lambda syms: {s: last[s] for s in syms if s in last},
        NOW,
    )


def test_paper_limit_then_market(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = make_paper(tmp_path, monkeypatch)
    p.on_decision(NOW)
    broker = p.broker
    assert isinstance(broker, SimBroker)
    assert broker.pending and not broker.pos  # ordres limites seulement, rien d'exécuté
    assert p.market_at == NOW + xs_paper.MARKET_AFTER
    p.on_market_leg(NOW + xs_paper.MARKET_AFTER)
    assert not broker.pending
    assert p.decision is not None
    sent = {e["symbol"] for e in p.events if e["event"] == "ordre"}
    refused = {e["symbol"] for e in p.events if e["event"] == "refus_risque"}
    assert sent and refused.isdisjoint(sent)  # un refus du risque n'est jamais contourné
    for sym, w in p.decision.weights.items():
        if sym in sent:
            notional = broker.pos.get(sym, 0.0) * broker.prices[sym]
            assert notional == pytest.approx(w * 1000, rel=0.05)
    p.on_minute(NOW + pd.Timedelta(hours=1))
    assert not p.router.kill.tripped
    log = tmp_path / "paper" / f"xs-{NOW:%Y-%m-%d}.jsonl"
    text = log.read_text(encoding="utf-8")
    assert '"event": "decision"' in text and '"event": "execution"' in text


def test_paper_rejected_order_is_logged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = make_paper(tmp_path, monkeypatch)

    def boom(*a: Any, **k: Any) -> None:
        raise ValueError("précision")

    monkeypatch.setattr(p.broker, "place", boom)
    p.on_decision(NOW)  # ne lève pas
    assert any(e["event"] == "ordre_refuse" for e in p.events)


def test_run_survives_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = make_paper(tmp_path, monkeypatch)
    clock = iter(NOW + pd.Timedelta(minutes=m) for m in range(0, 200, 1))
    calls = {"n": 0}
    orig = p.on_minute

    def flaky(now: pd.Timestamp) -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            raise ConnectionError("réseau")
        orig(now)

    monkeypatch.setattr(p, "on_minute", flaky)
    xs_paper.run(p, hours=1.5, clock=lambda: next(clock), sleep=lambda s: None)
    kinds = [e["event"] for e in p.events]
    assert "erreur" in kinds and kinds[-1] == "arret"
    assert [e["event"] for e in p.events].count("decision") == 1  # une seule décision en 1 h 30
    assert any(e["event"] == "execution" and e["maker"] for e in p.events)  # limites remplies
