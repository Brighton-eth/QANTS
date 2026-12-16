from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from quant.data import oanda


def candle(t: str, o: float, c: float, complete: bool = True) -> dict[str, Any]:
    q = lambda x: f"{x:.5f}"  # noqa: E731
    mid = {"o": q(o), "h": q(max(o, c) + 1e-4), "l": q(min(o, c) - 1e-4), "c": q(c)}
    return {
        "time": t,
        "complete": complete,
        "volume": 12,
        "mid": mid,
        "bid": {**mid, "c": q(c - 5e-5)},
        "ask": {**mid, "c": q(c + 5e-5)},
    }


class Resp:
    def __init__(self, status: int, payload: dict[str, Any] | None = None) -> None:
        self.status_code, self._p, self.text = status, payload or {}, "erreur"

    def json(self) -> dict[str, Any]:
        return self._p


class FakeSession:
    """Renvoie une bougie par minute demandée (deux pour l'exemple), en notant les appels."""

    def __init__(self, statuses: list[int] | None = None) -> None:
        self.calls: list[tuple[str, dict[str, str]]] = []
        self.statuses = statuses or []

    def get(self, url: str, params: dict[str, str], timeout: int) -> Resp:
        self.calls.append((url, params))
        if self.statuses:
            return Resp(self.statuses.pop(0))
        if url.endswith("/accounts"):
            return Resp(200, {"accounts": [{"id": "x"}]})
        t0 = pd.Timestamp(params["from"])
        return Resp(
            200,
            {
                "candles": [
                    candle((t0 - pd.Timedelta(minutes=1)).isoformat(), 1.1, 1.1),  # hors jour
                    candle(t0.isoformat(), 1.1000, 1.1002),
                    candle((t0 + pd.Timedelta(minutes=1)).isoformat(), 1.1002, 1.1001),
                    candle((t0 + pd.Timedelta(minutes=2)).isoformat(), 1.1, 1.1, False),
                ]
            },
        )


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(oanda.time, "sleep", lambda s: None)
    monkeypatch.setattr(oanda, "PAUSE_S", 0)


def test_pair() -> None:
    assert oanda.pair("EURUSD") == "EUR_USD"
    with pytest.raises(ValueError):
        oanda.pair("BTCUSDT")


def test_token_from_env_then_dotenv(tmp_path: Path) -> None:
    assert oanda.load_token(tmp_path, {"OANDA_API_TOKEN": " abc "}) == "abc"
    (tmp_path / ".env").write_text("# commentaire\nAUTRE=1\nexport OANDA_API_TOKEN='xyz'\n")
    assert oanda.load_token(tmp_path, {}) == "xyz"


def test_token_missing_says_where(tmp_path: Path) -> None:
    with pytest.raises(oanda.OandaError, match=".env"):
        oanda.load_token(tmp_path, {})


def test_parse_keeps_complete_and_spread() -> None:
    df = oanda.parse_candles(
        {
            "candles": [
                candle("2024-01-02T00:00:00.000000000Z", 1.1, 1.1002),
                candle("2024-01-02T00:01:00.000000000Z", 1.1, 1.1, complete=False),
            ]
        }
    )
    assert list(df.columns) == oanda.COLS and len(df) == 1
    assert str(df["ts"].dt.tz) == "UTC"
    assert df["close"].iloc[0] == pytest.approx(1.1002)
    assert df["spread"].iloc[0] == pytest.approx(1e-4)
    assert (df["high"] >= df[["open", "close"]].max(axis=1)).all()


def test_retry_then_auth_error() -> None:
    s = FakeSession([429, 503])
    assert oanda.check(s, "https://x/v3") == 1  # type: ignore[arg-type]
    assert len(s.calls) == 3
    with pytest.raises(oanda.OandaError, match="jeton"):
        oanda.check(FakeSession([401]), "https://x/v3")  # type: ignore[arg-type]


def test_bars_day_window_cache_and_resume(tmp_path: Path) -> None:
    s = FakeSession()
    df = oanda.bars(
        "EURUSD",
        "2024-01",
        "2024-01",
        s,
        "https://x/v3",
        tmp_path,
        today=date(2024, 1, 8),  # type: ignore[arg-type]
    )
    # 1er au 7 janvier, samedi 6 exclu : 6 requêtes, 2 minutes complètes par jour
    assert len(s.calls) == 6 and len(df) == 12
    url, params = s.calls[0]
    assert url == "https://x/v3/instruments/EUR_USD/candles"
    assert params["granularity"] == "M1" and params["price"] == "MBA"
    assert params["from"] == "2024-01-01T00:00:00Z" and params["to"] == "2024-01-02T00:00:00Z"
    assert df["ts"].is_monotonic_increasing and df["ts"].min() == pd.Timestamp(
        "2024-01-01", tz="UTC"
    )
    s2 = FakeSession()
    again = oanda.bars(
        "EURUSD",
        "2024-01",
        "2024-01",
        s2,
        "https://x/v3",
        tmp_path,
        today=date(2024, 1, 9),  # type: ignore[arg-type]
    )
    assert len(s2.calls) == 1 and len(again) == 14  # seul le 8 janvier est demandé


def test_session_header_has_token_only_there() -> None:
    s = oanda.session("secret")
    assert s.headers["Authorization"] == "Bearer secret"
