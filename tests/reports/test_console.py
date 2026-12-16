from __future__ import annotations

from datetime import UTC, datetime

import pytest

from quant.reports import console

Q = {
    "instruments": [{k: 0 for k in console.KEEP} | {"instrument": "BTCUSDT", "x": 1}],
    "funding": [],
}


def test_console_data_pending_forex() -> None:
    d = console.console_data(
        Q,
        {"crypto": []},
        {"regimes": []},
        ("2022-01", "2026-11"),
        ["EURUSD"],
        datetime(2026, 12, 16, tzinfo=UTC),
    )
    assert d["pending"] == ["EURUSD"]
    assert "x" not in d["instruments"][0]
    assert d["generated"] == "2026-12-16 00:00 UTC"


def test_render_escapes_script_close() -> None:
    html = console.render("<script>const D=/*DATA*/null;</script>", {"a": "</script>"})
    assert html.count("</script>") == 1


def test_render_requires_marker() -> None:
    with pytest.raises(ValueError):
        console.render("<html></html>", {})
