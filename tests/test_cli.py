from __future__ import annotations

from typer.testing import CliRunner

from quant.cli import app

runner = CliRunner()


def test_help_lists_commands() -> None:
    out = runner.invoke(app, ["--help"]).output
    for cmd in ("data", "qa", "explore", "regimes", "console", "config"):
        assert cmd in out


def test_config_check() -> None:
    res = runner.invoke(app, ["config", "check"])
    assert res.exit_code == 0, res.output
    assert "plafond actuel 1000" in res.output
