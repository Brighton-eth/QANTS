from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from quant.data import store
from quant.reports import console
from tests.conftest import make_bars

Q = {
    "instruments": [{k: 0 for k in console.KEEP} | {"instrument": "BTCUSDT", "x": 1}],
    "funding": [],
}


def test_keep_missing_prices_keeps_forex_published_from_the_pc() -> None:
    """Un rebuild sans barres forex (cloud) ne doit pas effacer les prix forex publiés."""
    old = {"BTCUSDT": {"daily": "ancien"}, "EURUSD": {"daily": "pc"}}
    new = {"BTCUSDT": {"daily": "neuf"}}
    assert console.keep_missing_prices(new, old) == {
        "BTCUSDT": {"daily": "neuf"},
        "EURUSD": {"daily": "pc"},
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


PRD = """
## Plan de livraison

**EPIC-0 · Fondations (phase 1).** Terminé quand : CI au vert.

- [x] T-0.1 Créer le dépôt
- [x] T-0.2 Migrer le code

**EPIC-1 · Données.** Terminé quand : 5 instruments prêts.

- [x] T-1.1 Perpétuels
- [ ] T-1.2 Forex

**EPIC-2 · Features.** Terminé quand : tests de causalité.

- [ ] T-2.1 Bibliothèque

**EPIC-9 · Console (en continu).** Chaque épic met à jour la console.

## Questions ouvertes

- [ ] Quel broker forex ?
"""

LOG = (
    "Merge pull request #2 from o/t-1.1\x1fT-1.1 : perpétuels\n\x1f2026-12-16T23:17:21+01:00\x1e\n"
    "Merge branch 'main' into x\x1f\x1f2026-12-16T23:00:00+01:00\x1e\n"
    "Merge pull request #5 from o/t-0.1\x1fT-0.1 + T-0.2 : fondations\x1f2026-12-15T10:00:00Z\x1e\n"
)


def test_parse_plan_reads_epics_and_tasks_only() -> None:
    e = console.parse_plan(PRD)
    assert [x["id"] for x in e] == ["EPIC-0", "EPIC-1", "EPIC-2", "EPIC-9"]
    assert e[0]["goal"] == "CI au vert."
    assert [(t["id"], t["done"]) for t in e[1]["tasks"]] == [("T-1.1", True), ("T-1.2", False)]
    assert e[3]["tasks"] == []  # la question ouverte n'est pas une tâche


def test_parse_merges_keeps_pull_requests() -> None:
    m = console.parse_merges(LOG)
    assert [x["pr"] for x in m] == [2, 5]
    assert m[1]["tasks"] == ["T-0.1", "T-0.2"]
    assert m[0]["date"] == "2026-12-16"


def test_progress_links_prs_and_finds_current_epic() -> None:
    p = console.progress(console.parse_plan(PRD), console.parse_merges(LOG))
    assert (p["done"], p["total"]) == (3, 5)
    assert p["current"] == "EPIC-1"
    t = {t["id"]: t["prs"] for e in p["epics"] for t in e["tasks"]}
    assert t["T-0.2"] == [5] and t["T-1.1"] == [2] and t["T-2.1"] == []
    assert [m["pr"] for m in p["merges"]] == [5, 2]  # plus récente d'abord


@pytest.mark.parametrize(
    "remote",
    ["https://github.com/o/r.git", "git@github.com:o/r.git", "https://github.com/o/r\n"],
)
def test_repo_url(remote: str) -> None:
    assert console.repo_url(remote) == "https://github.com/o/r"


def test_repo_url_other_host() -> None:
    assert console.repo_url("https://example.com/o/r") is None


def test_prices_daily_and_hourly(tmp_path: Path) -> None:
    df = make_bars("2024-01-01", 40 * 1440)
    df["venue"] = "binance_spot"
    store.write_bars("BTCUSDT", df, root=tmp_path)
    p = console.prices([("BTCUSDT", "binance_spot"), ("ETHUSDT", "binance_spot")], tmp_path)
    assert list(p) == ["BTCUSDT"]
    d, h = p["BTCUSDT"]["daily"], p["BTCUSDT"]["hourly"]
    assert len(d["t"]) == 40 and d["t"][0] == "2024-01-01"
    day = df[df["ts"] < "2024-01-02"]
    assert d["c"][0] == pytest.approx(day["close"].iloc[-1])
    assert d["h"][0] == pytest.approx(day["high"].max())
    assert d["v"][0] == pytest.approx(day["volume"].sum(), rel=1e-6)
    assert len(h["t"]) == 30 * 24 + 1 and h["t"][-1] == "2024-02-09T23:00"


def test_prices_open_is_first_minute(tmp_path: Path) -> None:
    df = make_bars("2024-01-01", 2 * 1440)
    df["venue"] = "binance_spot"
    store.write_bars("BTCUSDT", df, root=tmp_path)
    d = console.prices([("BTCUSDT", "binance_spot")], tmp_path)["BTCUSDT"]["daily"]
    assert d["o"][1] == pytest.approx(df["open"].iloc[1440])


def test_hypotheses_summary_flags_invalid(tmp_path: Path) -> None:
    (tmp_path / "H-009.yaml").write_text("id: H-009\ntitre: x\n")
    out = console.hypotheses(tmp_path)
    assert out[0]["id"] == "H-009" and out[0]["statut"] == "invalide"
    real = console.hypotheses()
    assert {h["id"] for h in real} >= {"H-001"}
    assert all(h["dsr_min"] >= 0.95 for h in real if h["statut"] != "invalide")


def test_trials_summary_empty_and_best(tmp_path: Path) -> None:
    from quant.lab import trials

    path = tmp_path / "trials.parquet"
    assert console.trials_summary(path) == {"n": 0, "by_hypothesis": {}, "best": []}
    t = trials.start("H-001", {"a": 1}, "hash", path=path)
    trials.finish(t, "done", sharpe_net=1.2, dsr=0.97, n_trades=400, path=path)
    trials.start("H-001", {"a": 2}, "hash", path=path)
    s = console.trials_summary(path)
    assert s["n"] == 2 and s["by_hypothesis"] == {"H-001": 2}
    assert s["best"][0]["dsr"] == pytest.approx(0.97) and s["best"][0]["n_trades"] == 400


def test_costs_and_risk_from_config() -> None:
    from quant import settings

    c = {x["venue"]: x for x in console.costs_summary(settings.load_costs())}
    assert c["binance_um"]["taker_rt_bp"] == pytest.approx(13.0)
    assert c["binance_um"]["maker_rt_bp"] == pytest.approx(4.0)
    r = console.risk_limits(settings.load_risk())
    assert r["max_leverage"] <= 3 and r["capital_cap_eur"] <= 5000


def test_risk_simulations_summary_without_curves(tmp_path: Path) -> None:
    rep = {
        "hypothesis_id": "H-006",
        "capital_eur": 1000.0,
        "final_eur": 2168.15,
        "final_sans_risque_eur": 2162.48,
        "perte_max": 0.109,
        "evenements": [{"ts": "2025-04-02T00:00:00+00:00", "event": "retour_paper"}],
        "courbe": {"jour": ["2025-01-01"]},
    }
    (tmp_path / "H-006.json").write_text(json.dumps(rep))
    out = console.risk_simulations(tmp_path)
    assert out[0]["final_eur"] == 2168.15 and "courbe" not in out[0]
    assert console.risk_simulations(tmp_path / "absent") == []
