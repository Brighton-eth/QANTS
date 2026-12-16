from __future__ import annotations

from datetime import date

import pandas as pd

from quant.data import update
from tests.conftest import make_bars


def test_missing_days_after_complete_day() -> None:
    last = pd.Timestamp("2026-11-30 23:59", tz="UTC")
    assert update.missing_days(last, date(2026, 12, 3)) == [date(2026, 12, 1), date(2026, 12, 2)]


def test_missing_days_redoes_incomplete_day() -> None:
    last = pd.Timestamp("2026-12-01 12:00", tz="UTC")
    assert update.missing_days(last, date(2026, 12, 2)) == [date(2026, 12, 1)]


def test_up_to_date_is_noop() -> None:
    last = pd.Timestamp("2026-12-15 23:59", tz="UTC")
    assert update.missing_days(last, date(2026, 12, 16)) == []


def _fetcher(published_until: date):  # type: ignore[no-untyped-def]
    calls: list[date] = []

    def fetch(d: date) -> pd.DataFrame | None:
        calls.append(d)
        return make_bars(str(d), 1440, seed=d.toordinal()) if d <= published_until else None

    return fetch, calls


def test_update_adds_previous_day_and_is_idempotent() -> None:
    """FR-ING-05 : la commande ajoute le jour précédent ; relancer ne change rien."""
    base = make_bars("2026-12-01", 2 * 1440)
    fetch, calls = _fetcher(date(2026, 12, 3))
    df, added, missing = update.update_series(base, date(2026, 12, 4), fetch)
    assert added == [date(2026, 12, 3)] and missing == []
    assert len(df) == 3 * 1440 and df["ts"].is_unique and df["ts"].is_monotonic_increasing
    again, added2, _ = update.update_series(df, date(2026, 12, 4), fetch)
    assert added2 == [] and again.equals(df) and calls == [date(2026, 12, 3)]


def test_update_stops_at_first_unpublished_day() -> None:
    base = make_bars("2026-12-01", 1440)
    fetch, _ = _fetcher(date(2026, 12, 2))
    df, added, missing = update.update_series(base, date(2026, 12, 5), fetch)
    assert added == [date(2026, 12, 2)] and missing == [date(2026, 12, 3)]
    assert df["ts"].iloc[-1] == pd.Timestamp("2026-12-02 23:59", tz="UTC")


def test_append_keeps_stored_values_on_overlap() -> None:
    base = make_bars("2026-12-01", 100)
    other = make_bars("2026-12-01", 200, seed=9)
    out = update.append_bars(base, [other])
    assert len(out) == 200 and out.iloc[:100].equals(base)
