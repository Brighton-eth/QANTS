import pytest

from quant.lab.final import FinalBlockLocked
from quant.reports import xs_final


def test_months_start_with_partial_block_month() -> None:
    ms = xs_final.months()
    start, _ = xs_final.bounds(ms[0])
    assert start == xs_final.final_block_start() and ms[-1] == "2026-11"


def test_months_read_in_order_only() -> None:
    ms = xs_final.months()
    xs_final.check_order(ms[0], set())
    with pytest.raises(FinalBlockLocked):
        xs_final.check_order(ms[2], {ms[0]})
    xs_final.check_order(ms[2], {ms[0], ms[1]})
    with pytest.raises(FinalBlockLocked):
        xs_final.check_order("2027-01", set(ms))


def test_unlock_requires_confirm() -> None:
    with pytest.raises(FinalBlockLocked):
        xs_final.run_month(xs_final.months()[0], confirm=False)


def test_variant_judged_only_from_its_first_month() -> None:
    first = xs_final.VARIANTS["funding"]["premier_mois"]
    ms = xs_final.months(first)
    assert ms[0] == first and "2026-02" not in ms
    xs_final.check_order(first, set(), first)
    with pytest.raises(FinalBlockLocked):
        xs_final.check_order("2026-02", set(), first)  # mois déjà vu : jamais un mois de jugement


def test_unknown_variant_refused() -> None:
    with pytest.raises(ValueError):
        xs_final.design("inconnue")
