from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd
import pytest

from quant.data import histdata

YEAR = (
    "20220103 000000;1.130000;1.130200;1.129900;1.130100;0\n"
    "20220103 000100;1.130100;1.130300;1.130000;1.130200;0\n"
)
MONTH = (
    "20220103 000100;1.130100;1.130300;1.130000;1.130250;0\n"
    "20220103 000200;1.130250;1.130400;1.130200;1.130300;0\n"
)


def test_parse_shifts_est_to_utc() -> None:
    df = histdata.parse_csv(YEAR.encode())
    assert list(df.columns) == histdata.COLS
    assert df["ts"].iloc[0] == pd.Timestamp("2022-01-03 05:00", tz="UTC")  # UTC−5 fixe
    assert df["close"].iloc[1] == pytest.approx(1.1302)


def test_offset_has_no_daylight_saving() -> None:
    df = histdata.parse_csv("20220701 120000;1;1;1;1;0\n")  # été : toujours +5 h
    assert df["ts"].iloc[0] == pd.Timestamp("2022-07-01 17:00", tz="UTC")


def test_scan_zip_and_csv_merge_overlap(tmp_path: Path) -> None:
    with zipfile.ZipFile(tmp_path / "HISTDATA_COM_ASCII_EURUSD_M12022.zip", "w") as z:
        z.writestr("DAT_ASCII_EURUSD_M1_2022.csv", YEAR)
        z.writestr("DAT_ASCII_EURUSD_M1_2022.txt", "rapport de trous")
    (tmp_path / "sous").mkdir()
    (tmp_path / "sous" / "DAT_ASCII_EURUSD_M1_202201.csv").write_text(MONTH)
    (tmp_path / "notes.txt").write_text("rien")
    found = histdata.scan(tmp_path)
    assert list(found) == ["EURUSD"] and len(found["EURUSD"]) == 2
    df = histdata.bars(found["EURUSD"])
    assert len(df) == 3 and df["ts"].is_monotonic_increasing
    assert df["close"].iloc[1] == pytest.approx(1.13025)  # le fichier mensuel l'emporte
    assert histdata.coverage(df) == ["2022-01"]


def test_empty(tmp_path: Path) -> None:
    assert histdata.scan(tmp_path / "absent") == {}
    assert histdata.bars([]).empty and histdata.coverage(histdata.bars([])) == []
