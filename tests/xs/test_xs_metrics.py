import pandas as pd

from quant.data.xs_metrics import hourly


def test_hourly_keeps_last_snapshot_labelled_end_of_hour():
    ts = pd.to_datetime(
        ["2024-01-01 00:00", "2024-01-01 00:55", "2024-01-01 01:00", "2024-01-01 01:05"], utc=True
    )
    m = pd.DataFrame({"ts": ts, "oi": [1.0, 2.0, 3.0, 4.0]})
    h = hourly(m)
    assert h["ts"].tolist() == list(
        pd.to_datetime(["2024-01-01 01:00", "2024-01-01 02:00"], utc=True)
    )
    assert h["oi"].tolist() == [2.0, 4.0]
