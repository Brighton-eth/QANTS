"""FR-LAB-03 : trajectoires synthétiques connues."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.labels import triple_barrier, vol_scaled_return


def _series(values: list[float] | np.ndarray) -> pd.Series:
    idx = pd.date_range("2024-01-01", periods=len(values), freq="1min", tz="UTC")
    return pd.Series(np.asarray(values, dtype=float), index=idx)


SIG = 0.01  # 1 % par minute ; h = 4 -> barrière à ±2·0,01·2 = ±4 % (log)


def test_up_first() -> None:
    close = _series(100 * np.exp([0, 0.01, 0.03, 0.05, 0.0, 0.0, 0, 0]))
    out = triple_barrier(close, _series([SIG] * 8), h=4)
    assert out["label"].iloc[0] == 1
    assert out["t1"].iloc[0] == close.index[3]
    assert out["ret"].iloc[0] == pytest.approx(0.05)


def test_down_first_even_if_up_later() -> None:
    close = _series(100 * np.exp([0, -0.05, 0.10, 0, 0, 0, 0, 0]))
    out = triple_barrier(close, _series([SIG] * 8), h=4)
    assert out["label"].iloc[0] == -1 and out["t1"].iloc[0] == close.index[1]


def test_vertical_barrier() -> None:
    close = _series(100 * np.exp([0, 0.01, -0.01, 0.02, 0.03, 0.5, 0, 0]))
    out = triple_barrier(close, _series([SIG] * 8), h=4)
    assert out["label"].iloc[0] == 0
    assert out["t1"].iloc[0] == close.index[4]  # t + h
    assert out["ret"].iloc[0] == pytest.approx(0.03)


def test_asymmetric_barriers() -> None:
    close = _series(100 * np.exp([0, 0.025, 0, 0, 0, 0]))
    out = triple_barrier(close, _series([SIG] * 6), h=4, k_up=1.0, k_down=2.0)
    assert out["label"].iloc[0] == 1


def test_tail_and_missing_sigma_are_nan() -> None:
    close = _series(np.linspace(100, 101, 10))
    sig = _series([np.nan] + [SIG] * 9)
    out = triple_barrier(close, sig, h=4)
    assert np.isnan(out["label"].iloc[0])
    assert out["label"].iloc[-4:].isna().all() and out["t1"].iloc[-4:].isna().all()
    assert out["label"].iloc[1:6].notna().all()


def test_chunking_matches_single_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(0)
    close = _series(100 * np.exp(np.cumsum(rng.normal(0, 1e-3, 3000))))
    sig = _series([1e-3] * 3000)
    full = triple_barrier(close, sig, h=30)
    from quant.labels import barriers

    monkeypatch.setattr(barriers, "CHUNK", 7)
    pd.testing.assert_frame_equal(triple_barrier(close, sig, h=30), full)


def test_mirror_path_flips_labels() -> None:
    """Symétrie : la trajectoire miroir (−log prix) donne exactement les étiquettes opposées."""
    rng = np.random.default_rng(1)
    logp = np.cumsum(rng.normal(0, 1e-3, 20_000))
    sig = _series([1e-3] * 20_000)
    a = triple_barrier(_series(100 * np.exp(logp)), sig, h=60, k_up=1.0, k_down=1.0)
    b = triple_barrier(_series(100 * np.exp(-logp)), sig, h=60, k_up=1.0, k_down=1.0)
    pd.testing.assert_series_equal(a["label"], -b["label"] + 0.0)
    assert a["t1"].equals(b["t1"])
    assert set(a["label"].dropna().unique()) == {-1.0, 0.0, 1.0}


def test_vol_scaled_return() -> None:
    close = _series(100 * np.exp([0, 0.01, 0.02, 0.04]))
    y = vol_scaled_return(close, _series([0.01] * 4), h=2)
    assert y.iloc[0] == pytest.approx(0.02 / (0.01 * np.sqrt(2)))
    assert y.iloc[-2:].isna().all()
