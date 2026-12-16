"""FR-LAB-06 : métriques vérifiées contre les exemples publiés et des simulations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.lab import metrics as m


def test_dsr_matches_bailey_lopez_de_prado_2014_example() -> None:
    """Exemple numérique de l'article (section 5) : DSR ≈ 0,9004.

    Sharpe annualisé 2,5 sur 1 250 jours (250 par an), γ3 = −3, γ4 = 10,
    N = 100 essais, variance des Sharpe annualisés 0,5.
    """
    sr = 2.5 / np.sqrt(250)
    v = 0.5 / 250
    sr0 = m.expected_max_sharpe(100, v)
    assert sr0 == pytest.approx(0.1132, abs=5e-4)
    assert m.dsr(sr, 1250, 100, g3=-3, g4=10, sr_variance=v) == pytest.approx(0.9004, abs=2e-3)


def test_psr_is_uniform_under_null() -> None:
    """Sans talent (vrai Sharpe nul), PSR > 0,95 dans environ 5 % des cas."""
    rng = np.random.default_rng(0)
    vals = [m.psr(m.sharpe(rng.normal(0, 1, 500)), 500) for _ in range(4000)]
    assert np.mean(np.array(vals) > 0.95) == pytest.approx(0.05, abs=0.012)


def test_dsr_penalises_many_trials() -> None:
    sr, n = 0.08, 1000
    assert m.dsr(sr, n, 1) > m.dsr(sr, n, 10) > m.dsr(sr, n, 1000)
    assert m.dsr(sr, n, 1) == pytest.approx(m.psr(sr, n))


def test_min_trl_reaches_target() -> None:
    sr = 0.1
    t = m.min_trl(sr)
    assert m.psr(sr, int(np.ceil(t))) >= 0.95 > m.psr(sr, int(np.floor(t)) - 1)
    assert m.min_trl(0.0) == float("inf")


def test_max_drawdown() -> None:
    assert m.max_drawdown(np.array([0.1, -0.5, 0.2])) == pytest.approx(0.5)
    assert m.max_drawdown(np.array([0.01, 0.02])) == 0.0


def test_evaluate_counts_trades() -> None:
    rng = np.random.default_rng(3)
    r = pd.Series(rng.normal(1e-3, 1e-2, 1000))
    pos = pd.Series(np.repeat([0, 1, 1, -1, 0], 200).astype(float))
    rep = m.evaluate(r, 365, n_trials=5, positions=pos)
    assert rep.n_trades == 3 and rep.n_obs == 1000
    assert rep.sharpe_annual == pytest.approx(rep.sharpe * np.sqrt(365))
    assert 0 <= rep.dsr <= rep.psr <= 1
