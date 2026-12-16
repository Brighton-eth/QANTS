"""FR-REG-02 : la probabilité filtrée à t ne dépend pas des données après t."""

from __future__ import annotations

import numpy as np

from quant.regimes import hmm
from tests.causalite.helpers import assert_causal

PARAMS = hmm.HmmParams(
    start=np.array([0.5, 0.3, 0.2]),
    trans=np.array([[0.9, 0.08, 0.02], [0.1, 0.85, 0.05], [0.1, 0.2, 0.7]]),
    mu=np.array([0.0, 0.01, -0.03]),
    sd=np.array([0.15, 0.4, 1.2]),
)


def test_filtered_probabilities_are_causal() -> None:
    r = np.random.default_rng(1).normal(0, 0.5, 600)
    for t in (0, 50, 299, 598):
        assert_causal(lambda x: hmm.filtered(x, PARAMS), r, t)


def test_filtered_rows_sum_to_one() -> None:
    p = hmm.filtered(np.random.default_rng(2).normal(0, 0.5, 200), PARAMS)
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
