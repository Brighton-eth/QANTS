"""Test générique de perturbation du futur (NFR-1). Étendu à toutes les features en T-2.2."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def assert_causal(
    fn: Callable[[np.ndarray], np.ndarray], x: np.ndarray, t: int, seed: int = 0
) -> None:
    """La sortie jusqu'à t ne doit pas changer si l'on modifie ou tronque les données après t."""
    base = fn(x)[: t + 1]
    rng = np.random.default_rng(seed)
    perturbed = x.copy()
    perturbed[t + 1 :] = rng.permutation(perturbed[t + 1 :]) * 3
    np.testing.assert_allclose(fn(perturbed)[: t + 1], base, rtol=0, atol=1e-12)
    np.testing.assert_allclose(fn(x[: t + 1]), base, rtol=0, atol=1e-12)
