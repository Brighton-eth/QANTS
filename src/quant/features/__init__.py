"""M3 · Features causales. Importer ce paquet enregistre toute la bibliothèque."""

from quant.features import library as library
from quant.features.registry import REGISTRY, FeatureSpec, compute_all, specs_hash

__all__ = ["REGISTRY", "FeatureSpec", "compute_all", "specs_hash", "library", "DEFAULT_SET"]

DEFAULT_SET: list[FeatureSpec] = [
    FeatureSpec.of("ret", h=1),
    FeatureSpec.of("ret", h=15),
    FeatureSpec.of("ret", h=60),
    FeatureSpec.of("vol_ewma"),
    FeatureSpec.of("ret_z"),
    FeatureSpec.of("vol_z"),
    FeatureSpec.of("hour_fourier"),
    FeatureSpec.of("dow_fourier"),
    FeatureSpec.of("funding"),
    FeatureSpec.of("basis"),
    FeatureSpec.of("lead_ret"),
]
