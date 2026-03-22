"""Default hyperparameters for the dependence framework.

All parameters are configurable.  Where the rationale cannot be
defended without domain-specific calibration data, the entry is
marked UNSPECIFIED and a safe placeholder is used.

No temporal dimension.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from config.sectors import SECTOR_LABELS, NUM_SECTORS


# ---------------------------------------------------------------------------
# Distance-decay kernel parameters
# ---------------------------------------------------------------------------

@dataclass
class KernelDefaults:
    """Parameters for distance-decay kernels K and R."""

    # λ for K^(ℓ)_{ab} = exp(-λ · d_{ab})
    # Default: 0.01 km⁻¹  →  ~63 % decay at 100 km.
    # Plausible range: [0.001, 0.1].
    lambda_distance: float = 0.01

    # μ for R^(ℓ)_{ab} = exp(-μ · d_net_{ab})
    # Default: 0.005 km⁻¹  →  slower decay on network (~63 % at 200 km).
    # Plausible range: [0.001, 0.05].
    mu_network: float = 0.005


# ---------------------------------------------------------------------------
# Spatial modulation weights  Ψ = α·W + β·K + γ·R   (α+β+γ = 1)
# ---------------------------------------------------------------------------

@dataclass
class PsiWeights:
    """Convex weights for the spatial modulation factor Ψ."""

    alpha: float = 0.3   # contiguity weight
    beta: float  = 0.4   # Euclidean kernel weight
    gamma: float = 0.3   # network kernel weight

    def __post_init__(self) -> None:
        total = self.alpha + self.beta + self.gamma
        if not np.isclose(total, 1.0):
            raise ValueError(f"α+β+γ must equal 1, got {total}")
        if self.alpha < 0 or self.beta < 0 or self.gamma < 0:
            raise ValueError("α, β, γ must be ≥ 0")


# ---------------------------------------------------------------------------
# Sector weights  w^(ℓ)_{as}   (equal-weight default)
# ---------------------------------------------------------------------------

def default_sector_weights() -> np.ndarray:
    """Return equal sector weights (1-D, sums to 1)."""
    w = np.ones(NUM_SECTORS, dtype=np.float64) / NUM_SECTORS
    return w


# ---------------------------------------------------------------------------
# Indicator weights  α_{sq}   (equal per sector, placeholder)
# ---------------------------------------------------------------------------

def default_indicator_weights(n_indicators_per_sector: int = 3) -> Dict[str, np.ndarray]:
    """Return equal indicator weights per sector.

    Returns a dict mapping sector label → 1-D weight vector of length
    *n_indicators_per_sector*, summing to 1.

    UNSPECIFIED: exact indicator counts depend on available data layers.
    The placeholder assumes 3 indicators per sector.
    """
    return {
        s: np.ones(n_indicators_per_sector) / n_indicators_per_sector
        for s in SECTOR_LABELS
    }


# ---------------------------------------------------------------------------
# Coordinate Reference System
# ---------------------------------------------------------------------------

# Recommended projected CRS for Peninsular + East Malaysia coverage:
#   EPSG:3375 — GDM2000 / Peninsula RSO  (Peninsular Malaysia)
#   EPSG:3376 — GDM2000 / East Malaysia BRSO (Sabah/Sarawak)
# For all-Malaysia analyses a common CRS is needed.
# We default to EPSG:32648 (WGS 84 / UTM zone 48N) which covers
# most of Peninsular Malaysia. For East-Malaysia-inclusive work,
# consider EPSG:3857 (Web Mercator) only for display, or a custom
# equal-area projection.
#
# UNSPECIFIED: the optimal equal-area CRS for a unified Malaysia
# analysis (spanning ~100°–119° E) requires further evaluation.

DEFAULT_CRS = "EPSG:32648"
CRS_JUSTIFICATION = (
    "EPSG:32648 (WGS 84 / UTM zone 48N) is chosen as a reasonable "
    "default for Peninsular Malaysia. East Malaysia falls in UTM zone 50N "
    "(EPSG:32650). For cross-peninsula analyses, an equal-area azimuthal "
    "projection centred on Malaysia (~4°N, 109°E) is recommended but "
    "is marked UNSPECIFIED pending domain requirements."
)


# ---------------------------------------------------------------------------
# Aggregate defaults
# ---------------------------------------------------------------------------

@dataclass
class Defaults:
    """Top-level container for all default hyperparameters."""

    kernel: KernelDefaults = field(default_factory=KernelDefaults)
    psi: PsiWeights = field(default_factory=PsiWeights)
    crs: str = DEFAULT_CRS
    sector_weights: np.ndarray = field(default_factory=default_sector_weights)
    indicator_weights: Dict[str, np.ndarray] = field(
        default_factory=default_indicator_weights
    )
