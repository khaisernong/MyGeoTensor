"""Weighting modes for indicator and sector weights.

Modes:
    - equal      : uniform weights (1/K for K items)
    - expert     : user-supplied weight vector
    - calibrated : UNSPECIFIED — to be fitted from data; placeholder provided

Constraints enforced:
    - All weights ≥ 0
    - Each weight row sums to 1

No temporal dimension.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from config.sectors import NUM_SECTORS, SECTOR_LABELS


# ---------------------------------------------------------------------------
# Indicator weights α_{sq}
# ---------------------------------------------------------------------------

def equal_indicator_weights(n_indicators_per_sector: Dict[str, int]) -> Dict[str, np.ndarray]:
    """Return equal weights for each sector's indicators.

    Parameters
    ----------
    n_indicators_per_sector : dict
        sector label → number of indicators Q_s.

    Returns
    -------
    alpha : dict
        sector label → ndarray of shape (Q_s,), summing to 1.
    """
    return {
        s: np.ones(q) / q if q > 0 else np.array([1.0])
        for s, q in n_indicators_per_sector.items()
    }


def expert_indicator_weights(alpha_dict: Dict[str, List[float]]) -> Dict[str, np.ndarray]:
    """Validate and return expert-specified indicator weights.

    Parameters
    ----------
    alpha_dict : dict
        sector label → list of weights (must sum to 1, all ≥ 0).
    """
    out = {}
    for s, weights in alpha_dict.items():
        w = np.asarray(weights, dtype=np.float64)
        if (w < 0).any():
            raise ValueError(f"Negative weight in sector '{s}'")
        if not np.isclose(w.sum(), 1.0):
            raise ValueError(f"Weights for sector '{s}' must sum to 1, got {w.sum()}")
        out[s] = w
    return out


def calibrated_indicator_weights(
    X_norm: np.ndarray,
    D_observed: Optional[np.ndarray] = None,
) -> np.ndarray:
    """UNSPECIFIED — placeholder for data-driven weight calibration.

    Approach description (to be implemented):
        Given observed dependence D_observed and normalised indicators X_norm,
        solve for α that minimises ‖E(α, X) − D_observed‖² subject to
        α ≥ 0 and Σ_q α_{sq} = 1 per sector (constrained least-squares).

    Currently returns equal weights as a safe placeholder.
    """
    S, Q = X_norm.shape[2], X_norm.shape[3]
    return np.ones((S, Q)) / Q


# ---------------------------------------------------------------------------
# Sector weights w^(ℓ)_{as}
# ---------------------------------------------------------------------------

def equal_sector_weights(n_units: int) -> np.ndarray:
    """Return equal sector weights for all units.

    Returns
    -------
    w : ndarray, shape (n_units, S), each row sums to 1.
    """
    return np.ones((n_units, NUM_SECTORS)) / NUM_SECTORS


def expert_sector_weights(w_dict: Dict[str, float], n_units: int) -> np.ndarray:
    """Build sector-weight matrix from expert specification.

    Parameters
    ----------
    w_dict : dict
        sector label → weight (same for all units).
    n_units : int
    """
    w_vec = np.array([w_dict.get(s, 0.0) for s in SECTOR_LABELS])
    if (w_vec < 0).any():
        raise ValueError("Sector weights must be ≥ 0")
    if not np.isclose(w_vec.sum(), 1.0):
        raise ValueError(f"Sector weights must sum to 1, got {w_vec.sum()}")
    return np.broadcast_to(w_vec[np.newaxis, :], (n_units, NUM_SECTORS)).copy()


def build_alpha_matrix(
    alpha_dict: Dict[str, np.ndarray],
    sectors: List[str],
    Q_max: int,
) -> np.ndarray:
    """Convert per-sector weight dict to a (S, Q_max) matrix.

    Zero-pads sectors with fewer than Q_max indicators.
    """
    S = len(sectors)
    alpha = np.zeros((S, Q_max), dtype=np.float64)
    for si, s in enumerate(sectors):
        w = alpha_dict.get(s, np.array([1.0]))
        alpha[si, : len(w)] = w
        # Re-normalise row if zero-padded
        row_sum = alpha[si].sum()
        if row_sum > 0:
            alpha[si] /= row_sum
    return alpha
