"""Core dependence-tensor construction.

Implements the baseline decomposition:
    D^(ℓ)_{abs} = E^(ℓ)_{abs} · C^(ℓ)_{as} · (1 − S^(ℓ)_{abs})

and *exposure* from normalised indicators:
    E^(ℓ)_{abs} = Σ_q  α_{sq} · X^(ℓ)_{absq}

All arrays are ndarray with shape conventions documented per function.
No temporal dimension.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Exposure  E^(ℓ)_{abs}
# ---------------------------------------------------------------------------

def compute_exposure(
    X: np.ndarray,
    alpha: np.ndarray,
) -> np.ndarray:
    """Compute exposure tensor from normalised pairwise indicators.

    Parameters
    ----------
    X : ndarray, shape (n, n, S, Q)
        Normalised pairwise indicator tensor  X^(ℓ)_{absq} ∈ [0, 1].
        n = number of spatial units, S = sectors, Q = indicators per sector.
    alpha : ndarray, shape (S, Q)
        Indicator weights per sector.  Each row sums to 1; all entries ≥ 0.

    Returns
    -------
    E : ndarray, shape (n, n, S)
        Exposure tensor  E^(ℓ)_{abs} = Σ_q α_{sq} · X_{absq}.
    """
    _validate_weights_per_row(alpha, "alpha")
    if X.min() < -1e-12 or X.max() > 1 + 1e-12:
        raise ValueError("X values must be in [0, 1]")
    # einsum: for each (a, b, s) sum over q with weights alpha[s, q]
    E = np.einsum("absq,sq->abs", X, alpha)
    return np.clip(E, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Dependence  D^(ℓ)_{abs}
# ---------------------------------------------------------------------------

def compute_dependence(
    E: np.ndarray,
    C: np.ndarray,
    S: np.ndarray,
) -> np.ndarray:
    """Baseline decomposition of the sectoral dependence tensor.

    D^(ℓ)_{abs} = E_{abs} · C_{as} · (1 − S_{abs})

    Parameters
    ----------
    E : ndarray, shape (n, n, S_sectors)
        Exposure tensor.
    C : ndarray, shape (n, S_sectors)
        Criticality vector per unit and sector. Values in [0, 1].
    S : ndarray, shape (n, n, S_sectors)
        Substitutability tensor. Values in [0, 1].

    Returns
    -------
    D : ndarray, shape (n, n, S_sectors)
        Raw dependence tensor, values in [0, 1].
    """
    n, _, n_sec = E.shape
    # Broadcast C to (n, 1, S) so it aligns with E's (n, n, S)
    C_expanded = C[:, np.newaxis, :]
    D = E * C_expanded * (1.0 - S)
    return np.clip(D, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _validate_weights_per_row(w: np.ndarray, name: str) -> None:
    """Check that each row of *w* sums to 1 and all entries ≥ 0."""
    if w.ndim == 1:
        w = w[np.newaxis, :]
    if (w < -1e-12).any():
        raise ValueError(f"{name} contains negative weights")
    row_sums = w.sum(axis=-1)
    if not np.allclose(row_sums, 1.0, atol=1e-6):
        raise ValueError(
            f"{name} rows must sum to 1; got sums {row_sums}"
        )
