"""Summary indices derived from the dependence matrix.

Sector-collapsed directed dependence matrix:
    M^(ℓ)_{ab} = Σ_s  w^(ℓ)_{as} · D̃^(ℓ)_{abs}

Point indices:
    V^(ℓ)_a = Σ_b M_{ab}            (vulnerability / out-dependence)
    P^(ℓ)_a = Σ_b M_{ba}            (provider centrality)
    A^(ℓ)_{ab} = M_{ab} − M_{ba}    (asymmetry)

Bloc aggregation:
    B^(ℓ)_{rqs} = Σ_a Σ_b  r_a · D̃_{abs} · q_b

No temporal dimension.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Sector-collapsed matrix  M
# ---------------------------------------------------------------------------

def compute_M(
    D_tilde: np.ndarray,
    w: np.ndarray,
) -> np.ndarray:
    """Sector-collapse D̃ into the directed dependence matrix M.

    M^(ℓ)_{ab} = Σ_s  w_{as} · D̃_{abs}

    Parameters
    ----------
    D_tilde : ndarray, shape (n, n, S)
        GIS-regularised dependence tensor.
    w : ndarray, shape (n, S) or (S,)
        Sector weights.  If 1-D, same weights for every unit.
        Each unit's weights must sum to 1 and be ≥ 0.

    Returns
    -------
    M : ndarray, shape (n, n)
    """
    n = D_tilde.shape[0]
    S = D_tilde.shape[2]

    if w.ndim == 1:
        w = np.broadcast_to(w[np.newaxis, :], (n, S))

    _validate_sector_weights(w)
    # einsum: M_{ab} = sum_s w_{as} D̃_{abs}
    M = np.einsum("as,abs->ab", w, D_tilde)
    return M


# ---------------------------------------------------------------------------
# Vulnerability V,  Provider centrality P,  Asymmetry A
# ---------------------------------------------------------------------------

def compute_vulnerability(M: np.ndarray) -> np.ndarray:
    """V^(ℓ)_a = Σ_b M_{ab}  — how much unit *a* depends on others."""
    return M.sum(axis=1)


def compute_provider_centrality(M: np.ndarray) -> np.ndarray:
    """P^(ℓ)_a = Σ_b M_{ba}  — how much others depend on unit *a*."""
    return M.sum(axis=0)


def compute_asymmetry(M: np.ndarray) -> np.ndarray:
    """A^(ℓ)_{ab} = M_{ab} − M_{ba}."""
    return M - M.T


# ---------------------------------------------------------------------------
# Bloc aggregation  B
# ---------------------------------------------------------------------------

def compute_bloc_aggregation(
    D_tilde: np.ndarray,
    r: np.ndarray,
    q: np.ndarray,
) -> np.ndarray:
    """Aggregate dependence for two blocs defined by weight vectors r, q.

    B^(ℓ)_{rqs} = Σ_a Σ_b  r_a · D̃_{abs} · q_b

    Parameters
    ----------
    D_tilde : ndarray, shape (n, n, S)
    r : ndarray, shape (n,)
        Bloc-r membership weights (sum to 1, ≥ 0).
    q : ndarray, shape (n,)
        Bloc-q membership weights (sum to 1, ≥ 0).

    Returns
    -------
    B : ndarray, shape (S,)
        Scalar dependence per sector between the two blocs.
    """
    if not np.isclose(r.sum(), 1.0):
        raise ValueError("r must sum to 1")
    if not np.isclose(q.sum(), 1.0):
        raise ValueError("q must sum to 1")
    # B_s = r^T · D̃[:,:,s] · q
    B = np.einsum("a,abs,b->s", r, D_tilde, q)
    return B


# ---------------------------------------------------------------------------
# Convenience: all indices at once
# ---------------------------------------------------------------------------

def compute_all_indices(
    D_tilde: np.ndarray,
    w: np.ndarray,
) -> dict:
    """Return M, V, P, A in a single call.

    Returns
    -------
    dict with keys "M", "V", "P", "A".
    """
    M = compute_M(D_tilde, w)
    return {
        "M": M,
        "V": compute_vulnerability(M),
        "P": compute_provider_centrality(M),
        "A": compute_asymmetry(M),
    }


# ---------------------------------------------------------------------------
# Internal
# ---------------------------------------------------------------------------

def _validate_sector_weights(w: np.ndarray) -> None:
    if (w < -1e-12).any():
        raise ValueError("Sector weights must be ≥ 0")
    row_sums = w.sum(axis=-1)
    if not np.allclose(row_sums, 1.0, atol=1e-6):
        raise ValueError(f"Sector weight rows must sum to 1; got {row_sums}")
