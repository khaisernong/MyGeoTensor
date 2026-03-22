"""Spatial modulation factor Ψ and its components.

Ψ^(ℓ)_{ab} = α · W^(ℓ)_{ab} + β · K^(ℓ)_{ab} + γ · R^(ℓ)_{ab}

where
    W  = contiguity matrix (queen/rook)
    K  = distance kernel  K_{ab} = exp(−λ · d_{ab})
    R  = network kernel   R_{ab} = exp(−μ · d_net_{ab})

GIS-regularised dependence:
    D̃^(ℓ)_{abs} = D^(ℓ)_{abs} · Ψ^(ℓ)_{ab}

No temporal dimension.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Distance kernel  K
# ---------------------------------------------------------------------------

def distance_kernel(
    d: np.ndarray,
    lam: float,
) -> np.ndarray:
    """Compute Euclidean distance–decay kernel.

    K^(ℓ)_{ab} = exp(−λ · d^(ℓ)_{ab})

    Parameters
    ----------
    d : ndarray, shape (n, n)
        Pairwise Euclidean distances (km or projected-CRS units).
    lam : float
        Decay rate λ ≥ 0.

    Returns
    -------
    K : ndarray, shape (n, n)
        Kernel values in (0, 1].
    """
    if lam < 0:
        raise ValueError("λ must be ≥ 0")
    return np.exp(-lam * d)


# ---------------------------------------------------------------------------
# Network accessibility kernel  R
# ---------------------------------------------------------------------------

def network_kernel(
    d_net: np.ndarray,
    mu: float,
) -> np.ndarray:
    """Compute network-distance decay kernel.

    R^(ℓ)_{ab} = exp(−μ · d_net^(ℓ)_{ab})

    Parameters
    ----------
    d_net : ndarray, shape (n, n)
        Shortest-path network cost between units (e.g. km along roads).
        Use np.inf for disconnected pairs.
    mu : float
        Decay rate μ ≥ 0.

    Returns
    -------
    R : ndarray, shape (n, n)
        Kernel values in [0, 1].  Disconnected pairs → 0.
    """
    if mu < 0:
        raise ValueError("μ must be ≥ 0")
    R = np.exp(-mu * d_net)
    # exp(-inf) == 0 by IEEE semantics, but be explicit
    R[np.isinf(d_net)] = 0.0
    return R


# ---------------------------------------------------------------------------
# Spatial modulation factor  Ψ
# ---------------------------------------------------------------------------

def compute_psi(
    W: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    alpha: float = 0.3,
    beta: float = 0.4,
    gamma: float = 0.3,
) -> np.ndarray:
    """Compute the spatial modulation factor Ψ.

    Ψ^(ℓ)_{ab} = α · W_{ab} + β · K_{ab} + γ · R_{ab}

    Parameters
    ----------
    W : ndarray, shape (n, n)
        Binary contiguity matrix (queen or rook).
    K : ndarray, shape (n, n)
        Distance kernel.
    R : ndarray, shape (n, n)
        Network kernel.
    alpha, beta, gamma : float
        Convex weights (α + β + γ = 1, all ≥ 0).

    Returns
    -------
    Psi : ndarray, shape (n, n)
    """
    if not np.isclose(alpha + beta + gamma, 1.0):
        raise ValueError(f"α+β+γ must equal 1, got {alpha+beta+gamma}")
    if alpha < 0 or beta < 0 or gamma < 0:
        raise ValueError("α, β, γ must be ≥ 0")
    return alpha * W + beta * K + gamma * R


# ---------------------------------------------------------------------------
# GIS-regularised dependence  D̃
# ---------------------------------------------------------------------------

def apply_spatial_modulation(
    D: np.ndarray,
    Psi: np.ndarray,
) -> np.ndarray:
    """Compute GIS-regularised dependence.

    D̃^(ℓ)_{abs} = D^(ℓ)_{abs} · Ψ^(ℓ)_{ab}

    Parameters
    ----------
    D : ndarray, shape (n, n, S)
        Raw dependence tensor.
    Psi : ndarray, shape (n, n)
        Spatial modulation factor.

    Returns
    -------
    D_tilde : ndarray, shape (n, n, S)
    """
    return D * Psi[:, :, np.newaxis]
