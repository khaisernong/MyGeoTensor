"""Normalisation of raw indicators to [0, 1].

All pairwise indicators X^(ℓ)_{absq} must be normalised before
entering the exposure formula.

Supported methods:
    - min-max   : (x − x_min) / (x_max − x_min)
    - inverse   : 1 − min-max  (for "lower is more exposed" indicators)
    - rank      : rank / (N − 1)
    - custom    : user-supplied function

No temporal dimension.
"""

from __future__ import annotations

from typing import Callable, Literal, Optional

import numpy as np


def normalize_minmax(X: np.ndarray) -> np.ndarray:
    """Min-max normalise to [0, 1].  Constant slices → 0."""
    xmin = np.nanmin(X)
    xmax = np.nanmax(X)
    rng = xmax - xmin
    if rng == 0:
        return np.zeros_like(X)
    return (X - xmin) / rng


def normalize_inverse(X: np.ndarray) -> np.ndarray:
    """Inverse min-max: 1 − minmax(X).  For metrics where lower → higher exposure."""
    return 1.0 - normalize_minmax(X)


def normalize_rank(X: np.ndarray) -> np.ndarray:
    """Rank-based normalisation to [0, 1]."""
    flat = X.ravel()
    n = flat.shape[0]
    if n <= 1:
        return np.zeros_like(X)
    order = flat.argsort().argsort().astype(np.float64)
    return (order / (n - 1)).reshape(X.shape)


def normalize_tensor(
    X_raw: np.ndarray,
    methods: Optional[np.ndarray] = None,
    default_method: Literal["minmax", "inverse", "rank"] = "minmax",
) -> np.ndarray:
    """Normalise a full indicator tensor X_raw to [0, 1].

    Parameters
    ----------
    X_raw : ndarray, shape (n, n, S, Q)
    methods : ndarray of str, shape (S, Q), optional
        Per-indicator normalisation method.  If None, *default_method*
        is applied to every slice.
    default_method : str

    Returns
    -------
    X_norm : ndarray, shape (n, n, S, Q), values in [0, 1].
    """
    S, Q = X_raw.shape[2], X_raw.shape[3]
    X_norm = np.zeros_like(X_raw)

    fn_map = {
        "minmax": normalize_minmax,
        "inverse": normalize_inverse,
        "rank": normalize_rank,
    }

    for s in range(S):
        for q in range(Q):
            slc = X_raw[:, :, s, q]
            if methods is not None:
                m = methods[s, q]
            else:
                m = default_method
            fn = fn_map.get(m, normalize_minmax)
            X_norm[:, :, s, q] = fn(slc)

    return np.clip(X_norm, 0.0, 1.0)
