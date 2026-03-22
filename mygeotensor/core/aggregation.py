"""Multiscale aggregation operators Π^(ℓ→ℓ+1).

Two required forms:
    1. Binary nesting:   Π_{uα} = 1 if u ⊂ α, else 0
    2. Overlap / areal interpolation:  Π_{uα} = |G_u ∩ G_α| / |G_u|

Aggregation of D̃ from finer to coarser scale:
    D̃^(ℓ+1)_{αβs} = Σ_u Σ_v  Π_{uα} · Π_{vβ} · D̃^(ℓ)_{uvs}

No temporal dimension.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import geopandas as gpd
except ImportError:  # pragma: no cover
    gpd = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Binary nesting matrix
# ---------------------------------------------------------------------------

def binary_nesting_matrix(
    fine_codes: List[str],
    coarse_codes: List[str],
    mapping: Dict[str, str],
) -> np.ndarray:
    """Build a binary nesting Π matrix.

    Parameters
    ----------
    fine_codes : list[str]
        Unit codes at the finer scale (length n_fine).
    coarse_codes : list[str]
        Unit codes at the coarser scale (length n_coarse).
    mapping : dict[str, str]
        Maps each fine code → its parent coarse code.

    Returns
    -------
    Pi : ndarray, shape (n_fine, n_coarse)
        Π_{uα} = 1 if mapping[u] == α, else 0.
    """
    n_fine = len(fine_codes)
    n_coarse = len(coarse_codes)
    coarse_idx = {c: i for i, c in enumerate(coarse_codes)}

    Pi = np.zeros((n_fine, n_coarse), dtype=np.float64)
    for i, fc in enumerate(fine_codes):
        parent = mapping.get(fc)
        if parent is not None and parent in coarse_idx:
            Pi[i, coarse_idx[parent]] = 1.0
    return Pi


# ---------------------------------------------------------------------------
# Areal-interpolation matrix
# ---------------------------------------------------------------------------

def areal_interpolation_matrix(
    fine_gdf: "gpd.GeoDataFrame",
    coarse_gdf: "gpd.GeoDataFrame",
    fine_id_col: str = "code",
    coarse_id_col: str = "code",
) -> np.ndarray:
    """Build an areal-interpolation Π matrix.

    Π_{uα} = |G_u ∩ G_α| / |G_u|

    Parameters
    ----------
    fine_gdf : GeoDataFrame
        Finer-scale units with geometry column.
    coarse_gdf : GeoDataFrame
        Coarser-scale units with geometry column.
    fine_id_col, coarse_id_col : str
        Column names for unit identifiers.

    Returns
    -------
    Pi : ndarray, shape (n_fine, n_coarse)
    """
    if gpd is None:
        raise ImportError("geopandas is required for areal interpolation")

    n_fine = len(fine_gdf)
    n_coarse = len(coarse_gdf)
    Pi = np.zeros((n_fine, n_coarse), dtype=np.float64)

    for i, (_, row_u) in enumerate(fine_gdf.iterrows()):
        geom_u = row_u.geometry
        area_u = geom_u.area
        if area_u <= 0:
            continue
        for j, (_, row_a) in enumerate(coarse_gdf.iterrows()):
            intersection = geom_u.intersection(row_a.geometry)
            Pi[i, j] = intersection.area / area_u

    return Pi


# ---------------------------------------------------------------------------
# Validate Π
# ---------------------------------------------------------------------------

def validate_pi(Pi: np.ndarray, tol: float = 1e-6) -> bool:
    """Check that each fine unit's row sums to ≤ 1 and entries ≥ 0."""
    if (Pi < -tol).any():
        return False
    if (Pi.sum(axis=1) > 1.0 + tol).any():
        return False
    return True


# ---------------------------------------------------------------------------
# Aggregate D̃ across scales
# ---------------------------------------------------------------------------

def aggregate_dependence(
    D_tilde_fine: np.ndarray,
    Pi: np.ndarray,
) -> np.ndarray:
    """Aggregate GIS-regularised dependence from scale ℓ to ℓ+1.

    D̃^(ℓ+1)_{αβs} = Σ_u Σ_v  Π_{uα} · Π_{vβ} · D̃^(ℓ)_{uvs}

    Parameters
    ----------
    D_tilde_fine : ndarray, shape (n_fine, n_fine, S)
        Dependence at the finer scale.
    Pi : ndarray, shape (n_fine, n_coarse)
        Aggregation operator.

    Returns
    -------
    D_tilde_coarse : ndarray, shape (n_coarse, n_coarse, S)
    """
    # For each sector slice: D_coarse[:,:,s] = Π^T · D_fine[:,:,s] · Π
    n_fine, _, S = D_tilde_fine.shape
    n_coarse = Pi.shape[1]
    D_coarse = np.zeros((n_coarse, n_coarse, S), dtype=np.float64)

    for s in range(S):
        D_coarse[:, :, s] = Pi.T @ D_tilde_fine[:, :, s] @ Pi

    return D_coarse
