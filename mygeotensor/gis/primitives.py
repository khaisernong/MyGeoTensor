"""GIS primitives for each spatial scale ℓ.

Implements:
    - Geometry accessor (G^(ℓ)_a — polygon / multipolygon)
    - Centroid  c^(ℓ)_a
    - Area  |G^(ℓ)_a|
    - Contiguity matrix  W^(ℓ)_{ab}  (queen by default)
    - Euclidean distance  d^(ℓ)_{ab} = ‖c_a − c_b‖
    - Buffered exposures  Λ^(ℓ)_{am}

CRS standardisation is enforced on load.
No temporal dimension.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

try:
    import geopandas as gpd
    from shapely.geometry import MultiPolygon, Polygon
except ImportError:  # pragma: no cover
    gpd = None  # type: ignore[assignment]

from config.defaults import DEFAULT_CRS


# ---------------------------------------------------------------------------
# Load and standardise geometries
# ---------------------------------------------------------------------------

def load_geometries(
    path: str,
    target_crs: str = DEFAULT_CRS,
    code_col: str = "code",
) -> "gpd.GeoDataFrame":
    """Load a vector file and reproject to the target CRS.

    Parameters
    ----------
    path : str
        Path to GeoPackage, Shapefile, GeoJSON, etc.
    target_crs : str
        EPSG string for the target coordinate reference system.
    code_col : str
        Column containing the unit code.

    Returns
    -------
    gdf : GeoDataFrame
        Standardised GeoDataFrame with projected CRS.
    """
    if gpd is None:
        raise ImportError("geopandas is required")
    gdf = gpd.read_file(path)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    gdf = gdf.to_crs(target_crs)
    return gdf


# ---------------------------------------------------------------------------
# Centroid array
# ---------------------------------------------------------------------------

def centroids(gdf: "gpd.GeoDataFrame") -> np.ndarray:
    """Return an (n, 2) array of centroid coordinates [x, y]."""
    pts = gdf.geometry.centroid
    return np.column_stack([pts.x.values, pts.y.values])


# ---------------------------------------------------------------------------
# Area array
# ---------------------------------------------------------------------------

def areas(gdf: "gpd.GeoDataFrame") -> np.ndarray:
    """Return an (n,) array of polygon areas in CRS units²."""
    return gdf.geometry.area.values.astype(np.float64)


# ---------------------------------------------------------------------------
# Contiguity matrix  W  (queen by default)
# ---------------------------------------------------------------------------

def contiguity_matrix(
    gdf: "gpd.GeoDataFrame",
    method: str = "queen",
) -> np.ndarray:
    """Build a binary contiguity matrix.

    Parameters
    ----------
    gdf : GeoDataFrame
    method : {"queen", "rook"}
        Queen includes shared edges *and* vertices; rook only edges.

    Returns
    -------
    W : ndarray, shape (n, n), dtype float64
        W_{ab} = 1 if units *a* and *b* are contiguous (a ≠ b), else 0.
    """
    n = len(gdf)
    W = np.zeros((n, n), dtype=np.float64)
    geoms = gdf.geometry.values

    for i in range(n):
        for j in range(i + 1, n):
            gi, gj = geoms[i], geoms[j]
            if method == "queen":
                touches = gi.touches(gj) or (not gi.intersection(gj).is_empty)
            else:  # rook
                inter = gi.intersection(gj)
                touches = inter.length > 0 if hasattr(inter, "length") else False
            if touches:
                W[i, j] = 1.0
                W[j, i] = 1.0
    return W


# ---------------------------------------------------------------------------
# Euclidean distance matrix
# ---------------------------------------------------------------------------

def euclidean_distance_matrix(gdf: "gpd.GeoDataFrame") -> np.ndarray:
    """Compute pairwise Euclidean distance between centroids.

    Returns
    -------
    d : ndarray, shape (n, n)
        d_{ab} = ‖c_a − c_b‖  in CRS linear units.
    """
    c = centroids(gdf)
    diff = c[:, np.newaxis, :] - c[np.newaxis, :, :]
    return np.sqrt((diff ** 2).sum(axis=-1))


# ---------------------------------------------------------------------------
# Buffered exposure  Λ^(ℓ)_{am}
# ---------------------------------------------------------------------------

def buffered_exposure(
    gdf: "gpd.GeoDataFrame",
    feature_layer: "gpd.GeoDataFrame",
    buffer_radius: float,
) -> np.ndarray:
    """Compute buffered exposure fractions.

    Λ^(ℓ)_{am} = |G_a ∩ buffer_ρ(L_m)| / |G_a|

    Parameters
    ----------
    gdf : GeoDataFrame
        Administrative-unit geometries (n rows).
    feature_layer : GeoDataFrame
        Point/line feature layer L_m to buffer.
    buffer_radius : float
        Buffer radius ρ in CRS units.

    Returns
    -------
    Lambda : ndarray, shape (n,)
    """
    buffered = feature_layer.geometry.buffer(buffer_radius).union_all()
    Lambda = np.zeros(len(gdf), dtype=np.float64)
    for i, (_, row) in enumerate(gdf.iterrows()):
        geom = row.geometry
        area = geom.area
        if area <= 0:
            continue
        Lambda[i] = geom.intersection(buffered).area / area
    return np.clip(Lambda, 0.0, 1.0)
