"""Raster overlay and zonal statistics.

Implements Ξ^(ℓ)_{am} — zonal statistics of raster layer m over
administrative polygon G^(ℓ)_a (mean or sum; user-configurable).

Data sources (official-first):
    - JPS/DID rainfall, water-level rasters  (request-based official)
    - MYSA – DOA MakGeoPadi paddy monitoring  (request-based official)
    - Remote-sensing proxies (e.g. CHIRPS, SRTM) (reproducible proxy)

No temporal dimension.
"""

from __future__ import annotations

from typing import List, Literal, Optional

import numpy as np

try:
    import rasterio
    from rasterio.mask import mask as rio_mask
except ImportError:  # pragma: no cover
    rasterio = None  # type: ignore[assignment]
    rio_mask = None

try:
    import geopandas as gpd
    from shapely.geometry import mapping
except ImportError:  # pragma: no cover
    gpd = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Zonal statistics  Ξ^(ℓ)_{am}
# ---------------------------------------------------------------------------

def zonal_statistics(
    gdf: "gpd.GeoDataFrame",
    raster_path: str,
    stat: Literal["mean", "sum"] = "mean",
    band: int = 1,
    nodata: Optional[float] = None,
) -> np.ndarray:
    """Compute zonal statistics for each polygon over a raster.

    Ξ^(ℓ)_{am} = stat(raster values within G^(ℓ)_a)

    Parameters
    ----------
    gdf : GeoDataFrame
        Administrative-unit polygons.
    raster_path : str
        File path to a raster dataset (GeoTIFF, etc.).
    stat : {"mean", "sum"}
        Aggregation function applied per zone.
    band : int
        Raster band to read.
    nodata : float, optional
        Value to treat as no-data.  If None, read from raster metadata.

    Returns
    -------
    Xi : ndarray, shape (n,)
    """
    if rasterio is None or rio_mask is None:
        raise ImportError("rasterio is required for zonal statistics")
    if gpd is None:
        raise ImportError("geopandas is required for zonal statistics")

    n = len(gdf)
    Xi = np.full(n, np.nan, dtype=np.float64)

    with rasterio.open(raster_path) as src:
        nd = nodata if nodata is not None else src.nodata
        # Reproject GDF to raster CRS if needed
        gdf_reproj = gdf.to_crs(src.crs) if gdf.crs != src.crs else gdf

        for i, (_, row) in enumerate(gdf_reproj.iterrows()):
            geom = row.geometry
            try:
                out_image, _ = rio_mask(
                    src,
                    [mapping(geom)],
                    crop=True,
                    filled=True,
                    nodata=nd,
                )
            except Exception:
                continue

            data = out_image[band - 1]
            valid = data[data != nd] if nd is not None else data.ravel()

            if len(valid) == 0:
                continue
            if stat == "mean":
                Xi[i] = float(np.nanmean(valid))
            elif stat == "sum":
                Xi[i] = float(np.nansum(valid))

    return Xi


# ---------------------------------------------------------------------------
# Multi-layer zonal statistics
# ---------------------------------------------------------------------------

def multi_layer_zonal_stats(
    gdf: "gpd.GeoDataFrame",
    raster_paths: List[str],
    stats: Optional[List[Literal["mean", "sum"]]] = None,
) -> np.ndarray:
    """Compute zonal statistics over multiple raster layers.

    Returns
    -------
    Xi : ndarray, shape (n, M)
        Each column m corresponds to raster_paths[m].
    """
    M = len(raster_paths)
    n = len(gdf)
    if stats is None:
        stats = ["mean"] * M
    Xi = np.full((n, M), np.nan, dtype=np.float64)
    for m, (path, st) in enumerate(zip(raster_paths, stats)):
        Xi[:, m] = zonal_statistics(gdf, path, stat=st)
    return Xi
