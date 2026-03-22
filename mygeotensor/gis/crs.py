"""CRS standardisation utilities.

Default CRS: EPSG:32648 (WGS 84 / UTM zone 48N)
See config.defaults for justification.

No temporal dimension.
"""

from __future__ import annotations

from config.defaults import CRS_JUSTIFICATION, DEFAULT_CRS

try:
    import geopandas as gpd
    from pyproj import CRS
except ImportError:  # pragma: no cover
    gpd = None  # type: ignore[assignment]
    CRS = None  # type: ignore[assignment]


def standardise_crs(
    gdf: "gpd.GeoDataFrame",
    target_crs: str = DEFAULT_CRS,
) -> "gpd.GeoDataFrame":
    """Re-project a GeoDataFrame to the project's standard CRS.

    If the GDF has no CRS, EPSG:4326 (WGS 84) is assumed.
    """
    if gpd is None:
        raise ImportError("geopandas is required")
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    return gdf.to_crs(target_crs)


def describe_crs(crs_str: str = DEFAULT_CRS) -> str:
    """Return a human-readable description of the chosen CRS."""
    if CRS is None:
        return f"{crs_str} — (pyproj not available for description)"
    crs_obj = CRS.from_user_input(crs_str)
    return f"{crs_str} — {crs_obj.name}\n\nJustification: {CRS_JUSTIFICATION}"
