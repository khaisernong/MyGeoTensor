"""Transport-network graph and shortest-path costs.

Implements d_net^(ℓ)_{ab} via a NetworkX graph for road/rail/sea-lane
connectivity.

Data sources (official-first):
    - MOT road/rail network  (request-based official)
    - OSM road network        (reproducible proxy)
    - Marine Department lanes (request-based official)

No temporal dimension.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import networkx as nx
except ImportError:  # pragma: no cover
    nx = None  # type: ignore[assignment]

try:
    import geopandas as gpd
except ImportError:  # pragma: no cover
    gpd = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Build transport graph
# ---------------------------------------------------------------------------

def build_transport_graph(
    edges_gdf: "gpd.GeoDataFrame",
    from_col: str = "from_node",
    to_col: str = "to_node",
    weight_col: str = "cost_km",
) -> "nx.Graph":
    """Build a weighted undirected transport graph from an edge GeoDataFrame.

    Parameters
    ----------
    edges_gdf : GeoDataFrame
        Each row is a transport link with columns for origin node,
        destination node, and cost (e.g. distance in km).
    from_col, to_col : str
        Column names for edge endpoints.
    weight_col : str
        Column name for edge weight (travel cost).

    Returns
    -------
    G : nx.Graph
    """
    if nx is None:
        raise ImportError("networkx is required")

    G = nx.Graph()
    for _, row in edges_gdf.iterrows():
        G.add_edge(
            row[from_col],
            row[to_col],
            weight=float(row[weight_col]),
        )
    return G


# ---------------------------------------------------------------------------
# Shortest-path cost matrix
# ---------------------------------------------------------------------------

def shortest_path_cost_matrix(
    G: "nx.Graph",
    unit_to_node: Dict[str, str],
    unit_codes: List[str],
) -> np.ndarray:
    """Compute pairwise shortest-path network cost between spatial units.

    Parameters
    ----------
    G : nx.Graph
        Weighted transport graph.
    unit_to_node : dict
        Maps each spatial-unit code to its nearest graph node id.
    unit_codes : list[str]
        Ordered list of unit codes (determines row/col order).

    Returns
    -------
    d_net : ndarray, shape (n, n)
        Shortest-path cost.  np.inf for disconnected pairs.
    """
    if nx is None:
        raise ImportError("networkx is required")

    n = len(unit_codes)
    d_net = np.full((n, n), np.inf, dtype=np.float64)

    # Pre-compute all-pairs shortest paths (Dijkstra)
    all_sp = dict(nx.all_pairs_dijkstra_path_length(G, weight="weight"))

    for i, ci in enumerate(unit_codes):
        node_i = unit_to_node.get(ci)
        if node_i is None or node_i not in all_sp:
            continue
        sp_from_i = all_sp[node_i]
        for j, cj in enumerate(unit_codes):
            node_j = unit_to_node.get(cj)
            if node_j is None:
                continue
            if node_j in sp_from_i:
                d_net[i, j] = sp_from_i[node_j]

    np.fill_diagonal(d_net, 0.0)
    return d_net


# ---------------------------------------------------------------------------
# Snap units to nearest graph node
# ---------------------------------------------------------------------------

def snap_units_to_graph(
    unit_centroids: np.ndarray,
    unit_codes: List[str],
    G: "nx.Graph",
    node_coords: Dict[str, Tuple[float, float]],
) -> Dict[str, str]:
    """Map each spatial unit to the nearest node in the transport graph.

    Parameters
    ----------
    unit_centroids : ndarray, shape (n, 2)
    unit_codes : list[str]
    G : nx.Graph
    node_coords : dict
        Maps node id → (x, y).

    Returns
    -------
    unit_to_node : dict
        Maps unit code → nearest node id.
    """
    node_ids = list(node_coords.keys())
    node_xy = np.array([node_coords[nid] for nid in node_ids])

    mapping: Dict[str, str] = {}
    for i, code in enumerate(unit_codes):
        cx, cy = unit_centroids[i]
        dists = np.sqrt((node_xy[:, 0] - cx) ** 2 + (node_xy[:, 1] - cy) ** 2)
        mapping[code] = node_ids[int(np.argmin(dists))]
    return mapping
