"""Visualisation utilities.

Implements:
    - Heatmaps (M matrix)
    - Directed graph (top-k edges of M)
    - Sector-slice choropleth (D̃[:,:,s])
    - Choropleth map of V / P indices

No temporal dimension.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

try:
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
except ImportError:  # pragma: no cover
    plt = None  # type: ignore[assignment]

try:
    import geopandas as gpd
except ImportError:  # pragma: no cover
    gpd = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Heatmap of M
# ---------------------------------------------------------------------------

def plot_heatmap(
    M: np.ndarray,
    labels: Optional[List[str]] = None,
    title: str = "Directed Dependence Matrix M",
    cmap: str = "YlOrRd",
    ax: Optional["plt.Axes"] = None,
    figsize: Tuple[int, int] = (10, 8),
) -> "plt.Figure":
    """Plot the sector-collapsed dependence matrix as a heatmap.

    Parameters
    ----------
    M : ndarray, shape (n, n)
    labels : list[str], optional
        Unit labels for axes.
    title : str
    cmap : str
    ax : matplotlib Axes, optional
    figsize : tuple

    Returns
    -------
    fig : matplotlib Figure
    """
    if plt is None:
        raise ImportError("matplotlib is required for plotting")

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    im = ax.imshow(M, cmap=cmap, aspect="auto", interpolation="nearest")
    fig.colorbar(im, ax=ax, label="M_{ab}")
    ax.set_title(title)
    if labels:
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90, fontsize=8)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Provider b")
    ax.set_ylabel("Dependent a")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Directed graph (top-k edges)
# ---------------------------------------------------------------------------

def plot_directed_graph(
    M: np.ndarray,
    labels: List[str],
    top_k: int = 20,
    title: str = "Top-k Dependence Edges",
    figsize: Tuple[int, int] = (10, 10),
) -> "plt.Figure":
    """Draw a directed graph of the top-k strongest dependence edges.

    Parameters
    ----------
    M : ndarray, shape (n, n)
    labels : list[str]
    top_k : int
    """
    if plt is None:
        raise ImportError("matplotlib is required")
    try:
        import networkx as nx
    except ImportError:
        raise ImportError("networkx is required")

    n = M.shape[0]
    # Flatten and pick top-k
    flat = []
    for i in range(n):
        for j in range(n):
            if i != j:
                flat.append((i, j, M[i, j]))
    flat.sort(key=lambda x: x[2], reverse=True)
    top_edges = flat[:top_k]

    G = nx.DiGraph()
    for lbl in labels:
        G.add_node(lbl)
    for i, j, w in top_edges:
        G.add_edge(labels[i], labels[j], weight=w)

    fig, ax = plt.subplots(figsize=figsize)
    pos = nx.spring_layout(G, seed=42)
    weights = [G[u][v]["weight"] for u, v in G.edges()]
    max_w = max(weights) if weights else 1.0
    widths = [3.0 * w / max_w for w in weights]

    nx.draw_networkx(
        G, pos, ax=ax, arrows=True,
        width=widths, edge_color=weights, edge_cmap=plt.cm.Reds,
        node_size=600, font_size=8,
    )
    ax.set_title(title)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Sector slice heatmap  D̃[:,:,s]
# ---------------------------------------------------------------------------

def plot_sector_slice(
    D_tilde: np.ndarray,
    sector_idx: int,
    sector_name: str,
    labels: Optional[List[str]] = None,
    cmap: str = "Blues",
    figsize: Tuple[int, int] = (9, 7),
) -> "plt.Figure":
    """Heatmap for a single sector slice of D̃."""
    return plot_heatmap(
        D_tilde[:, :, sector_idx],
        labels=labels,
        title=f"GIS-Regularised Dependence — {sector_name}",
        cmap=cmap,
        figsize=figsize,
    )


# ---------------------------------------------------------------------------
# Choropleth map of V / P
# ---------------------------------------------------------------------------

def plot_choropleth(
    gdf: "gpd.GeoDataFrame",
    values: np.ndarray,
    title: str = "Index",
    cmap: str = "OrRd",
    column_name: str = "value",
    figsize: Tuple[int, int] = (12, 8),
) -> "plt.Figure":
    """Plot a choropleth map of a scalar index over administrative units.

    Parameters
    ----------
    gdf : GeoDataFrame
        Must contain geometry.
    values : ndarray, shape (n,)
    title : str
    cmap : str
    """
    if gpd is None or plt is None:
        raise ImportError("geopandas and matplotlib are required")

    gdf = gdf.copy()
    gdf[column_name] = values

    fig, ax = plt.subplots(figsize=figsize)
    gdf.plot(column=column_name, cmap=cmap, legend=True, ax=ax, edgecolor="black", linewidth=0.5)
    ax.set_title(title)
    ax.set_axis_off()
    fig.tight_layout()
    return fig
