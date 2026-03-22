#!/usr/bin/env python3
"""Synthetic-data pipeline example for MyGeoTensor.

Creates a minimal multiscale scenario with:
    - 6 ADM3 (mukim) toy polygons
    - 3 ADM2 (district) polygons
    - 1 ADM1 (state) polygon
    - A toy road network graph
    - Random pairwise indicators (7 sectors × 3 indicators)

Produces:
    D̃ (GIS-regularised dependence), M, V, P, A
    Multiscale aggregation from ADM3 → ADM2
    Heatmap + directed-graph plot

Run from the repo root:
    python -m examples.synthetic_pipeline
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Ensure repo root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import networkx as nx
from shapely.geometry import box

import geopandas as gpd

from config.sectors import SECTOR_LABELS, NUM_SECTORS
from config.defaults import Defaults

from mygeotensor.core.tensors import compute_exposure, compute_dependence
from mygeotensor.core.spatial import (
    distance_kernel,
    network_kernel,
    compute_psi,
    apply_spatial_modulation,
)
from mygeotensor.core.indices import (
    compute_M,
    compute_vulnerability,
    compute_provider_centrality,
    compute_asymmetry,
    compute_bloc_aggregation,
)
from mygeotensor.core.aggregation import (
    binary_nesting_matrix,
    aggregate_dependence,
    validate_pi,
)
from mygeotensor.features.normalization import normalize_tensor
from mygeotensor.viz.plots import plot_heatmap, plot_directed_graph, plot_choropleth


def main() -> None:
    rng = np.random.default_rng(seed=2024)
    defaults = Defaults()

    # ── 1. Synthetic ADM3 geometries (6 mukims in a 3×2 grid) ────────────
    print("=== 1. Building synthetic geometries ===")
    adm3_codes = ["M1", "M2", "M3", "M4", "M5", "M6"]
    adm3_polys = [
        box(0, 0, 100, 100),   # M1
        box(100, 0, 200, 100), # M2
        box(200, 0, 300, 100), # M3
        box(0, 100, 100, 200), # M4
        box(100, 100, 200, 200), # M5
        box(200, 100, 300, 200), # M6
    ]
    gdf_adm3 = gpd.GeoDataFrame(
        {"code": adm3_codes, "name": [f"Mukim {c}" for c in adm3_codes]},
        geometry=adm3_polys,
        crs="EPSG:32648",
    )
    n3 = len(adm3_codes)
    print(f"  ADM3 units: {n3}")

    # ADM2: 3 districts, each containing 2 mukims
    adm2_codes = ["D1", "D2", "D3"]
    adm2_polys = [
        box(0, 0, 100, 200),   # D1 = M1 + M4
        box(100, 0, 200, 200), # D2 = M2 + M5
        box(200, 0, 300, 200), # D3 = M3 + M6
    ]
    gdf_adm2 = gpd.GeoDataFrame(
        {"code": adm2_codes, "name": [f"District {c}" for c in adm2_codes]},
        geometry=adm2_polys,
        crs="EPSG:32648",
    )
    n2 = len(adm2_codes)

    # ADM1: 1 state
    adm1_codes = ["S1"]
    gdf_adm1 = gpd.GeoDataFrame(
        {"code": adm1_codes, "name": ["State S1"]},
        geometry=[box(0, 0, 300, 200)],
        crs="EPSG:32648",
    )

    # ── 2. Toy transport network ──────────────────────────────────────────
    print("=== 2. Building toy transport network ===")
    G_net = nx.Graph()
    # Place a node at each ADM3 centroid
    centroids = {c: (p.centroid.x, p.centroid.y) for c, p in zip(adm3_codes, adm3_polys)}
    for c, (x, y) in centroids.items():
        G_net.add_node(c, x=x, y=y)
    # Connect adjacent mukims
    edges = [("M1", "M2", 110), ("M2", "M3", 110),
             ("M4", "M5", 110), ("M5", "M6", 110),
             ("M1", "M4", 110), ("M2", "M5", 110), ("M3", "M6", 110)]
    for u, v, w in edges:
        G_net.add_edge(u, v, weight=w)

    # Compute network cost matrix
    d_net = np.full((n3, n3), np.inf)
    sp_lengths = dict(nx.all_pairs_dijkstra_path_length(G_net, weight="weight"))
    for i, ci in enumerate(adm3_codes):
        for j, cj in enumerate(adm3_codes):
            if cj in sp_lengths.get(ci, {}):
                d_net[i, j] = sp_lengths[ci][cj]
    np.fill_diagonal(d_net, 0.0)
    print(f"  Network cost matrix shape: {d_net.shape}")

    # ── 3. GIS primitives ─────────────────────────────────────────────────
    print("=== 3. Computing GIS primitives ===")
    from mygeotensor.gis.primitives import contiguity_matrix, euclidean_distance_matrix

    W = contiguity_matrix(gdf_adm3, method="queen")
    d_euclid = euclidean_distance_matrix(gdf_adm3)
    print(f"  Contiguity W:\n{W}")
    print(f"  Max Euclidean distance: {d_euclid.max():.1f}")

    # ── 4. Synthetic indicators + normalise ───────────────────────────────
    print("=== 4. Building synthetic indicators ===")
    S = NUM_SECTORS
    Q = 3  # indicators per sector
    X_raw = rng.uniform(0, 100, (n3, n3, S, Q))
    X_norm = normalize_tensor(X_raw, default_method="minmax")
    print(f"  X_norm range: [{X_norm.min():.4f}, {X_norm.max():.4f}]")

    # ── 5. Weights ────────────────────────────────────────────────────────
    alpha = np.ones((S, Q)) / Q  # equal indicator weights
    w_sec = np.ones(S) / S       # equal sector weights

    # ── 6. Compute tensors ────────────────────────────────────────────────
    print("=== 5. Computing dependence tensors ===")
    E = compute_exposure(X_norm, alpha)
    C = rng.uniform(0.3, 1.0, (n3, S))      # criticality
    Sub = rng.uniform(0.0, 0.5, (n3, n3, S)) # substitutability
    D = compute_dependence(E, C, Sub)
    print(f"  D range: [{D.min():.4f}, {D.max():.4f}]")

    # Spatial modulation
    K = distance_kernel(d_euclid, defaults.kernel.lambda_distance)
    R = network_kernel(d_net, defaults.kernel.mu_network)
    Psi = compute_psi(
        W, K, R,
        defaults.psi.alpha, defaults.psi.beta, defaults.psi.gamma,
    )
    D_tilde = apply_spatial_modulation(D, Psi)
    print(f"  D̃ range: [{D_tilde.min():.4f}, {D_tilde.max():.4f}]")

    # ── 7. Summary indices ────────────────────────────────────────────────
    print("=== 6. Computing summary indices ===")
    M = compute_M(D_tilde, w_sec)
    V = compute_vulnerability(M)
    P = compute_provider_centrality(M)
    A = compute_asymmetry(M)
    print(f"  V (vulnerability):        {dict(zip(adm3_codes, np.round(V, 4)))}")
    print(f"  P (provider centrality):  {dict(zip(adm3_codes, np.round(P, 4)))}")
    print(f"  A anti-symmetric check:   {np.allclose(A, -A.T)}")

    # Bloc aggregation example: bloc-r = {M1,M2,M3}, bloc-q = {M4,M5,M6}
    r = np.array([1/3, 1/3, 1/3, 0, 0, 0])
    q = np.array([0, 0, 0, 1/3, 1/3, 1/3])
    B = compute_bloc_aggregation(D_tilde, r, q)
    print(f"  Bloc B (top→bottom):      {dict(zip(SECTOR_LABELS, np.round(B, 4)))}")

    # ── 8. Multiscale aggregation ADM3 → ADM2 ────────────────────────────
    print("=== 7. Multiscale aggregation ADM3 → ADM2 ===")
    mapping_3to2 = {"M1": "D1", "M4": "D1", "M2": "D2", "M5": "D2", "M3": "D3", "M6": "D3"}
    Pi = binary_nesting_matrix(adm3_codes, adm2_codes, mapping_3to2)
    assert validate_pi(Pi), "Π validation failed!"
    D_tilde_adm2 = aggregate_dependence(D_tilde, Pi)
    M_adm2 = compute_M(D_tilde_adm2, w_sec)
    V_adm2 = compute_vulnerability(M_adm2)
    print(f"  Π shape: {Pi.shape}")
    print(f"  D̃ ADM2 shape: {D_tilde_adm2.shape}")
    print(f"  V (ADM2): {dict(zip(adm2_codes, np.round(V_adm2, 4)))}")

    # ── 9. Visualisations ─────────────────────────────────────────────────
    print("=== 8. Generating plots ===")
    fig_heat = plot_heatmap(M, labels=adm3_codes, title="M — ADM3 Dependence")
    fig_heat.savefig("examples/output_heatmap_adm3.png", dpi=150)
    print("  Saved: examples/output_heatmap_adm3.png")

    fig_graph = plot_directed_graph(M, labels=adm3_codes, top_k=10,
                                     title="Top-10 Dependence Edges (ADM3)")
    fig_graph.savefig("examples/output_digraph_adm3.png", dpi=150)
    print("  Saved: examples/output_digraph_adm3.png")

    # Choropleth (V on ADM3)
    fig_choro = plot_choropleth(gdf_adm3, V, title="Vulnerability V — ADM3",
                                 cmap="YlOrRd")
    fig_choro.savefig("examples/output_choropleth_V_adm3.png", dpi=150)
    print("  Saved: examples/output_choropleth_V_adm3.png")

    # Sector slice
    from mygeotensor.viz.plots import plot_sector_slice
    fig_sec = plot_sector_slice(D_tilde, 0, SECTOR_LABELS[0], labels=adm3_codes)
    fig_sec.savefig("examples/output_sector_water_adm3.png", dpi=150)
    print("  Saved: examples/output_sector_water_adm3.png")

    print("\n=== Pipeline complete ===")


if __name__ == "__main__":
    main()
