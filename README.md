# MyGeoTensor

**A static, GIS-native, multiscale, multisectoral territorial-dependence framework for Malaysia.**

## Executive Summary

MyGeoTensor quantifies *how much* one administrative unit depends on another across seven critical sectors (water, food, labour, logistics, industrial inputs, market/export access, services/institutions) at six nested spatial scales — from mukim (sub-district) to continent. The framework is purely **static**: no temporal substrate, no time indices, no year/month fields anywhere. All dependence is *directed* ("a depends on b") and *GIS-regularised* through contiguity, distance-decay, and transport-network kernels. Multiscale aggregation operators (Π) allow consistent roll-up from the finest administrative grain to national and regional-bloc levels.

---

## Table of Contents

1. [Assumptions](#assumptions)
2. [Formulas](#formulas)
3. [Spatial Scales](#spatial-scales)
4. [Sectors](#sectors)
5. [Data Sources & Custodians](#data-sources--custodians)
6. [Repository Structure](#repository-structure)
7. [Installation](#installation)
8. [Quick Start](#quick-start)
9. [CRS Choice](#crs-choice)
10. [Normalisation](#normalisation)
11. [Weighting Modes](#weighting-modes)
12. [Default Hyperparameters](#default-hyperparameters)
13. [Data Schemas](#data-schemas)
14. [Mermaid Diagrams](#mermaid-diagrams)
15. [Testing](#testing)
16. [ADM1 Template](#adm1-template)
17. [Reproducibility](#reproducibility)
18. [License](#license)

---

## Assumptions

| # | Assumption | Status |
|---|-----------|--------|
| 1 | No temporal dimension anywhere | **Enforced** |
| 2 | All dependence is directed: "a depends on b" | **Enforced** |
| 3 | Indicator values normalised to [0, 1] before tensor construction | **Enforced** |
| 4 | Convex weight constraints: all weights ≥ 0, rows sum to 1 | **Enforced** |
| 5 | Queen contiguity by default | **Default** (configurable) |
| 6 | CRS: EPSG:32648 (UTM 48N) for Peninsular | **Default** (see [CRS Choice](#crs-choice)) |
| 7 | Regional blocs and continent groupings | **UNSPECIFIED** — placeholders provided |
| 8 | Calibrated weighting approach | **UNSPECIFIED** — safe equal-weight placeholder |

---

## Formulas

### Baseline Decomposition

$$D^{(\ell)}_{abs} = E^{(\ell)}_{abs} \cdot C^{(\ell)}_{as} \cdot (1 - S^{(\ell)}_{abs})$$

### Exposure from Normalised Indicators

$$E^{(\ell)}_{abs} = \sum_q \alpha_{sq} \cdot X^{(\ell)}_{absq}$$

Constraints: $\alpha_{sq} \geq 0$, $\sum_q \alpha_{sq} = 1$.

### GIS-Regularised Dependence

$$\tilde{D}^{(\ell)}_{abs} = D^{(\ell)}_{abs} \cdot \Psi^{(\ell)}_{ab}$$

### Spatial Modulation Factor

$$\Psi^{(\ell)}_{ab} = \alpha \cdot W^{(\ell)}_{ab} + \beta \cdot K^{(\ell)}_{ab} + \gamma \cdot R^{(\ell)}_{ab}$$

Constraints: $\alpha + \beta + \gamma = 1$, all $\geq 0$.

### Distance Kernel

$$K^{(\ell)}_{ab} = \exp(-\lambda \cdot d^{(\ell)}_{ab})$$

### Network Accessibility Kernel

$$R^{(\ell)}_{ab} = \exp(-\mu \cdot d_{\text{net}}^{(\ell)}_{ab})$$

### Sector-Collapsed Matrix

$$M^{(\ell)}_{ab} = \sum_s w^{(\ell)}_{as} \cdot \tilde{D}^{(\ell)}_{abs}$$

### Summary Indices

$$V^{(\ell)}_a = \sum_b M^{(\ell)}_{ab} \quad\text{(vulnerability)}$$

$$P^{(\ell)}_a = \sum_b M^{(\ell)}_{ba} \quad\text{(provider centrality)}$$

$$A^{(\ell)}_{ab} = M^{(\ell)}_{ab} - M^{(\ell)}_{ba} \quad\text{(asymmetry)}$$

### Bloc Aggregation

$$B^{(\ell)}_{rqs} = \sum_a \sum_b r_a \cdot \tilde{D}^{(\ell)}_{abs} \cdot q_b$$

### Multiscale Aggregation

$$\tilde{D}^{(\ell+1)}_{\alpha\beta s} = \sum_u \sum_v \Pi^{(\ell \to \ell+1)}_{u\alpha} \cdot \Pi^{(\ell \to \ell+1)}_{v\beta} \cdot \tilde{D}^{(\ell)}_{uvs}$$

---

## Spatial Scales

| ℓ | Level | Description |
|---|-------|-------------|
| 0 | ADM3 | Mukim / town / pekan / sub-district / precinct-equivalent |
| 1 | ADM2 | Administrative district (daerah) |
| 2 | ADM1 | State or federal territory (16 units) |
| 3 | Country | Malaysia |
| 4 | Bloc | Regional bloc (e.g. ASEAN) — **UNSPECIFIED** |
| 5 | Continent | e.g. Asia — **UNSPECIFIED** |

---

## Sectors

| Label | Description |
|-------|-------------|
| `water` | Freshwater supply, treatment, distribution |
| `food` | Agricultural production, food processing, distribution |
| `labour` | Labour force availability, migration, skills |
| `logistics` | Transport networks, freight, port/airport throughput |
| `industrial_inputs` | Raw materials, intermediate goods, energy inputs |
| `market_export_access` | Market reach, export corridors, trade facilitation |
| `services_institutions` | Financial services, governance, health, education |

---

## Data Sources & Custodians

| Custodian | Domain | Access Class |
|-----------|--------|-------------|
| **DOSM / StatsGeoPortal** | Boundaries, census-linked geostats | public-download |
| **JUPEM** | Authoritative boundaries, MyGeoServe | request-based official |
| **MyGDI / MyGeoportal** | NSDI, metadata sharing | public-download |
| **JPS / DID** | Water, hydrology, Infobanjir | request-based official |
| **PLANMalaysia** | Land-use planning, i-Plan | request-based official |
| **MYSA – DOA MakGeoPadi** | Paddy monitoring | request-based official |
| **MIDA** | Industrial sites, MYSite | request-based official |
| **MOT** | Ports, aviation infrastructure | public-download |
| **CAAM** | Aerodrome/STOLport regulation | request-based official |
| **Marine Department** | Hydrographic services | request-based official |
| **OpenStreetMap** | Road network (proxy) | reproducible proxy |
| **NASA SRTM** | Elevation raster (proxy) | reproducible proxy |
| **CHIRPS** | Rainfall estimates (proxy) | reproducible proxy |

---

## Repository Structure

```
MyGeoTensor/
├── pyproject.toml              # Build config + dependencies
├── README.md                   # This file
├── config/
│   ├── scales.py               # Spatial scale definitions, ADM1 codes
│   ├── sectors.py              # Sector set K
│   └── defaults.py             # Hyperparameters, CRS, weight defaults
├── mygeotensor/
│   ├── core/
│   │   ├── tensors.py          # E, D computation
│   │   ├── spatial.py          # Ψ, K, R kernels; D̃
│   │   ├── indices.py          # M, V, P, A, bloc B
│   │   └── aggregation.py      # Π operators; multiscale aggregation
│   ├── gis/
│   │   ├── primitives.py       # Geometry, contiguity, distance, buffered
│   │   ├── network.py          # Transport graph, shortest-path cost
│   │   ├── raster.py           # Zonal statistics Ξ
│   │   └── crs.py              # CRS standardisation
│   ├── data/
│   │   ├── schema.py           # Table schemas (all 13 tables)
│   │   ├── sources.py          # Source registry + ingestion stubs
│   │   └── adm1_template.csv   # ADM1 16-row template
│   ├── features/
│   │   ├── extraction.py       # Pairwise indicator extraction
│   │   └── normalization.py    # Min-max, inverse, rank normalisation
│   ├── weights/
│   │   └── weighting.py        # Equal, expert, calibrated weights
│   └── viz/
│       └── plots.py            # Heatmap, directed graph, choropleth
├── schemas/
│   ├── sql_examples.sql        # Example DDL for all tables
│   └── parquet_layout.py       # Parquet I/O with scale/sector partitioning
├── tests/
│   └── test_framework.py       # 25+ unit tests
├── examples/
│   └── synthetic_pipeline.py   # Full runnable end-to-end example
└── diagrams/
    └── mermaid_diagrams.md     # 3 Mermaid diagrams
```

---

## Installation

```bash
# Clone the repository
git clone <repo-url> && cd MyGeoTensor

# Install in editable mode with dev dependencies
pip install -e ".[dev]"
```

### Dependencies

- Python ≥ 3.10
- numpy, pandas, geopandas, shapely, pyproj, rasterio, networkx, scipy, matplotlib, pyarrow

---

## Quick Start

```bash
# Run the synthetic pipeline
python -m examples.synthetic_pipeline

# Run tests
pytest tests/ -v
```

The synthetic pipeline creates toy ADM3/ADM2/ADM1 polygons, a toy road network, random indicators, then computes the full tensor stack (E → D → D̃ → M → V/P/A) and saves heatmap + choropleth PNGs to `examples/`.

---

## CRS Choice

**Default:** EPSG:32648 (WGS 84 / UTM zone 48N)

This covers most of Peninsular Malaysia with acceptable metric distortion. East Malaysia (Sabah/Sarawak) falls in UTM zone 50N (EPSG:32650). For a unified all-Malaysia analysis spanning ~100°–119° E, an equal-area azimuthal projection centred on ~4°N, 109°E is recommended but is marked **UNSPECIFIED** pending domain requirements.

All GIS operations reproject to the configured CRS on load.

---

## Normalisation

All pairwise indicators $X^{(\ell)}_{absq}$ are normalised to $[0, 1]$ before entering the exposure formula. Supported methods:

| Method | Formula | Use case |
|--------|---------|----------|
| **min-max** | $(x - x_{\min}) / (x_{\max} - x_{\min})$ | Default; most indicators |
| **inverse** | $1 - \text{minmax}(x)$ | Metrics where lower = more exposed (e.g. distance) |
| **rank** | $\text{rank}(x) / (N - 1)$ | Heavy-tailed distributions |

Constant slices map to 0.

---

## Weighting Modes

### Indicator weights $\alpha_{sq}$

| Mode | Description |
|------|-------------|
| **equal** | $\alpha_{sq} = 1/Q_s$ for all $q$ |
| **expert** | User-supplied vector per sector; validated for Σ = 1, ≥ 0 |
| **calibrated** | **UNSPECIFIED** — constrained least-squares against observed dependence |

### Sector weights $w^{(\ell)}_{as}$

Same three modes. Default: equal ($1/7$ per sector for all units).

### Spatial modulation $\alpha, \beta, \gamma$

Default: $\alpha = 0.3$ (contiguity), $\beta = 0.4$ (distance kernel), $\gamma = 0.3$ (network kernel). Convex: $\alpha + \beta + \gamma = 1$.

---

## Default Hyperparameters

| Parameter | Default | Range | Rationale |
|-----------|---------|-------|-----------|
| $\lambda$ (distance kernel) | 0.01 km⁻¹ | [0.001, 0.1] | ~63% decay at 100 km |
| $\mu$ (network kernel) | 0.005 km⁻¹ | [0.001, 0.05] | ~63% decay at 200 km network distance |
| $\alpha$ (Ψ contiguity) | 0.3 | [0, 1] | Moderate adjacency importance |
| $\beta$ (Ψ distance) | 0.4 | [0, 1] | Slightly higher distance weight |
| $\gamma$ (Ψ network) | 0.3 | [0, 1] | Moderate network weight |
| Sector weights $w$ | 1/7 each | [0, 1] | Equal sectors; **UNSPECIFIED** rationale for unequal |
| Indicator weights $\alpha_{sq}$ | 1/$Q_s$ each | [0, 1] | Equal indicators; **UNSPECIFIED** for expert/calibrated |

All hyperparameters are configurable via `config/defaults.py`.

---

## Data Schemas

13 table schemas are defined in `mygeotensor/data/schema.py`:

| Table | Key columns | Partitioned by |
|-------|------------|----------------|
| `geometries_units` | scale, code | scale |
| `indicators_norm` | scale, unit_a, unit_b, sector, indicator | scale, sector |
| `weights_alpha` | sector, indicator | — |
| `criticality_C` | scale, unit, sector | scale |
| `substitutability_S` | scale, unit_a, unit_b, sector | scale, sector |
| `exposure_E` | scale, unit_a, unit_b, sector | scale, sector |
| `dependence_D` | scale, unit_a, unit_b, sector | scale, sector |
| `psi` | scale, unit_a, unit_b | scale |
| `dependence_D_tilde` | scale, unit_a, unit_b, sector | scale, sector |
| `matrix_M` | scale, unit_a, unit_b | scale |
| `indices_VPA` | scale, unit | scale |
| `aggregation_Pi` | scale_fine, scale_coarse, unit_fine, unit_coarse | scale_fine |

SQL DDL: `schemas/sql_examples.sql`. Parquet layout: `schemas/parquet_layout.py`.

**No temporal partitions.**

---

## Mermaid Diagrams

See `diagrams/mermaid_diagrams.md` for three diagrams:

1. **Multiscale aggregation flow** — ADM3 → ADM2 → ADM1 → Country → Bloc → Continent
2. **Data pipeline flow** — Ingest → Standardise → Features → Normalise → Weights → Tensors → Aggregate → Visualise → Tests
3. **Tensor decomposition detail** — X → E → D → D̃ → M with all components

---

## Testing

```bash
pytest tests/ -v --tb=short
```

Test coverage includes:
- Normalisation bounds $[0, 1]$
- Weight constraints ($\Sigma = 1$, $\geq 0$)
- Π validation (row sums ≤ 1, non-negative)
- Asymmetry anti-symmetry ($A = -A^T$)
- Kernel value ranges
- Shape consistency across all tensors
- Reproducibility (deterministic outputs with fixed seed)
- Config validation (16 ADM1 codes, 7 sectors)

---

## ADM1 Template

Located at `mygeotensor/data/adm1_template.csv` — 16 rows (13 states + 3 federal territories):

| Code | Name | Type |
|------|------|------|
| PLS | Perlis | state |
| KDH | Kedah | state |
| PEN | Pulau Pinang | state |
| PRK | Perak | state |
| KTN | Kelantan | state |
| TRG | Terengganu | state |
| PHG | Pahang | state |
| SGR | Selangor | state |
| NSN | Negeri Sembilan | state |
| MLK | Melaka | state |
| JHR | Johor | state |
| SBH | Sabah | state |
| SWK | Sarawak | state |
| KUL | W.P. Kuala Lumpur | FT |
| LBN | W.P. Labuan | FT |
| PJY | W.P. Putrajaya | FT |

Numeric fields (centroid, area, population) are placeholders (UNSPECIFIED) to be populated from DOSM/StatsGeoPortal.

---

## Reproducibility

1. All random operations in examples/tests use a fixed seed (`np.random.default_rng(seed=...)`)
2. The framework is deterministic: same inputs → identical outputs
3. Data provenance is tracked via `mygeotensor/data/sources.py` with access classes
4. Official Malaysian sources are preferred; reproducible proxies (OSM, CHIRPS, SRTM) are clearly labeled

---

## License

MIT
