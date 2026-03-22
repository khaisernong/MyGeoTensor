You are an AI coding assistant (GitHub Copilot). Generate a developer-ready repository that implements a **STATIC, GIS-native, multiscale, multisectoral Malaysia territorial-dependence framework**. **No temporal substrate:** do NOT introduce any time index, “t”, “year”, “month”, “quarter”, “timeline”, or any temporal fields anywhere in code, schemas, or docs.

LANGUAGE: en-US. Prefer Malaysian **primary/official sources** first.

──────────────────────────────────────────────────────────────────────────────
1) SPATIAL SCALES (multiscale substrate)
Define spatial scale index ℓ with named levels:
- ℓ=0: ADM3 = “mukim-equivalent” (mukim / town / pekan / sub-district / precinct-equivalent)
- ℓ=1: ADM2 = administrative district
- ℓ=2: ADM1 = state + federal territory
- ℓ=3: country
- ℓ=4: regional bloc (explicit analytic grouping; must be defined)
- ℓ=5: continent (explicit analytic grouping; must be defined)

Define unit sets U^(ℓ). For Malaysia ADM1 include 13 states + 3 federal territories.

Malaysia ADM1 abbreviations (MUST hardcode exactly):
PLS,KDH,PEN,PRK,KTN,TRG,PHG,SGR,NSN,MLK,JHR,SBH,SWK,KUL,LBN,PJY

(Use full names in documentation and the ADM1 table template.)

──────────────────────────────────────────────────────────────────────────────
2) SECTOR SET (multisector substrate)
Define sector set K (MUST hardcode exactly these labels):
{ water, food, labour, logistics, industrial inputs, market/export access, services/institutions }

(If any extra sectors are desired: mark as UNSPECIFIED.)

──────────────────────────────────────────────────────────────────────────────
3) CORE STATIC OBJECTS + FORMULAS (no temporal index)
All dependence is directed: “a depends on b”.

Same-scale sectoral dependence tensor at scale ℓ:
D^(ℓ)_{a b s} ∈ [0,1]

Baseline decomposition (MUST implement):
D^(ℓ)_{a b s} = E^(ℓ)_{a b s} * C^(ℓ)_{a s} * (1 - S^(ℓ)_{a b s})

Exposure built from normalized indicators (MUST implement):
E^(ℓ)_{a b s} = Σ_q α_{s q} * X^(ℓ)_{a b s q}
Constraints: α_{s q} ≥ 0 and Σ_q α_{s q} = 1
X^(ℓ)_{a b s q} must be normalized to [0,1] (pairwise indicators).

GIS-regularized dependence (MUST implement):
D̃^(ℓ)_{a b s} = D^(ℓ)_{a b s} * Ψ^(ℓ)_{a b}

Spatial modulation factor (MUST implement):
Ψ^(ℓ)_{a b} = α * W^(ℓ)_{a b} + β * K^(ℓ)_{a b} + γ * R^(ℓ)_{a b}
Constraints: α,β,γ ≥ 0 and α+β+γ = 1

Distance kernel (MUST implement):
K^(ℓ)_{a b} = exp( -λ * d^(ℓ)_{a b} )

Network accessibility kernel (MUST implement):
R^(ℓ)_{a b} = exp( -μ * d_net^(ℓ)_{a b} )
d_net is shortest-path network cost between units on a transport graph.

Sector-collapsed directed dependence matrix (MUST implement):
M^(ℓ)_{a b} = Σ_s w^(ℓ)_{a s} * D̃^(ℓ)_{a b s}
Constraints: w^(ℓ)_{a s} ≥ 0 and Σ_s w^(ℓ)_{a s} = 1

Summary indices (MUST implement):
V^(ℓ)_a = Σ_b M^(ℓ)_{a b}          (vulnerability / dependence)
P^(ℓ)_a = Σ_b M^(ℓ)_{b a}          (provider centrality)
A^(ℓ)_{a b} = M^(ℓ)_{a b} - M^(ℓ)_{b a}   (asymmetry)

Bloc aggregation at scale ℓ (MUST implement):
Given bloc weight vectors r, q over U^(ℓ) with Σ_a r_a = 1 and Σ_b q_b = 1:
B^(ℓ)_{r q s} = Σ_a Σ_b r_a * D̃^(ℓ)_{a b s} * q_b

──────────────────────────────────────────────────────────────────────────────
4) MULTISCALE AGGREGATION OPERATORS (GIS-consistent)
Define aggregation operator Π^(ℓ→ℓ+1) mapping finer units u∈U^(ℓ) to coarser α∈U^(ℓ+1).

Two required forms:
- Binary nesting: Π_{uα}=1 if u is contained in α, else 0
- Overlap/areal interpolation: Π_{uα}=|G_u ∩ G_α| / |G_u|

Use Π to aggregate dependence from finer to coarser scales (MUST implement):
D̃^(ℓ+1)_{α β s} = Σ_u Σ_v Π^(ℓ→ℓ+1)_{uα} * Π^(ℓ→ℓ+1)_{vβ} * D̃^(ℓ)_{u v s}

(If exact national definitions for blocs/continents are not provided, mark as UNSPECIFIED and create placeholders.)

──────────────────────────────────────────────────────────────────────────────
5) REQUIRED GIS PRIMITIVES + FEATURE OPERATIONS
Implement these GIS primitives at each scale ℓ:
- Geometry for each unit: G^(ℓ)_a (polygon or multipolygon)
- Centroid: c^(ℓ)_a
- Area: |G^(ℓ)_a|
- Contiguity matrix: W^(ℓ)_{a b} (queen or rook; specify which; default queen unless UNSPECIFIED)
- Euclidean distance: d^(ℓ)_{a b} = ||c_a - c_b||
- Transport network graph (roads/rail/sea lanes as available): compute shortest-path cost d_net^(ℓ)_{a b}
- Raster overlays: Ξ^(ℓ)_{a m} via zonal statistics over G^(ℓ)_a (mean/sum; specify per-layer)
- Buffered exposures: Λ^(ℓ)_{a m} = |G_a ∩ buffer_ρ(L_m)| / |G_a| for vector feature layers L_m

All GIS-derived indicators used in X^(ℓ)_{a b s q} must be explicitly documented and normalized to [0,1].

──────────────────────────────────────────────────────────────────────────────
6) OPERATIONAL DATA SOURCES / CUSTODIANS (preferred, official-first)
When generating ingestion code and README, prioritize these custodians/sources (official/primary first):
- DOSM / StatsGeoPortal (statistical geography, admin boundaries, census-linked geostats)
- JUPEM (Survey & Mapping; boundaries; MyGeoServe data/services)
- MyGDI / MyGeoportal (NSDI, metadata, data sharing framework)
- JPS/DID (water/hydrology; MyWater portal; Public Infobanjir for rainfall/water-level stations/flood info)
- PLANMalaysia (planning land use; i-Plan geoportal)
- MYSA – DOA MakGeoPadi (paddy geospatial monitoring)
- MIDA (industrial sites; MYSite Selection; industrial estates context)
- MOT (ports + aviation infrastructure listings; maritime infrastructure pages)
- CAAM (civil aviation regulator; aerodrome/STOLport regulatory references)
- Marine Department (hydrographic services, nautical navigation references)

If any dataset is unavailable: use “reproducible proxy” (e.g., OSM networks, remote-sensing rasters) and label clearly.

DATA ACCESS CLASSES (MUST implement as a concept in docs + config):
- public-download
- request-based official
- reproducible proxy

──────────────────────────────────────────────────────────────────────────────
7) IMPLEMENTATION TASKS COPILOT MUST GENERATE
Generate code + docs that implement:
- Boundary harmonization across ℓ (create Π matrices; handle overlap)
- CRS standardization (pick one CRS; justify; UNSPECIFIED if unknown)
- Layer acquisition stubs + connectors for each custodian (official-first)
- Feature extraction: build pairwise indicators X^(ℓ)_{a b s q} and normalize to [0,1]
- Weighting modes: expert weights, equal weights, calibrated (describe calibration approach; if not provided → UNSPECIFIED)
- Construct E, C, S, D, Ψ, D̃, M, V, P, A, bloc B
- Multiscale aggregation using Π
- Visualization: heatmaps (M), directed graphs (top-k edges), sector slices (D̃[:,:,s]), and choropleth maps
- Unit tests: normalization bounds, weight constraints, Π validation, symmetry checks (for A), reproducibility checks

──────────────────────────────────────────────────────────────────────────────
8) REQUIRED OUTPUT ARTIFACTS (repo deliverables)
Copilot must generate:
A) Code skeletons (Python): geopandas, rasterio, networkx, numpy (+ pandas; optional shapely/pyproj)
B) Data schema (tables/files) for:
   - geometries_units (G, centroid, area, codes, names, scale ℓ)
   - indicators_raw (X before normalization; optional)
   - indicators_norm (X in [0,1])
   - weights_alpha (α_{s q})
   - criticality_C (C_{a s})
   - substitutability_S (S_{a b s})
   - exposure_E (E_{a b s})
   - dependence_D (D_{a b s})
   - psi (Ψ_{a b})
   - dependence_D_tilde (D̃_{a b s})
   - matrix_M (M_{a b})
   - indices_VPA (V_a, P_a, A_{a b})
   - aggregation_Pi (Π matrices per adjacent scale)
C) Example SQL + Parquet layouts (partitioning by ℓ and/or sector; NO temporal partitions)
D) README template (must start with an executive summary) documenting:
   assumptions, formulas, scales, sectors, sources/custodians, access class, CRS choice, normalization, weighting, reproducibility steps
E) Mermaid diagrams:
   1) multiscale aggregation flow (ADM3→ADM2→ADM1→country→bloc→continent)
   2) data pipeline flow (ingest→standardize→features→normalize→weights→tensors→agg→viz→tests)
F) A short runnable usage example: minimal pipeline on a small synthetic sample with ADM3/ADM2/ADM1 geometries (toy polygons), toy network graph, toy rasters → produces D̃, M, V/P/A, and at least one plot/map.
G) Inline comments + docstrings throughout.

──────────────────────────────────────────────────────────────────────────────
9) ADM1 TABLE TEMPLATE (required)
Generate a CSV/Markdown template with 16 rows (13 states + 3 federal territories) and columns:
code, name, type(state/FT), centroid_lon, centroid_lat, area_km2, population(placeholder), suggested_primary_source
Populate code+name+type; leave numeric fields as placeholders if not provided.

──────────────────────────────────────────────────────────────────────────────
10) DEFAULT HYPERPARAMETERS (required)
Suggest defaults + rationale + plausible ranges (must be configurable):
- λ for K=exp(-λd)
- μ for R=exp(-μ d_net)
- α,β,γ in Ψ (convex weights)
- sector weights w^(ℓ)_{a s} and indicator weights α_{s q}
If any rationale/range is not defensible without domain assumptions, mark UNSPECIFIED.

──────────────────────────────────────────────────────────────────────────────
STRICT RULES
- Do not add any temporal dimension, fields, or narration.
- Prefer Malaysian official sources; document all provenance.
- If something is unspecified, write “UNSPECIFIED” and proceed with a safe placeholder.
- Output must include code, schemas, diagrams, tests, and README per above.