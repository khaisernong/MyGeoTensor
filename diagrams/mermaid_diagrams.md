# MyGeoTensor — Mermaid Diagrams

## 1. Multiscale Aggregation Flow

```mermaid
flowchart TB
    ADM3["ℓ=0 ADM3<br/>Mukim / sub-district"]
    ADM2["ℓ=1 ADM2<br/>District"]
    ADM1["ℓ=2 ADM1<br/>State / FT"]
    COUNTRY["ℓ=3 Country<br/>Malaysia"]
    BLOC["ℓ=4 Regional Bloc<br/>(e.g. ASEAN)<br/>UNSPECIFIED"]
    CONTINENT["ℓ=5 Continent<br/>(e.g. Asia)<br/>UNSPECIFIED"]

    ADM3 -->|"Π^(0→1)"| ADM2
    ADM2 -->|"Π^(1→2)"| ADM1
    ADM1 -->|"Π^(2→3)"| COUNTRY
    COUNTRY -->|"Π^(3→4)"| BLOC
    BLOC -->|"Π^(4→5)"| CONTINENT

    style ADM3 fill:#e1f5fe,stroke:#0288d1
    style ADM2 fill:#b3e5fc,stroke:#0288d1
    style ADM1 fill:#81d4fa,stroke:#0288d1
    style COUNTRY fill:#4fc3f7,stroke:#01579b,color:#fff
    style BLOC fill:#29b6f6,stroke:#01579b,color:#fff
    style CONTINENT fill:#0288d1,stroke:#01579b,color:#fff
```

## 2. Data Pipeline Flow

```mermaid
flowchart LR
    subgraph INGEST["1 — Ingest"]
        SRC_BOUND["Boundaries<br/>(DOSM / JUPEM)"]
        SRC_NET["Transport<br/>(OSM / MOT)"]
        SRC_RAST["Rasters<br/>(JPS / CHIRPS)"]
        SRC_TABULAR["Tabular<br/>(MIDA / DOA)"]
    end

    subgraph STANDARDISE["2 — Standardise"]
        CRS["CRS → EPSG:32648"]
        HARMONISE["Boundary<br/>harmonisation"]
        PI["Build Π matrices"]
    end

    subgraph FEATURES["3 — Features"]
        EXTRACT["Extract pairwise<br/>indicators X_{absq}"]
        ZONAL["Zonal stats Ξ"]
        BUFFERED["Buffered Λ"]
    end

    subgraph NORMALISE["4 — Normalise"]
        NORM["X → [0,1]<br/>(min-max / inverse)"]
    end

    subgraph WEIGHTS["5 — Weights"]
        ALPHA["α_{sq}<br/>(equal / expert)"]
        W_SEC["w_{as}<br/>(sector weights)"]
        PSI_W["α,β,γ for Ψ"]
    end

    subgraph TENSORS["6 — Tensors"]
        E["E = Σ α·X"]
        D_RAW["D = E·C·(1−S)"]
        PSI["Ψ = αW + βK + γR"]
        D_TILDE["D̃ = D · Ψ"]
    end

    subgraph AGG["7 — Aggregate"]
        M["M = Σ w·D̃"]
        VPA["V, P, A"]
        BLOC_B["Bloc B"]
        MULTISCALE["Π aggregation<br/>ℓ → ℓ+1"]
    end

    subgraph VIZ["8 — Visualise"]
        HEATMAP["Heatmaps"]
        DIGRAPH["Directed graphs"]
        CHOROPLETH["Choropleths"]
    end

    subgraph TEST["9 — Tests"]
        T_NORM["Normalisation ∈ [0,1]"]
        T_WEIGHT["Weight Σ = 1"]
        T_PI["Π validation"]
        T_SYM["A symmetry check"]
    end

    INGEST --> STANDARDISE --> FEATURES --> NORMALISE --> WEIGHTS --> TENSORS --> AGG --> VIZ
    AGG --> TEST

    style INGEST fill:#fff3e0,stroke:#e65100
    style STANDARDISE fill:#e8f5e9,stroke:#2e7d32
    style FEATURES fill:#e3f2fd,stroke:#1565c0
    style NORMALISE fill:#fce4ec,stroke:#c62828
    style WEIGHTS fill:#f3e5f5,stroke:#6a1b9a
    style TENSORS fill:#e0f7fa,stroke:#00695c
    style AGG fill:#fff9c4,stroke:#f57f17
    style VIZ fill:#e8eaf6,stroke:#283593
    style TEST fill:#efebe9,stroke:#4e342e
```

## 3. Tensor Decomposition Detail

```mermaid
flowchart TB
    X["X^(ℓ)_{absq}<br/>Normalised indicators"]
    ALPHA["α_{sq}<br/>Indicator weights"]
    E["E^(ℓ)_{abs}<br/>= Σ_q α·X"]
    C["C^(ℓ)_{as}<br/>Criticality"]
    S["S^(ℓ)_{abs}<br/>Substitutability"]
    D["D^(ℓ)_{abs}<br/>= E · C · (1−S)"]
    W["W^(ℓ)_{ab}<br/>Contiguity"]
    K["K^(ℓ)_{ab}<br/>= exp(−λd)"]
    R["R^(ℓ)_{ab}<br/>= exp(−μ d_net)"]
    PSI["Ψ^(ℓ)_{ab}<br/>= αW + βK + γR"]
    DT["D̃^(ℓ)_{abs}<br/>= D · Ψ"]
    W_SEC["w^(ℓ)_{as}<br/>Sector weights"]
    M_MAT["M^(ℓ)_{ab}<br/>= Σ_s w · D̃"]

    X --> E
    ALPHA --> E
    E --> D
    C --> D
    S --> D
    D --> DT
    W --> PSI
    K --> PSI
    R --> PSI
    PSI --> DT
    DT --> M_MAT
    W_SEC --> M_MAT

    style X fill:#e3f2fd
    style E fill:#bbdefb
    style D fill:#90caf9
    style DT fill:#64b5f6,color:#fff
    style M_MAT fill:#1976d2,color:#fff
    style PSI fill:#c8e6c9
```
