-- ==========================================================================
-- MyGeoTensor — Example SQL schema
-- Partitioned by scale (ℓ) and/or sector.  NO temporal partitions.
-- ==========================================================================

-- Geometries / spatial units
CREATE TABLE geometries_units (
    scale       SMALLINT    NOT NULL,   -- ℓ ∈ {0..5}
    code        VARCHAR(16) NOT NULL,
    name        TEXT,
    geom        GEOMETRY(MultiPolygon, 32648),
    centroid_x  DOUBLE PRECISION,
    centroid_y  DOUBLE PRECISION,
    area_m2     DOUBLE PRECISION,
    PRIMARY KEY (scale, code)
);

-- Normalised pairwise indicators
CREATE TABLE indicators_norm (
    scale       SMALLINT    NOT NULL,
    unit_a      VARCHAR(16) NOT NULL,
    unit_b      VARCHAR(16) NOT NULL,
    sector      VARCHAR(32) NOT NULL,
    indicator   VARCHAR(64) NOT NULL,
    value       DOUBLE PRECISION CHECK (value >= 0 AND value <= 1),
    PRIMARY KEY (scale, unit_a, unit_b, sector, indicator)
);

-- Indicator weights
CREATE TABLE weights_alpha (
    sector      VARCHAR(32) NOT NULL,
    indicator   VARCHAR(64) NOT NULL,
    weight      DOUBLE PRECISION CHECK (weight >= 0),
    PRIMARY KEY (sector, indicator)
);

-- Criticality
CREATE TABLE criticality_C (
    scale       SMALLINT    NOT NULL,
    unit        VARCHAR(16) NOT NULL,
    sector      VARCHAR(32) NOT NULL,
    value       DOUBLE PRECISION CHECK (value >= 0 AND value <= 1),
    PRIMARY KEY (scale, unit, sector)
);

-- Substitutability
CREATE TABLE substitutability_S (
    scale       SMALLINT    NOT NULL,
    unit_a      VARCHAR(16) NOT NULL,
    unit_b      VARCHAR(16) NOT NULL,
    sector      VARCHAR(32) NOT NULL,
    value       DOUBLE PRECISION CHECK (value >= 0 AND value <= 1),
    PRIMARY KEY (scale, unit_a, unit_b, sector)
);

-- Exposure
CREATE TABLE exposure_E (
    scale       SMALLINT    NOT NULL,
    unit_a      VARCHAR(16) NOT NULL,
    unit_b      VARCHAR(16) NOT NULL,
    sector      VARCHAR(32) NOT NULL,
    value       DOUBLE PRECISION,
    PRIMARY KEY (scale, unit_a, unit_b, sector)
);

-- Raw dependence
CREATE TABLE dependence_D (
    scale       SMALLINT    NOT NULL,
    unit_a      VARCHAR(16) NOT NULL,
    unit_b      VARCHAR(16) NOT NULL,
    sector      VARCHAR(32) NOT NULL,
    value       DOUBLE PRECISION,
    PRIMARY KEY (scale, unit_a, unit_b, sector)
);

-- Spatial modulation
CREATE TABLE psi (
    scale       SMALLINT    NOT NULL,
    unit_a      VARCHAR(16) NOT NULL,
    unit_b      VARCHAR(16) NOT NULL,
    value       DOUBLE PRECISION,
    PRIMARY KEY (scale, unit_a, unit_b)
);

-- GIS-regularised dependence
CREATE TABLE dependence_D_tilde (
    scale       SMALLINT    NOT NULL,
    unit_a      VARCHAR(16) NOT NULL,
    unit_b      VARCHAR(16) NOT NULL,
    sector      VARCHAR(32) NOT NULL,
    value       DOUBLE PRECISION,
    PRIMARY KEY (scale, unit_a, unit_b, sector)
);

-- Sector-collapsed matrix
CREATE TABLE matrix_M (
    scale       SMALLINT    NOT NULL,
    unit_a      VARCHAR(16) NOT NULL,
    unit_b      VARCHAR(16) NOT NULL,
    value       DOUBLE PRECISION,
    PRIMARY KEY (scale, unit_a, unit_b)
);

-- Summary indices
CREATE TABLE indices_VPA (
    scale       SMALLINT    NOT NULL,
    unit        VARCHAR(16) NOT NULL,
    V           DOUBLE PRECISION,
    P           DOUBLE PRECISION,
    PRIMARY KEY (scale, unit)
);

-- Aggregation operator
CREATE TABLE aggregation_Pi (
    scale_fine      SMALLINT    NOT NULL,
    scale_coarse    SMALLINT    NOT NULL,
    unit_fine       VARCHAR(16) NOT NULL,
    unit_coarse     VARCHAR(16) NOT NULL,
    weight          DOUBLE PRECISION CHECK (weight >= 0 AND weight <= 1),
    PRIMARY KEY (scale_fine, scale_coarse, unit_fine, unit_coarse)
);
