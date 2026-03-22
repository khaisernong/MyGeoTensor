"""Unit tests for MyGeoTensor framework.

Tests:
    - Normalisation bounds [0, 1]
    - Weight constraints (Σ = 1, ≥ 0)
    - Π validation (row sums ≤ 1, entries ≥ 0)
    - Symmetry check for A (anti-symmetry: A = −A^T)
    - Reproducibility checks (deterministic outputs)
    - Kernel value ranges
    - Ψ convex combination
    - Decomposition formula consistency
    - Multiscale aggregation shape correctness
"""

from __future__ import annotations

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def rng():
    """Deterministic random generator for reproducibility."""
    return np.random.default_rng(seed=42)


@pytest.fixture
def small_setup(rng):
    """Synthetic setup: 5 units, 7 sectors, 3 indicators per sector."""
    n, S, Q = 5, 7, 3
    X_norm = rng.uniform(0, 1, (n, n, S, Q))
    alpha = np.ones((S, Q)) / Q
    C = rng.uniform(0, 1, (n, S))
    Sub = rng.uniform(0, 1, (n, n, S))  # substitutability
    W = np.zeros((n, n))
    for i in range(n - 1):
        W[i, i + 1] = 1.0
        W[i + 1, i] = 1.0
    d = rng.uniform(10, 500, (n, n))
    d = (d + d.T) / 2
    np.fill_diagonal(d, 0)
    d_net = d * 1.3  # network slightly longer
    return {
        "n": n, "S": S, "Q": Q,
        "X_norm": X_norm, "alpha": alpha, "C": C, "Sub": Sub,
        "W": W, "d": d, "d_net": d_net,
    }


# ---------------------------------------------------------------------------
# Test: normalisation bounds
# ---------------------------------------------------------------------------

class TestNormalisation:
    def test_minmax_bounds(self, rng):
        from mygeotensor.features.normalization import normalize_minmax
        X = rng.uniform(-100, 500, (10, 10))
        Xn = normalize_minmax(X)
        assert Xn.min() >= 0.0
        assert Xn.max() <= 1.0

    def test_inverse_bounds(self, rng):
        from mygeotensor.features.normalization import normalize_inverse
        X = rng.uniform(0, 100, (8, 8))
        Xn = normalize_inverse(X)
        assert Xn.min() >= 0.0
        assert Xn.max() <= 1.0

    def test_rank_bounds(self, rng):
        from mygeotensor.features.normalization import normalize_rank
        X = rng.uniform(0, 1, (6, 6))
        Xn = normalize_rank(X)
        assert Xn.min() >= 0.0
        assert Xn.max() <= 1.0

    def test_tensor_normalize_bounds(self, rng):
        from mygeotensor.features.normalization import normalize_tensor
        X_raw = rng.uniform(-50, 300, (4, 4, 3, 2))
        X_norm = normalize_tensor(X_raw)
        assert X_norm.min() >= 0.0
        assert X_norm.max() <= 1.0

    def test_constant_slice(self):
        from mygeotensor.features.normalization import normalize_minmax
        X = np.full((3, 3), 5.0)
        Xn = normalize_minmax(X)
        assert np.allclose(Xn, 0.0)


# ---------------------------------------------------------------------------
# Test: weight constraints
# ---------------------------------------------------------------------------

class TestWeights:
    def test_equal_indicator_weights_sum(self):
        from mygeotensor.weights.weighting import equal_indicator_weights
        counts = {"water": 3, "food": 5, "logistics": 2}
        alpha = equal_indicator_weights(counts)
        for s, w in alpha.items():
            assert np.isclose(w.sum(), 1.0)
            assert (w >= 0).all()

    def test_expert_indicator_raises_negative(self):
        from mygeotensor.weights.weighting import expert_indicator_weights
        with pytest.raises(ValueError, match="Negative"):
            expert_indicator_weights({"water": [-0.1, 0.6, 0.5]})

    def test_expert_indicator_raises_sum(self):
        from mygeotensor.weights.weighting import expert_indicator_weights
        with pytest.raises(ValueError, match="sum to 1"):
            expert_indicator_weights({"water": [0.3, 0.3, 0.3]})

    def test_equal_sector_weights(self):
        from mygeotensor.weights.weighting import equal_sector_weights
        w = equal_sector_weights(10)
        assert w.shape == (10, 7)
        assert np.allclose(w.sum(axis=1), 1.0)

    def test_psi_weights_constraint(self):
        from config.defaults import PsiWeights
        pw = PsiWeights(0.2, 0.5, 0.3)
        assert np.isclose(pw.alpha + pw.beta + pw.gamma, 1.0)

    def test_psi_weights_raises(self):
        from config.defaults import PsiWeights
        with pytest.raises(ValueError):
            PsiWeights(0.5, 0.5, 0.5)

    def test_alpha_matrix_rows_sum(self):
        from mygeotensor.weights.weighting import build_alpha_matrix
        alpha_dict = {"a": np.array([0.5, 0.5]), "b": np.array([1.0])}
        mat = build_alpha_matrix(alpha_dict, ["a", "b"], Q_max=3)
        assert np.allclose(mat.sum(axis=1), 1.0)


# ---------------------------------------------------------------------------
# Test: exposure computation
# ---------------------------------------------------------------------------

class TestExposure:
    def test_exposure_shape(self, small_setup):
        from mygeotensor.core.tensors import compute_exposure
        s = small_setup
        E = compute_exposure(s["X_norm"], s["alpha"])
        assert E.shape == (s["n"], s["n"], s["S"])

    def test_exposure_bounds(self, small_setup):
        from mygeotensor.core.tensors import compute_exposure
        s = small_setup
        E = compute_exposure(s["X_norm"], s["alpha"])
        assert E.min() >= 0.0
        assert E.max() <= 1.0

    def test_exposure_rejects_bad_X(self, small_setup):
        from mygeotensor.core.tensors import compute_exposure
        s = small_setup
        bad_X = s["X_norm"].copy()
        bad_X[0, 0, 0, 0] = 1.5
        with pytest.raises(ValueError, match="\\[0, 1\\]"):
            compute_exposure(bad_X, s["alpha"])


# ---------------------------------------------------------------------------
# Test: dependence decomposition
# ---------------------------------------------------------------------------

class TestDependence:
    def test_dependence_shape(self, small_setup):
        from mygeotensor.core.tensors import compute_exposure, compute_dependence
        s = small_setup
        E = compute_exposure(s["X_norm"], s["alpha"])
        D = compute_dependence(E, s["C"], s["Sub"])
        assert D.shape == (s["n"], s["n"], s["S"])

    def test_dependence_bounds(self, small_setup):
        from mygeotensor.core.tensors import compute_exposure, compute_dependence
        s = small_setup
        E = compute_exposure(s["X_norm"], s["alpha"])
        D = compute_dependence(E, s["C"], s["Sub"])
        assert D.min() >= 0.0
        assert D.max() <= 1.0


# ---------------------------------------------------------------------------
# Test: kernels
# ---------------------------------------------------------------------------

class TestKernels:
    def test_distance_kernel_range(self, small_setup):
        from mygeotensor.core.spatial import distance_kernel
        K = distance_kernel(small_setup["d"], lam=0.01)
        assert K.min() > 0
        assert K.max() <= 1.0
        # Diagonal should be exp(0) = 1
        assert np.allclose(np.diag(K), 1.0)

    def test_network_kernel_range(self, small_setup):
        from mygeotensor.core.spatial import network_kernel
        R = network_kernel(small_setup["d_net"], mu=0.005)
        assert R.min() >= 0
        assert R.max() <= 1.0

    def test_network_kernel_inf(self):
        from mygeotensor.core.spatial import network_kernel
        d = np.array([[0, np.inf], [np.inf, 0]])
        R = network_kernel(d, mu=0.01)
        assert R[0, 1] == 0.0
        assert R[1, 0] == 0.0
        assert R[0, 0] == 1.0

    def test_lambda_negative_raises(self):
        from mygeotensor.core.spatial import distance_kernel
        with pytest.raises(ValueError, match="≥ 0"):
            distance_kernel(np.zeros((2, 2)), lam=-1)


# ---------------------------------------------------------------------------
# Test: Psi
# ---------------------------------------------------------------------------

class TestPsi:
    def test_psi_shape(self, small_setup):
        from mygeotensor.core.spatial import distance_kernel, network_kernel, compute_psi
        s = small_setup
        K = distance_kernel(s["d"], 0.01)
        R = network_kernel(s["d_net"], 0.005)
        Psi = compute_psi(s["W"], K, R, 0.3, 0.4, 0.3)
        assert Psi.shape == (s["n"], s["n"])

    def test_psi_invalid_weights(self, small_setup):
        from mygeotensor.core.spatial import compute_psi
        s = small_setup
        W = s["W"]
        K = np.ones_like(W)
        R = np.ones_like(W)
        with pytest.raises(ValueError):
            compute_psi(W, K, R, 0.5, 0.5, 0.5)


# ---------------------------------------------------------------------------
# Test: GIS-regularised dependence
# ---------------------------------------------------------------------------

class TestDTilde:
    def test_d_tilde_shape(self, small_setup):
        from mygeotensor.core.tensors import compute_exposure, compute_dependence
        from mygeotensor.core.spatial import (
            distance_kernel, network_kernel, compute_psi, apply_spatial_modulation,
        )
        s = small_setup
        E = compute_exposure(s["X_norm"], s["alpha"])
        D = compute_dependence(E, s["C"], s["Sub"])
        K = distance_kernel(s["d"], 0.01)
        R = network_kernel(s["d_net"], 0.005)
        Psi = compute_psi(s["W"], K, R)
        D_tilde = apply_spatial_modulation(D, Psi)
        assert D_tilde.shape == D.shape


# ---------------------------------------------------------------------------
# Test: indices M, V, P, A
# ---------------------------------------------------------------------------

class TestIndices:
    def _build_D_tilde(self, small_setup):
        from mygeotensor.core.tensors import compute_exposure, compute_dependence
        from mygeotensor.core.spatial import (
            distance_kernel, network_kernel, compute_psi, apply_spatial_modulation,
        )
        s = small_setup
        E = compute_exposure(s["X_norm"], s["alpha"])
        D = compute_dependence(E, s["C"], s["Sub"])
        K = distance_kernel(s["d"], 0.01)
        R = network_kernel(s["d_net"], 0.005)
        Psi = compute_psi(s["W"], K, R)
        return apply_spatial_modulation(D, Psi), s

    def test_M_shape(self, small_setup):
        from mygeotensor.core.indices import compute_M
        D_tilde, s = self._build_D_tilde(small_setup)
        w = np.ones(s["S"]) / s["S"]
        M = compute_M(D_tilde, w)
        assert M.shape == (s["n"], s["n"])

    def test_asymmetry_antisymmetric(self, small_setup):
        from mygeotensor.core.indices import compute_M, compute_asymmetry
        D_tilde, s = self._build_D_tilde(small_setup)
        w = np.ones(s["S"]) / s["S"]
        M = compute_M(D_tilde, w)
        A = compute_asymmetry(M)
        # A must be anti-symmetric: A = -A^T
        assert np.allclose(A, -A.T), "Asymmetry matrix must be anti-symmetric"

    def test_vulnerability_nonnegative(self, small_setup):
        from mygeotensor.core.indices import compute_M, compute_vulnerability
        D_tilde, s = self._build_D_tilde(small_setup)
        w = np.ones(s["S"]) / s["S"]
        M = compute_M(D_tilde, w)
        V = compute_vulnerability(M)
        assert (V >= 0).all()

    def test_provider_nonnegative(self, small_setup):
        from mygeotensor.core.indices import compute_M, compute_provider_centrality
        D_tilde, s = self._build_D_tilde(small_setup)
        w = np.ones(s["S"]) / s["S"]
        M = compute_M(D_tilde, w)
        P = compute_provider_centrality(M)
        assert (P >= 0).all()


# ---------------------------------------------------------------------------
# Test: bloc aggregation
# ---------------------------------------------------------------------------

class TestBloc:
    def test_bloc_shape(self, small_setup, rng):
        from mygeotensor.core.tensors import compute_exposure, compute_dependence
        from mygeotensor.core.spatial import (
            distance_kernel, network_kernel, compute_psi, apply_spatial_modulation,
        )
        from mygeotensor.core.indices import compute_bloc_aggregation
        s = small_setup
        E = compute_exposure(s["X_norm"], s["alpha"])
        D = compute_dependence(E, s["C"], s["Sub"])
        K = distance_kernel(s["d"], 0.01)
        R = network_kernel(s["d_net"], 0.005)
        Psi = compute_psi(s["W"], K, R)
        D_tilde = apply_spatial_modulation(D, Psi)

        r = rng.dirichlet(np.ones(s["n"]))
        q = rng.dirichlet(np.ones(s["n"]))
        B = compute_bloc_aggregation(D_tilde, r, q)
        assert B.shape == (s["S"],)

    def test_bloc_raises_invalid_weights(self, rng):
        from mygeotensor.core.indices import compute_bloc_aggregation
        D_tilde = rng.uniform(0, 1, (3, 3, 2))
        r = np.array([0.5, 0.5, 0.5])  # sums to 1.5
        q = np.array([1.0 / 3] * 3)
        with pytest.raises(ValueError, match="sum to 1"):
            compute_bloc_aggregation(D_tilde, r, q)


# ---------------------------------------------------------------------------
# Test: Π validation
# ---------------------------------------------------------------------------

class TestPi:
    def test_binary_nesting(self):
        from mygeotensor.core.aggregation import binary_nesting_matrix, validate_pi
        fine = ["m1", "m2", "m3", "m4"]
        coarse = ["d1", "d2"]
        mapping = {"m1": "d1", "m2": "d1", "m3": "d2", "m4": "d2"}
        Pi = binary_nesting_matrix(fine, coarse, mapping)
        assert Pi.shape == (4, 2)
        assert validate_pi(Pi)
        # Each fine row sums to exactly 1
        assert np.allclose(Pi.sum(axis=1), 1.0)

    def test_pi_nonnegative(self):
        from mygeotensor.core.aggregation import validate_pi
        Pi_bad = np.array([[-0.1, 1.1], [0.5, 0.5]])
        assert not validate_pi(Pi_bad)

    def test_aggregate_shape(self, rng):
        from mygeotensor.core.aggregation import aggregate_dependence
        n_fine, n_coarse, S = 6, 2, 3
        D_fine = rng.uniform(0, 1, (n_fine, n_fine, S))
        Pi = np.zeros((n_fine, n_coarse))
        Pi[:3, 0] = 1.0
        Pi[3:, 1] = 1.0
        D_coarse = aggregate_dependence(D_fine, Pi)
        assert D_coarse.shape == (n_coarse, n_coarse, S)


# ---------------------------------------------------------------------------
# Test: reproducibility
# ---------------------------------------------------------------------------

class TestReproducibility:
    def test_deterministic(self, small_setup):
        """Running the same pipeline twice yields identical results."""
        from mygeotensor.core.tensors import compute_exposure, compute_dependence
        from mygeotensor.core.spatial import (
            distance_kernel, network_kernel, compute_psi, apply_spatial_modulation,
        )
        from mygeotensor.core.indices import compute_all_indices

        s = small_setup
        w = np.ones(s["S"]) / s["S"]

        results = []
        for _ in range(2):
            E = compute_exposure(s["X_norm"], s["alpha"])
            D = compute_dependence(E, s["C"], s["Sub"])
            K = distance_kernel(s["d"], 0.01)
            R = network_kernel(s["d_net"], 0.005)
            Psi = compute_psi(s["W"], K, R)
            D_tilde = apply_spatial_modulation(D, Psi)
            idx = compute_all_indices(D_tilde, w)
            results.append(idx)

        for key in ("M", "V", "P", "A"):
            assert np.array_equal(results[0][key], results[1][key])


# ---------------------------------------------------------------------------
# Test: config / scales
# ---------------------------------------------------------------------------

class TestConfig:
    def test_adm1_codes_count(self):
        from config.scales import ADM1_CODES
        assert len(ADM1_CODES) == 16

    def test_adm1_codes_exact(self):
        from config.scales import ADM1_CODES
        expected = [
            "PLS", "KDH", "PEN", "PRK", "KTN", "TRG", "PHG",
            "SGR", "NSN", "MLK", "JHR", "SBH", "SWK", "KUL", "LBN", "PJY",
        ]
        assert ADM1_CODES == expected

    def test_sector_count(self):
        from config.sectors import NUM_SECTORS, SECTOR_LABELS
        assert NUM_SECTORS == 7
        assert len(SECTOR_LABELS) == 7

    def test_default_sector_weights_sum(self):
        from config.defaults import default_sector_weights
        w = default_sector_weights()
        assert np.isclose(w.sum(), 1.0)
