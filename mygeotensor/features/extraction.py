"""Feature extraction — build pairwise indicators X^(ℓ)_{absq}.

Each indicator q within sector s is a *pairwise* measure between
units (a, b) at scale ℓ.  Raw values are computed here; normalisation
to [0, 1] is handled by the normalization module.

No temporal dimension.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Indicator registry (sector → list of extraction functions)
# ---------------------------------------------------------------------------

IndicatorFn = Callable[..., np.ndarray]

_INDICATOR_REGISTRY: Dict[str, List[Tuple[str, IndicatorFn]]] = {}


def register_indicator(sector: str, name: str):
    """Decorator to register a pairwise indicator function.

    The function must accept keyword arguments and return an
    (n, n) ndarray of raw indicator values.
    """
    def _wrap(fn: IndicatorFn) -> IndicatorFn:
        _INDICATOR_REGISTRY.setdefault(sector, []).append((name, fn))
        return fn
    return _wrap


def list_indicators(sector: Optional[str] = None) -> Dict[str, List[str]]:
    """Return registered indicator names, optionally filtered by sector."""
    if sector:
        return {sector: [name for name, _ in _INDICATOR_REGISTRY.get(sector, [])]}
    return {s: [n for n, _ in v] for s, v in _INDICATOR_REGISTRY.items()}


# ---------------------------------------------------------------------------
# Built-in generic indicators (applicable across sectors)
# ---------------------------------------------------------------------------

@register_indicator("logistics", "euclidean_distance")
def indicator_euclidean_distance(*, d: np.ndarray, **_kw) -> np.ndarray:
    """Raw Euclidean distance between centroids (lower → more exposed).

    For normalisation: will be inverted in the normalisation step
    (closer → higher exposure).
    """
    return d


@register_indicator("logistics", "network_cost")
def indicator_network_cost(*, d_net: np.ndarray, **_kw) -> np.ndarray:
    """Shortest-path network cost between units."""
    return d_net


@register_indicator("logistics", "contiguity")
def indicator_contiguity(*, W: np.ndarray, **_kw) -> np.ndarray:
    """Binary queen contiguity (1 = adjacent)."""
    return W


@register_indicator("water", "shared_watershed_fraction")
def indicator_shared_watershed(*, watershed_overlap: np.ndarray, **_kw) -> np.ndarray:
    """Fraction of unit a's area that shares a watershed with unit b.

    UNSPECIFIED — placeholder; requires JPS/DID watershed boundary data.
    watershed_overlap : ndarray, shape (n, n)
    """
    return watershed_overlap


@register_indicator("food", "agricultural_area_ratio")
def indicator_agri_area(*, agri_fraction: np.ndarray, **_kw) -> np.ndarray:
    """Broadcast: agricultural fraction of unit b available to a.

    agri_fraction : ndarray, shape (n,)
    Returns (n, n) where each row replicates the provider column.
    """
    n = agri_fraction.shape[0]
    return np.broadcast_to(agri_fraction[np.newaxis, :], (n, n)).copy()


@register_indicator("industrial_inputs", "industrial_sites_density")
def indicator_industrial_density(*, industrial_density: np.ndarray, **_kw) -> np.ndarray:
    """Broadcast: industrial-site density of unit b.

    industrial_density : ndarray, shape (n,)
    UNSPECIFIED — placeholder; requires MIDA data.
    """
    n = industrial_density.shape[0]
    return np.broadcast_to(industrial_density[np.newaxis, :], (n, n)).copy()


# ---------------------------------------------------------------------------
# Build full X tensor
# ---------------------------------------------------------------------------

def build_X_tensor(
    sectors: List[str],
    n_units: int,
    indicator_kwargs: Dict,
) -> Tuple[np.ndarray, Dict[str, List[str]]]:
    """Compute the raw pairwise indicator tensor X^(ℓ)_{absq}.

    Parameters
    ----------
    sectors : list[str]
        Ordered sector labels.
    n_units : int
        Number of spatial units at this scale.
    indicator_kwargs : dict
        Keyword arguments forwarded to each registered indicator function.

    Returns
    -------
    X_raw : ndarray, shape (n, n, S, Q_max)
        Raw (un-normalised) indicator values.  Sectors with fewer than
        Q_max indicators are zero-padded.
    indicator_names : dict
        sector → list of indicator names (length may differ per sector).
    """
    S = len(sectors)
    q_counts = []
    sector_results: Dict[str, List[np.ndarray]] = {}

    for s in sectors:
        fns = _INDICATOR_REGISTRY.get(s, [])
        results = []
        for name, fn in fns:
            mat = fn(**indicator_kwargs)
            results.append(mat)
        sector_results[s] = results
        q_counts.append(len(results))

    Q_max = max(q_counts) if q_counts else 1
    X_raw = np.zeros((n_units, n_units, S, Q_max), dtype=np.float64)

    indicator_names: Dict[str, List[str]] = {}
    for si, s in enumerate(sectors):
        names = [nm for nm, _ in _INDICATOR_REGISTRY.get(s, [])]
        indicator_names[s] = names
        for qi, mat in enumerate(sector_results[s]):
            X_raw[:, :, si, qi] = mat

    return X_raw, indicator_names
