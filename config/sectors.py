"""Sector-set definitions for the multisector substrate.

Sector set K (hardcoded):
    water, food, labour, logistics, industrial_inputs,
    market_export_access, services_institutions

Any additional user-defined sectors are labeled UNSPECIFIED.
No temporal dimension.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

# ---------------------------------------------------------------------------
# Canonical sector labels
# ---------------------------------------------------------------------------

SECTOR_LABELS: List[str] = [
    "water",
    "food",
    "labour",
    "logistics",
    "industrial_inputs",
    "market_export_access",
    "services_institutions",
]

SECTOR_DESCRIPTIONS: Dict[str, str] = {
    "water":                  "Freshwater supply, treatment, distribution",
    "food":                   "Agricultural production, food processing, distribution",
    "labour":                 "Labour force availability, migration, skills",
    "logistics":              "Transport networks, freight, port/airport throughput",
    "industrial_inputs":      "Raw materials, intermediate goods, energy inputs",
    "market_export_access":   "Market reach, export corridors, trade facilitation",
    "services_institutions":  "Financial services, governance, health, education, institutions",
}

NUM_SECTORS: int = len(SECTOR_LABELS)

def sector_index(label: str) -> int:
    """Return the integer index for a sector label."""
    return SECTOR_LABELS.index(label)
