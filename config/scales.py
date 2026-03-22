"""Spatial-scale definitions for the multiscale substrate.

Scale index ℓ with named levels:
    ℓ=0  ADM3  mukim-equivalent (mukim / town / pekan / sub-district / precinct)
    ℓ=1  ADM2  administrative district
    ℓ=2  ADM1  state + federal territory
    ℓ=3  country
    ℓ=4  regional bloc (analytic grouping — UNSPECIFIED default)
    ℓ=5  continent (analytic grouping — UNSPECIFIED default)

No temporal dimension is defined anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

# ---------------------------------------------------------------------------
# Scale enumeration
# ---------------------------------------------------------------------------

SCALE_LEVELS: Dict[int, str] = {
    0: "ADM3",   # mukim-equivalent
    1: "ADM2",   # administrative district
    2: "ADM1",   # state / federal territory
    3: "country",
    4: "bloc",   # regional bloc (analytic grouping)
    5: "continent",
}

SCALE_DESCRIPTIONS: Dict[int, str] = {
    0: "Mukim / town / pekan / sub-district / precinct-equivalent",
    1: "Administrative district (daerah)",
    2: "State or federal territory",
    3: "Country (Malaysia)",
    4: "Regional bloc (e.g. ASEAN) — UNSPECIFIED until user defines",
    5: "Continent (e.g. Asia) — UNSPECIFIED until user defines",
}

# ---------------------------------------------------------------------------
# Malaysia ADM1 definitions (16 units: 13 states + 3 federal territories)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ADM1Unit:
    """A single ADM1 unit (state or federal territory)."""
    code: str
    name: str
    unit_type: str  # "state" | "FT"


ADM1_UNITS: List[ADM1Unit] = [
    ADM1Unit("PLS", "Perlis",                       "state"),
    ADM1Unit("KDH", "Kedah",                        "state"),
    ADM1Unit("PEN", "Pulau Pinang",                  "state"),
    ADM1Unit("PRK", "Perak",                         "state"),
    ADM1Unit("KTN", "Kelantan",                      "state"),
    ADM1Unit("TRG", "Terengganu",                    "state"),
    ADM1Unit("PHG", "Pahang",                        "state"),
    ADM1Unit("SGR", "Selangor",                      "state"),
    ADM1Unit("NSN", "Negeri Sembilan",               "state"),
    ADM1Unit("MLK", "Melaka",                        "state"),
    ADM1Unit("JHR", "Johor",                         "state"),
    ADM1Unit("SBH", "Sabah",                         "state"),
    ADM1Unit("SWK", "Sarawak",                       "state"),
    ADM1Unit("KUL", "Wilayah Persekutuan Kuala Lumpur", "FT"),
    ADM1Unit("LBN", "Wilayah Persekutuan Labuan",       "FT"),
    ADM1Unit("PJY", "Wilayah Persekutuan Putrajaya",    "FT"),
]

ADM1_CODES: List[str] = [u.code for u in ADM1_UNITS]

# ---------------------------------------------------------------------------
# Unit-set accessor
# ---------------------------------------------------------------------------

def get_unit_set(scale: int) -> List[str]:
    """Return the list of unit codes at a given scale ℓ.

    For ℓ=2 (ADM1) the 16 Malaysian states/FTs are returned.
    Other scales return an empty list — populate via data ingestion.
    """
    if scale == 2:
        return ADM1_CODES
    # ADM3, ADM2, country, bloc, continent → populated at runtime
    return []
