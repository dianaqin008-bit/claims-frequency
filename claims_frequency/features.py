"""Hand-built rating bands for the GLM.

A GLM needs to be told the shape of each effect. Driver age is the classic
example: risk is high for young drivers, falls, then creeps up again for the
oldest. A straight line cannot do that, so pricing analysts cut age into bands
and let each band have its own level. The same idea is used for every factor
here. The band edges are judgement calls; changing them is a fair experiment.
"""

from __future__ import annotations

import pandas as pd

# Each entry: (upper edges of the bands, labels). A value falls in the first
# band whose upper edge it does not exceed.
DRIVER_AGE_BANDS = (
    [20, 25, 30, 40, 50, 60, 70, 200],
    ["18-20", "21-25", "26-30", "31-40", "41-50", "51-60", "61-70", "71+"],
)
VEHICLE_AGE_BANDS = (
    [0, 4, 9, 14, 200],
    ["0 (new)", "1-4", "5-9", "10-14", "15+"],
)
# France's bonus-malus coefficient: 100 is where a new driver starts, each
# claim-free year lowers it to a floor of 50, and at-fault claims raise it.
BONUS_MALUS_BANDS = (
    [50, 59, 69, 79, 99, 100, 400],
    ["50 (best)", "51-59", "60-69", "70-79", "80-99", "100 (entry)", "101+ (malus)"],
)
VEHICLE_POWER_BANDS = (
    [5, 7, 9, 200],
    ["4-5", "6-7", "8-9", "10+"],
)

GLM_FACTORS = [
    "driver_age_band",
    "vehicle_age_band",
    "bonus_malus_band",
    "vehicle_power_band",
    "area",
]


def to_bands(values: pd.Series, upper_edges: list[float], labels: list[str]) -> pd.Series:
    """Cut a numeric column into labelled bands (an ordered category)."""
    edges = [-float("inf")] + list(upper_edges)
    return pd.cut(values, bins=edges, labels=labels, right=True)


def add_rating_bands(policies: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the table with the banded GLM factors added."""
    banded = policies.copy()
    banded["driver_age_band"] = to_bands(policies["DrivAge"], *DRIVER_AGE_BANDS)
    banded["vehicle_age_band"] = to_bands(policies["VehAge"], *VEHICLE_AGE_BANDS)
    banded["bonus_malus_band"] = to_bands(policies["BonusMalus"], *BONUS_MALUS_BANDS)
    banded["vehicle_power_band"] = to_bands(policies["VehPower"], *VEHICLE_POWER_BANDS)
    banded["area"] = policies["Area"]  # already six density bands, A (rural) to F (city centre)
    return banded
