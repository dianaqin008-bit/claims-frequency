"""Checks of the cleaning rules, the split and the rating bands. Made-up rows."""

import pandas as pd
import pytest

from claims_frequency.data import clean_policies, split_train_test
from claims_frequency.features import (
    BONUS_MALUS_BANDS,
    DRIVER_AGE_BANDS,
    VEHICLE_AGE_BANDS,
    add_rating_bands,
    to_bands,
)

# Same columns and quirks as the real file (quoted fuel type, float IDs).
RAW = pd.DataFrame(
    {
        "IDpol": [1.0, 2.0, 3.0, 4.0],
        "ClaimNb": [0, 1, 16, 4],
        "Exposure": [0.5, 1.0, 2.01, 0.25],
        "Area": ["A", "C", "F", "C"],
        "VehPower": [4, 6, 9, 12],
        "VehAge": [0, 1, 10, 30],
        "DrivAge": [18, 21, 50, 71],
        "BonusMalus": [100, 50, 59, 125],
        "VehBrand": ["B12", "B1", "B2", "B12"],
        "VehGas": ["'Regular'", "'Diesel'", "'Regular'", "'Diesel'"],
        "Density": [10, 300, 27000, 250],
        "Region": ["R24", "R82", "R11", "R24"],
    }
)


def test_cleaning_caps_claims_and_exposure_and_leaves_the_rest():
    clean = clean_policies(RAW)
    assert list(clean["ClaimNb"]) == [0, 1, 4, 4]
    assert list(clean["Exposure"]) == [0.5, 1.0, 1.0, 0.25]
    assert list(clean["VehGas"]) == ["Regular", "Diesel", "Regular", "Diesel"]
    assert RAW.loc[2, "ClaimNb"] == 16  # the input table is not changed


def test_split_is_reproducible_and_does_not_overlap():
    policies = pd.DataFrame({"IDpol": range(100)})
    train, test = split_train_test(policies, test_share=0.25, seed=42)
    again_train, again_test = split_train_test(policies, test_share=0.25, seed=42)

    assert len(test) == 25 and len(train) == 75
    assert set(train["IDpol"]).isdisjoint(test["IDpol"])
    assert list(test["IDpol"]) == list(again_test["IDpol"])


@pytest.mark.parametrize(
    "bands, value, expected",
    [
        (DRIVER_AGE_BANDS, 20, "18-20"),
        (DRIVER_AGE_BANDS, 21, "21-25"),
        (DRIVER_AGE_BANDS, 50, "41-50"),
        (DRIVER_AGE_BANDS, 100, "71+"),
        (VEHICLE_AGE_BANDS, 0, "0 (new)"),
        (VEHICLE_AGE_BANDS, 1, "1-4"),
        (BONUS_MALUS_BANDS, 50, "50 (best)"),
        (BONUS_MALUS_BANDS, 99, "80-99"),
        (BONUS_MALUS_BANDS, 100, "100 (entry)"),
        (BONUS_MALUS_BANDS, 101, "101+ (malus)"),
    ],
)
def test_band_edges(bands, value, expected):
    assert to_bands(pd.Series([value]), *bands).iloc[0] == expected


def test_add_rating_bands_adds_the_five_glm_factors():
    banded = add_rating_bands(clean_policies(RAW))
    assert list(banded["driver_age_band"]) == ["18-20", "21-25", "41-50", "71+"]
    assert list(banded["vehicle_power_band"]) == ["4-5", "6-7", "8-9", "10+"]
    assert list(banded["area"]) == ["A", "C", "F", "C"]
    assert not banded[["vehicle_age_band", "bonus_malus_band"]].isna().any().any()
