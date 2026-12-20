"""Load and clean the French motor claims dataset (freMTPL2freq).

Each row is one motor third-party liability policy:

- ClaimNb    number of claims during the time the policy was in force
- Exposure   how long the policy was in force, in years (0.5 = six months)
- the rest   rating factors: driver age, vehicle age, bonus-malus, and so on

Source: OpenML data id 41214, licence CC0 as stated on OpenML.
https://www.openml.org/d/41214
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

OPENML_DATA_ID = 41214
MAX_CLAIMS = 4  # see clean_policies
MAX_EXPOSURE = 1.0  # one year

RATING_FACTORS = [
    "Area",
    "VehPower",
    "VehAge",
    "DrivAge",
    "BonusMalus",
    "VehBrand",
    "VehGas",
    "Density",
    "Region",
]
CATEGORICAL_FACTORS = ["Area", "VehBrand", "VehGas", "Region"]


def load_policies(raw_dir: str | Path = "data/raw") -> pd.DataFrame:
    """Return the raw policy table, downloading it only the first time.

    The first call downloads from OpenML (about 7 MB) and saves a parquet copy
    in `raw_dir`. Later calls read that copy, so the notebook runs offline.
    """
    raw_dir = Path(raw_dir)
    cached = raw_dir / "freMTPL2freq.parquet"
    if cached.exists():
        return pd.read_parquet(cached)

    from sklearn.datasets import fetch_openml  # imported here: only needed once

    raw_dir.mkdir(parents=True, exist_ok=True)
    policies = fetch_openml(
        data_id=OPENML_DATA_ID, as_frame=True, data_home=str(raw_dir)
    ).frame
    policies.to_parquet(cached)
    return policies


def clean_policies(raw: pd.DataFrame) -> pd.DataFrame:
    """Apply three simple, stated cleaning rules. Returns a new table.

    1. Claim counts above 4 are set to 4. A handful of policies show 5 to 16
       claims in under a year, which looks like a data error or fraud, and a
       few such rows would otherwise pull whole segments around.
    2. Exposure above 1 year is set to 1. These are annual policies, so more
       than a year in force is a recording error.
    3. Text columns are tidied (the fuel type arrives wrapped in quote marks)
       and stored as categories, which the boosting model needs.

    Rules 1 and 2 are the usual convention in published work on this dataset.
    """
    policies = raw.copy()
    policies["ClaimNb"] = policies["ClaimNb"].clip(upper=MAX_CLAIMS).astype(int)
    policies["Exposure"] = policies["Exposure"].clip(upper=MAX_EXPOSURE)
    for column in CATEGORICAL_FACTORS:
        tidy = policies[column].astype(str).str.strip("'")
        policies[column] = pd.Categorical(tidy, categories=sorted(tidy.unique()))
    policies["IDpol"] = policies["IDpol"].astype(int)
    return policies


def split_train_test(
    policies: pd.DataFrame, test_share: float = 0.25, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Randomly split policies into a training set and a held-out test set.

    The models only ever see the training set. Every result in the report is
    measured on the test set, so a model cannot look good just by memorising.
    The fixed seed makes the split identical on every run.
    """
    test = policies.sample(frac=test_share, random_state=seed)
    train = policies.drop(index=test.index)
    return train, test


# TODO(you): stretch goal 1. Add a `load_claim_amounts()` for the severity
# table freMTPL2sev (OpenML data id 41215: one row per claim, with IDpol and
# ClaimAmount). Join it to the policies on IDpol to get the total claim cost
# per policy. Pure premium = frequency x average severity.
