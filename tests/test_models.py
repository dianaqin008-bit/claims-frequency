"""Checks of the GLM helpers on small made-up tables. Not real results."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from claims_frequency.models import (
    base_frequency,
    base_levels,
    design_matrix,
    fit_boosting,
    fit_glm,
    predict_glm,
    relativities_table,
)


def two_band_table() -> pd.DataFrame:
    """Band 'low': 10 claims in 100 policy-years. Band 'high': 30 in 100."""
    rows = []
    for band, claims_per_policy in [("low", [1] * 10 + [0] * 190), ("high", [1] * 30 + [0] * 170)]:
        for claims in claims_per_policy:
            rows.append({"band": band, "ClaimNb": claims, "Exposure": 0.5})
    table = pd.DataFrame(rows)
    table["band"] = pd.Categorical(table["band"], categories=["low", "high"])
    return table


def test_base_level_is_the_band_with_most_exposure():
    table = pd.DataFrame(
        {
            "band": pd.Categorical(["a", "b", "b"], categories=["a", "b"]),
            "Exposure": [1.0, 0.4, 0.4],
        }
    )
    assert base_levels(table, ["band"]) == {"band": "a"}


def test_design_matrix_has_no_column_for_the_base_band():
    table = two_band_table()
    design = design_matrix(table, ["band"], {"band": "low"})
    assert list(design.columns) == ["intercept", "band: high"]
    assert design["band: high"].sum() == 200  # the 200 'high' policies


def test_glm_with_one_factor_reproduces_each_bands_frequency():
    # With a single factor the GLM has nothing to trade off, so the fitted
    # frequency of each band is simply its claims / exposure: 0.10 and 0.30.
    table = two_band_table()
    base = {"band": "low"}
    result = fit_glm(table, ["band"], base)

    assert base_frequency(result) == pytest.approx(0.10, rel=1e-6)
    relativities = relativities_table(result, table, base).set_index("level")
    assert relativities.loc["low", "relativity"] == 1.0
    assert relativities.loc["high", "relativity"] == pytest.approx(3.0, rel=1e-6)
    assert relativities.loc["high", "one_way"] == pytest.approx(3.0)
    assert relativities.loc["high", "low"] < 3.0 < relativities.loc["high", "high"]
    assert relativities["exposure_share"].sum() == pytest.approx(1.0)


def test_glm_prediction_is_frequency_per_year_not_per_policy():
    table = two_band_table()
    base = {"band": "low"}
    result = fit_glm(table, ["band"], base)
    predicted = predict_glm(result, table, ["band"], base)
    # Every policy has half a year of exposure, yet predictions are per year.
    assert predicted[0] == pytest.approx(0.10, rel=1e-6)
    assert predicted[-1] == pytest.approx(0.30, rel=1e-6)
    # Expected claims (prediction x exposure) add up to the actual 40 claims.
    assert (predicted * table["Exposure"]).sum() == pytest.approx(40.0, rel=1e-6)


def test_offset_on_counts_equals_exposure_weights_on_frequency():
    # The two ways of handling exposure described in models.py give the same
    # Poisson fit. Made-up data with unequal exposures.
    rng = np.random.default_rng(1)
    n = 400
    exposure = rng.uniform(0.1, 1.0, n)
    flag = rng.integers(0, 2, n).astype(float)
    claims = rng.poisson(exposure * 0.2 * np.exp(0.7 * flag))
    design = pd.DataFrame({"intercept": 1.0, "flag": flag})

    with_offset = sm.GLM(
        claims, design, family=sm.families.Poisson(), offset=np.log(exposure)
    ).fit()
    with_weights = sm.GLM(
        claims / exposure, design, family=sm.families.Poisson(), var_weights=exposure
    ).fit()
    assert np.allclose(with_offset.params, with_weights.params, atol=1e-8)


def test_boosting_predicts_positive_frequencies_near_the_overall_level():
    rng = np.random.default_rng(2)
    n = 2000
    table = pd.DataFrame(
        {
            "age": rng.integers(18, 80, n),
            "fuel": pd.Categorical(rng.choice(["diesel", "regular"], n)),
            "Exposure": rng.uniform(0.1, 1.0, n),
        }
    )
    table["ClaimNb"] = rng.poisson(table["Exposure"] * 0.3)
    model = fit_boosting(table, ["age", "fuel"])
    predicted = model.predict(table[["age", "fuel"]])
    assert (predicted > 0).all()
    actual = table["ClaimNb"].sum() / table["Exposure"].sum()
    assert (predicted * table["Exposure"]).sum() / table["Exposure"].sum() == pytest.approx(
        actual, rel=0.1
    )
