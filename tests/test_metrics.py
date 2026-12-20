"""Checks of the measurements on tiny examples worked out by hand.

All numbers in this file are made up for testing. None of them are results.
"""

import math

import numpy as np
import pandas as pd
import pytest

from claims_frequency.metrics import (
    claim_frequency,
    frequency_by_segment,
    largest_gaps,
    lift_table,
    poisson_deviance,
)


def test_claim_frequency_is_total_claims_over_total_exposure():
    # 1 claim in half a year and 0 claims in a year and a half: 1 claim in
    # 2 policy-years. The naive average of (2 per year, 0 per year) would be 1.
    assert claim_frequency([1, 0], [0.5, 1.5]) == pytest.approx(0.5)


def test_claim_frequency_rejects_zero_exposure():
    with pytest.raises(ValueError):
        claim_frequency([0], [0.0])


def test_poisson_deviance_matches_hand_calculation():
    # Policy 1: 0 claims, 0.5 expected -> 2 * (0 - (0 - 0.5))        = 1.0
    # Policy 2: 2 claims, 1.0 expected -> 2 * (2 ln 2 - (2 - 1))     = 0.772589
    # Both have one year of exposure, so the mean is 1.772589 / 2.
    deviance = poisson_deviance([0, 2], [1, 1], [0.5, 1.0])
    assert deviance == pytest.approx((1.0 + 2 * (2 * math.log(2) - 1)) / 2)
    assert deviance == pytest.approx(0.886294, abs=1e-6)


def test_poisson_deviance_uses_exposure():
    # One policy, half a year, 1 claim, predicted 1 claim per year.
    # Expected count is 0.5: 2 * (1 ln(1 / 0.5) - (1 - 0.5)) = 0.386294,
    # divided by 0.5 years of exposure = 0.772589 per policy-year.
    assert poisson_deviance([1], [0.5], [1.0]) == pytest.approx(0.772589, abs=1e-6)


def test_poisson_deviance_is_zero_for_a_perfect_prediction():
    assert poisson_deviance([1, 2], [1, 1], [1.0, 2.0]) == pytest.approx(0.0)


def test_poisson_deviance_agrees_with_scikit_learn():
    from sklearn.metrics import mean_poisson_deviance

    claims = np.array([0, 1, 0, 2, 0, 1])
    exposure = np.array([1.0, 0.5, 0.25, 1.0, 0.8, 0.1])
    predicted = np.array([0.05, 0.3, 0.1, 0.6, 0.2, 0.15])
    theirs = mean_poisson_deviance(claims / exposure, predicted, sample_weight=exposure)
    assert poisson_deviance(claims, exposure, predicted) == pytest.approx(theirs)


def test_poisson_deviance_rejects_non_positive_predictions():
    with pytest.raises(ValueError):
        poisson_deviance([1], [1.0], [0.0])


# Three made-up policies in two segments, used by the next tests.
POLICIES = pd.DataFrame(
    {
        "segment": ["A", "A", "B"],
        "ClaimNb": [1, 0, 2],
        "Exposure": [0.5, 1.5, 1.0],
        "model": [0.2, 0.4, 1.0],  # predicted claims per policy-year
    }
)


def test_frequency_by_segment_weights_by_exposure():
    table = frequency_by_segment(POLICIES, "segment", ["model"])

    # Segment A: 1 claim over 2.0 policy-years.
    assert table.loc["A", "exposure"] == pytest.approx(2.0)
    assert table.loc["A", "claims"] == 1
    assert table.loc["A", "actual"] == pytest.approx(0.5)
    # Expected claims 0.2 * 0.5 + 0.4 * 1.5 = 0.7, over 2.0 policy-years.
    assert table.loc["A", "model"] == pytest.approx(0.35)
    assert table.loc["A", "model_ratio"] == pytest.approx(0.5 / 0.35)

    # Segment B: 2 claims in 1 policy-year against 1 predicted.
    assert table.loc["B", "actual"] == pytest.approx(2.0)
    assert table.loc["B", "model_ratio"] == pytest.approx(2.0)


def test_frequency_by_segment_noise_is_two_over_root_claims():
    table = frequency_by_segment(POLICIES, "segment", ["model"])
    assert table.loc["A", "noise"] == pytest.approx(2.0)  # 1 claim
    assert table.loc["B", "noise"] == pytest.approx(2 / math.sqrt(2))  # 2 claims


def test_frequency_by_segment_handles_two_factors_and_empty_segments():
    policies = POLICIES.assign(fuel=["diesel", "regular", "diesel"])
    table = frequency_by_segment(policies, ["segment", "fuel"], ["model"])
    assert table.loc[("A", "diesel"), "actual"] == pytest.approx(2.0)
    # No claims: frequency 0 and a noise range that says "tells you nothing".
    assert table.loc[("A", "regular"), "actual"] == 0
    assert np.isinf(table.loc[("A", "regular"), "noise"])


def test_lift_table_sorts_by_prediction_and_splits_exposure_equally():
    # Sorted by prediction: 0.1 (3 years, 0 claims) | 0.2, 0.3, 0.4 (1 year
    # each; 1, 0 and 2 claims). Half the exposure (3 of 6 years) per group.
    table = lift_table(
        claims=[2, 0, 0, 1],
        exposure=[1, 3, 1, 1],
        predicted_frequency=[0.4, 0.1, 0.3, 0.2],
        groups=2,
    )
    assert list(table.index) == [1, 2]
    assert table.loc[1, "exposure"] == pytest.approx(3.0)
    assert table.loc[1, "actual"] == pytest.approx(0.0)
    assert table.loc[1, "predicted"] == pytest.approx(0.1)
    assert table.loc[2, "exposure"] == pytest.approx(3.0)
    assert table.loc[2, "actual"] == pytest.approx(1.0)  # 3 claims in 3 years
    assert table.loc[2, "predicted"] == pytest.approx(0.3)  # (0.2 + 0.3 + 0.4) / 3


def test_largest_gaps_ranks_by_distance_from_expected_in_standard_deviations():
    # Segment A: 100 expected, 130 actual -> z = 30 / 10 = +3.0
    # Segment B: 400 expected, 380 actual -> z = -20 / 20 = -1.0
    policies = pd.DataFrame(
        {
            "segment": ["A", "B"],
            "ClaimNb": [130, 380],
            "Exposure": [1000.0, 1000.0],
            "model": [0.1, 0.4],
        }
    )
    gaps = largest_gaps(policies, ["segment"], "model", min_claims=1)
    assert list(gaps["segment"]) == ["segment = A", "segment = B"]
    assert gaps.loc[0, "z"] == pytest.approx(3.0)
    assert gaps.loc[1, "z"] == pytest.approx(-1.0)
    assert gaps.loc[0, "model_ratio"] == pytest.approx(1.3)

    # A minimum claim count drops small segments.
    assert len(largest_gaps(policies, ["segment"], "model", min_claims=200)) == 1
