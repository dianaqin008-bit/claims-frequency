"""The measurements: exposure-weighted frequency, Poisson deviance, lift.

Everything here works on plain columns of claims, exposure and predicted
frequency, so each function can be checked by hand on three or four rows
(see tests/test_metrics.py).

Frequency always means claims per policy-year:

    frequency = total claims / total exposure in years

It is NOT the average of each policy's own claims / exposure. A policy in
force for one month with one claim would count as "12 claims a year" in that
average and swamp everything else.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd


def claim_frequency(claims, exposure) -> float:
    """Claims per policy-year for a group of policies."""
    total_exposure = float(np.sum(exposure))
    if total_exposure <= 0:
        raise ValueError("total exposure must be positive")
    return float(np.sum(claims)) / total_exposure


def poisson_deviance(claims, exposure, predicted_frequency) -> float:
    """Mean Poisson deviance per policy-year. Lower is better; 0 is perfect.

    For one policy with n claims and e years of exposure, a model that
    predicts frequency f expects m = e * f claims. The deviance of that
    policy is

        2 * ( n * ln(n / m) - (n - m) )        with n * ln(n / m) = 0 when n = 0

    It is zero when the expected count equals the actual count and grows as
    they move apart. It is the Poisson version of squared error: it punishes
    a miss of 0.2 claims much harder when 0.05 were expected than when 2 were.
    The function adds this up over all policies and divides by total exposure.
    """
    claims = np.asarray(claims, dtype=float)
    exposure = np.asarray(exposure, dtype=float)
    expected = exposure * np.asarray(predicted_frequency, dtype=float)
    if np.any(expected <= 0):
        raise ValueError("predicted frequency and exposure must be positive")

    # n * ln(n / m), written so that policies with no claims contribute 0
    # instead of asking numpy for ln(0).
    log_term = np.zeros_like(claims)
    has_claims = claims > 0
    log_term[has_claims] = claims[has_claims] * np.log(
        claims[has_claims] / expected[has_claims]
    )
    per_policy = 2 * (log_term - (claims - expected))
    return float(per_policy.sum() / exposure.sum())


def frequency_by_segment(
    policies: pd.DataFrame,
    by: str | list[str],
    predicted_columns: list[str],
    claims: str = "ClaimNb",
    exposure: str = "Exposure",
) -> pd.DataFrame:
    """Actual and predicted claim frequency for each segment.

    One row per segment with:

    - exposure, claims          totals for the segment
    - actual                    claims / exposure
    - <model>                   predicted claims / exposure, for each column
                                named in `predicted_columns` (these hold each
                                policy's predicted frequency per year)
    - <model>_ratio             actual / predicted. Above 1 means the model
                                expected too few claims, so the segment is
                                underpriced; below 1 means overpriced.
    - noise                     roughly how far `actual` can move by chance,
                                as a share of itself: 2 / sqrt(claims). With
                                100 claims that is 20%, so a ratio between
                                0.8 and 1.2 proves nothing.
    """
    work = policies[[claims, exposure]].copy()
    work.columns = ["claims", "exposure"]
    for column in predicted_columns:
        # predicted frequency x exposure = the claims the model expected
        work[column] = policies[column] * policies[exposure]
    keys = [by] if isinstance(by, str) else list(by)
    for key in keys:
        work[key] = policies[key]

    table = work.groupby(keys, observed=True).sum()
    table["actual"] = table["claims"] / table["exposure"]
    for column in predicted_columns:
        table[column] = table[column] / table["exposure"]
        table[f"{column}_ratio"] = table["actual"] / table[column]
    # A Poisson count of n has standard deviation sqrt(n); two of those is a
    # rough 95% range. Segments with no claims get an infinite (useless) range.
    table["noise"] = 2 / np.sqrt(table["claims"].where(table["claims"] > 0))
    table["noise"] = table["noise"].fillna(np.inf)
    return table


def lift_table(
    claims,
    exposure,
    predicted_frequency,
    groups: int = 10,
) -> pd.DataFrame:
    """Sort policies from lowest to highest predicted risk and cut into groups.

    Each group holds (as near as possible) the same exposure, so group 1 is
    the tenth of the book the model thinks is safest and group 10 the tenth
    it thinks is riskiest. A good model shows actual frequency climbing
    steeply from group 1 to group 10 and sitting close to its predictions.
    """
    table = pd.DataFrame(
        {
            "claims": np.asarray(claims, dtype=float),
            "exposure": np.asarray(exposure, dtype=float),
            "predicted_frequency": np.asarray(predicted_frequency, dtype=float),
        }
    ).sort_values("predicted_frequency", kind="stable")

    # Where each policy sits along the sorted book, measured in exposure
    # (0 = safest end, 1 = riskiest end), taken at the policy's midpoint.
    position = (table["exposure"].cumsum() - table["exposure"] / 2) / table["exposure"].sum()
    table["group"] = np.minimum((position * groups).astype(int), groups - 1) + 1
    table["expected_claims"] = table["predicted_frequency"] * table["exposure"]

    out = table.groupby("group")[["exposure", "claims", "expected_claims"]].sum()
    out["actual"] = out["claims"] / out["exposure"]
    out["predicted"] = out["expected_claims"] / out["exposure"]
    return out.drop(columns="expected_claims")


def largest_gaps(
    policies: pd.DataFrame,
    factors: list[str],
    model: str,
    other_models: list[str] | None = None,
    min_claims: int = 150,
    top: int | None = 10,
) -> pd.DataFrame:
    """Search every factor, and every pair of factors, for the segments
    where `model` is furthest from what actually happened.

    "Furthest" is measured against chance, not in raw percent, so that a tiny
    segment with a wild ratio does not top the list:

        z = (actual claims - expected claims) / sqrt(expected claims)

    If claims are Poisson, sqrt(expected) is one standard deviation, so z is
    "how many standard deviations of bad luck would explain this gap".
    Beyond about 3 either way, luck is a poor explanation. Positive z means
    more claims than the model expected (underpriced).

    Segments with fewer than `min_claims` actual claims are skipped.
    `top` is how many rows to return; None returns every segment checked.
    """
    columns = [model] + list(other_models or [])
    found = []
    for by in [[f] for f in factors] + [list(pair) for pair in combinations(factors, 2)]:
        table = frequency_by_segment(policies, by, columns).reset_index()
        labels = [
            " & ".join(f"{name} = {row[name]}" for name in by)
            for _, row in table.iterrows()
        ]
        table = table.drop(columns=by)
        table["segment"] = labels
        found.append(table)
    gaps = pd.concat(found, ignore_index=True)
    gaps = gaps[gaps["claims"] >= min_claims].copy()

    expected = gaps[model] * gaps["exposure"]
    gaps["z"] = (gaps["claims"] - expected) / np.sqrt(expected)
    order = gaps["z"].abs().sort_values(ascending=False).index
    keep = ["segment", "exposure", "claims", "actual"]
    keep += columns + [f"{c}_ratio" for c in columns] + ["z"]
    return gaps.loc[order, keep].head(top).reset_index(drop=True)
