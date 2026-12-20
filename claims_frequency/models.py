"""The two frequency models.

Both predict claim frequency (claims per policy-year) for each policy.

Model A, the Poisson GLM, is the actuarial standard. It multiplies a base
frequency by one factor per rating band:

    frequency = base x (driver age factor) x (vehicle age factor) x ...

Those factors are called relativities, and you can print them in a table and
explain every one to a regulator.

Model B, gradient boosting, builds a few hundred small decision trees, each
one correcting the mistakes of the ones before. It finds bands and
combinations of factors by itself, but there is no table of factors to read.

How exposure enters
-------------------
A policy in force for half a year should expect half the claims. The two
libraries handle that differently, but the result is the same model:

- GLM (statsmodels): the target is the claim COUNT and log(exposure) is added
  as an "offset", a term whose coefficient is fixed at 1. Since the model
  works on a log scale, that is the same as: expected claims = exposure x
  frequency.
- Boosting (scikit-learn): there is no offset option, so the target is the
  observed FREQUENCY (claims / exposure) and each policy is weighted by its
  exposure. For a Poisson model this gives the same fit as the offset form.
  tests/test_models.py checks that on a small example.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingRegressor


def base_levels(train: pd.DataFrame, factors: list[str], exposure: str = "Exposure") -> dict:
    """Pick the base level of each factor: the band with the most exposure.

    Every relativity is quoted against its factor's base level, which has
    relativity 1.00. Using the biggest band is the pricing convention because
    it makes the base the best-estimated, most typical customer.
    """
    return {
        factor: train.groupby(factor, observed=True)[exposure].sum().idxmax()
        for factor in factors
    }


def design_matrix(policies: pd.DataFrame, factors: list[str], base: dict) -> pd.DataFrame:
    """Turn banded factors into the 0/1 columns a GLM is fitted on.

    One column per band, named like "driver_age_band: 18-20", holding 1 if the
    policy is in that band. The base band of each factor gets no column: a
    policy in the base band has zeros everywhere, so it is priced at the
    intercept alone.
    """
    columns = {"intercept": np.ones(len(policies))}
    for factor in factors:
        for level in policies[factor].cat.categories:
            if level == base[factor]:
                continue
            columns[f"{factor}: {level}"] = (policies[factor] == level).astype(float).to_numpy()
    return pd.DataFrame(columns, index=policies.index)


def fit_glm(
    train: pd.DataFrame,
    factors: list[str],
    base: dict,
    claims: str = "ClaimNb",
    exposure: str = "Exposure",
):
    """Fit the Poisson GLM: claim counts with a log-exposure offset.

    Why Poisson and not ordinary linear regression? Claim counts are whole
    numbers, never negative, and almost always zero. A straight-line model
    can predict negative claims and assumes the same scatter around every
    prediction. The Poisson model works on a log scale, so predictions are
    always positive and effects multiply, and it expects more scatter where
    more claims are expected, which is how counts behave.
    """
    model = sm.GLM(
        train[claims],
        design_matrix(train, factors, base),
        family=sm.families.Poisson(),
        offset=np.log(train[exposure]),
    )
    return model.fit()


def predict_glm(result, policies: pd.DataFrame, factors: list[str], base: dict) -> np.ndarray:
    """Predicted claims per policy-year for each policy.

    Written out by hand to show there is no magic: add up the coefficients of
    the bands the policy falls in, then undo the log.
    """
    design = design_matrix(policies, factors, base)[result.params.index]
    return np.exp(design.to_numpy() @ result.params.to_numpy())


def relativities_table(
    result,
    train: pd.DataFrame,
    base: dict,
    claims: str = "ClaimNb",
    exposure: str = "Exposure",
) -> pd.DataFrame:
    """The fitted GLM as a rating table.

    relativity = exp(coefficient): the multiple of the base band's frequency.
    1.50 means 50% more claims per year than the base band, all else equal.
    `low` and `high` are the 95% confidence interval; if it straddles 1.00 the
    data cannot tell that band apart from the base.

    `one_way` is the simple comparison for contrast: the band's raw claim
    frequency divided by the base band's, with nothing held equal. Where it
    differs a lot from `relativity`, another factor is doing the explaining.
    """
    intervals = np.exp(result.conf_int())
    rows = []
    for factor, base_level in base.items():
        totals = train.groupby(factor, observed=True)[[claims, exposure]].sum()
        share = totals[exposure] / train[exposure].sum()
        raw_frequency = totals[claims] / totals[exposure]
        for level in train[factor].cat.categories:
            name = f"{factor}: {level}"
            is_base = level == base_level
            rows.append(
                {
                    "factor": factor,
                    "level": level,
                    "exposure_share": share.get(level, 0.0),
                    "one_way": raw_frequency.get(level, np.nan) / raw_frequency[base_level],
                    "relativity": 1.0 if is_base else float(np.exp(result.params[name])),
                    "low": 1.0 if is_base else float(intervals.loc[name, 0]),
                    "high": 1.0 if is_base else float(intervals.loc[name, 1]),
                    "base": is_base,
                }
            )
    return pd.DataFrame(rows)


def base_frequency(result) -> float:
    """Claims per year for a policy in the base band of every factor."""
    return float(np.exp(result.params["intercept"]))


def fit_boosting(
    train: pd.DataFrame,
    features: list[str],
    claims: str = "ClaimNb",
    exposure: str = "Exposure",
    seed: int = 0,
) -> HistGradientBoostingRegressor:
    """Fit gradient boosting with a Poisson loss on the raw rating factors.

    Target: observed frequency, weighted by exposure (see the module note).
    Settings are scikit-learn's defaults apart from the loss; early stopping
    holds back 10% of the training rows and stops adding trees when the
    score on them stops improving, which guards against memorising noise.
    """
    model = HistGradientBoostingRegressor(
        loss="poisson",
        categorical_features="from_dtype",  # text factors are pandas categories
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
    )
    model.fit(
        train[features],
        train[claims] / train[exposure],
        sample_weight=train[exposure],
    )
    return model


# TODO(you): stretch goal 2. Add an interaction to the GLM where the boosting
# model found a gap. An interaction is just one more 0/1 column, for example
# "vehicle is new AND fuel is regular petrol". The simplest way is a yes/no
# category added to the factor list (see the last cell of the notebook).
# Refit, then check whether the test deviance and the segment chart for that
# group improve. Look for gaps on the training data, not the test set.
