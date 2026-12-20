# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Claims Frequency: which drivers does a simple pricing model misprice?
#
# **The question.** A motor insurer has to guess, for every policy, how many
# claims it will produce. The standard tool is a Poisson GLM, a model simple
# enough to print as a table of rating factors. This notebook builds a small
# one, then asks: *for which groups of drivers is it wrong, and does a
# machine-learning model (gradient boosting) find those groups?*
#
# A group the model undercharges loses money; a group it overcharges leaves
# for a competitor. Finding those groups is day-to-day work for a pricing
# analyst.
#
# **How to read this notebook.** Every code cell is followed by a short note
# on what it shows. The numbers quoted in the notes come from the run on
# 2026-12-20 (seed 42). If you change a band, the seed or a setting, re-run
# and re-check the notes against the new output.

# %%
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import display

# The notebook lives in notebooks/; the package and data live one level up.
ROOT = Path.cwd() if (Path.cwd() / "claims_frequency").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT))

from claims_frequency import charts
from claims_frequency.data import (
    RATING_FACTORS,
    clean_policies,
    load_policies,
    split_train_test,
)
from claims_frequency.features import GLM_FACTORS, add_rating_bands
from claims_frequency.metrics import (
    claim_frequency,
    frequency_by_segment,
    largest_gaps,
    lift_table,
    poisson_deviance,
)
from claims_frequency.models import (
    base_frequency,
    base_levels,
    fit_boosting,
    fit_glm,
    predict_glm,
    relativities_table,
)

FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)
charts.use_report_style()
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 80)

# %% [markdown]
# ## 1. The data
#
# `freMTPL2freq` is a French motor third-party liability portfolio: one row
# per policy, with the number of claims and the rating factors an insurer
# would know when quoting. It is published on OpenML (data id 41214) under a
# CC0 licence, and comes from the R package CASdatasets (Dutang and
# Charpentier). The first run downloads it and saves a copy in `data/raw/`;
# later runs read the copy.

# %%
raw = load_policies(ROOT / "data" / "raw")
print(f"{len(raw):,} policies, {raw.shape[1]} columns")
raw.head()

# %% [markdown]
# | Column | Meaning |
# |---|---|
# | `ClaimNb` | Number of claims while the policy was in force |
# | `Exposure` | How long the policy was in force, in years |
# | `DrivAge` | Driver's age in years |
# | `VehAge` | Vehicle's age in years |
# | `VehPower` | Vehicle power, as an ordered class from 4 to 15 |
# | `BonusMalus` | French no-claims scale: 100 at entry, down to 50 after claim-free years, above 100 after at-fault claims |
# | `Area`, `Density` | Density of the driver's town: `Area` is `Density` (people per km²) cut into six bands, A to F |
# | `VehBrand`, `VehGas`, `Region` | Vehicle brand (coded), fuel, and French region (coded) |

# %% [markdown]
# ## 2. Exposure: why we model claims *per year*
#
# A policy in force for six months has half the chance to produce a claim of
# the same policy in force for a year. So raw claim counts are not
# comparable between policies. The fair measure is **claim frequency**:
#
# > frequency = total claims ÷ total exposure in years
#
# Exposure matters a lot here because most policies were not in force for a
# full year.

# %%
raw["Exposure"].describe().round(3).to_frame().T

# %% [markdown]
# The median policy was in force for about half a year (0.49), and a quarter
# of them for under 0.18 years. Ignoring exposure would treat a two-month
# policy with no claim as evidence of a safe driver, when it is mostly
# evidence of a short policy.

# %% [markdown]
# ## 3. Cleaning: two simple rules
#
# The file has two known oddities.

# %%
print("Policies by number of claims (raw):")
display(raw["ClaimNb"].value_counts().sort_index().to_frame("policies").T)
print(f"Policies with more than 4 claims:        {(raw['ClaimNb'] > 4).sum():,}")
print(f"Policies with exposure above one year:   {(raw['Exposure'] > 1).sum():,}")

policies = add_rating_bands(clean_policies(raw))
portfolio_frequency = claim_frequency(policies["ClaimNb"], policies["Exposure"])
print(f"\nAfter cleaning: {policies['ClaimNb'].sum():,} claims over "
      f"{policies['Exposure'].sum():,.0f} policy-years = "
      f"{portfolio_frequency:.4f} claims per policy-year")

# %% [markdown]
# - **Claim counts above 4 are set to 4.** Nine policies show between 5 and
#   16 claims in under a year. That is more likely a recording problem or
#   fraud than normal driving, and nine rows should not steer a model.
# - **Exposure above one year is set to one.** These are annual policies, so
#   1,224 rows with more than a year in force are recording errors.
#
# Both rules are a common convention in published work on this dataset.
# After cleaning, the book averages about 0.10 claims per policy-year: one
# claim for every ten years of cover.
#
# ## 4. Why a Poisson model and not a straight line?
#
# Look at the claim counts above: about 95% of policies have zero claims,
# most of the rest have one, and the count can never be negative or a
# fraction. Ordinary linear regression is the wrong tool for that:
#
# - it can predict a negative number of claims;
# - it adds effects (young driver: +0.05 claims), where insurance prices
#   multiply them (young driver: ×1.5);
# - it assumes every policy's outcome is equally noisy, but a group
#   expected to have many claims also varies more.
#
# The **Poisson distribution** is the textbook model for "how many times
# did a rare event happen". A Poisson model predicts on a log scale, so
# predictions are always positive and effects multiply, and it expects the
# spread to grow with the mean.

# %% [markdown]
# ## 5. Train and test sets
#
# The models are fitted on 75% of the policies and judged on the other 25%,
# which they never see. A fixed seed makes the split the same on every run.

# %%
train, test = split_train_test(policies, test_share=0.25, seed=42)
train, test = train.copy(), test.copy()

split_summary = pd.DataFrame(
    {
        "policies": [len(train), len(test)],
        "policy_years": [train["Exposure"].sum(), test["Exposure"].sum()],
        "claims": [train["ClaimNb"].sum(), test["ClaimNb"].sum()],
    },
    index=["train", "test"],
)
split_summary["frequency"] = split_summary["claims"] / split_summary["policy_years"]
split_summary.round({"policy_years": 0, "frequency": 4})

# %% [markdown]
# The two sets have almost the same frequency, as a random split should.
# The test set holds about 9,000 claims. That sounds like a lot, but once it
# is cut into segments some pieces have only a few dozen claims, which is
# why every segment chart below carries a whisker showing how far chance
# alone could move the bar.

# %% [markdown]
# ## 6. Model A: a Poisson GLM with hand-built bands
#
# A GLM prices a policy by starting from a base frequency and multiplying by
# one factor for each rating band the policy falls in:
#
# > frequency = base × driver-age factor × vehicle-age factor × bonus-malus factor × power factor × area factor
#
# Those multipliers are called **relativities**. The model needs to be told
# the bands, so `features.py` cuts each factor by hand (driver age into
# eight bands, and so on). Five factors are used; brand, fuel and region are
# deliberately left out to keep the model small.
#
# **Exposure** enters as an *offset*: the model predicts the claim count as
# exposure × frequency, with the exposure part fixed and not estimated.
# `models.py` explains this and the equivalent weighting used for Model B.

# %%
base = base_levels(train, GLM_FACTORS)
glm = fit_glm(train, GLM_FACTORS, base)

relativities = relativities_table(glm, train, base)
print(f"Base frequency (a policy in the base band of every factor): "
      f"{base_frequency(glm):.4f} claims per policy-year")
relativities.round(3)

# %%
fig = charts.relativities_chart(relativities)
fig.savefig(FIGURES / "glm_relativities.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# **Reading the table.** The base policy (driver 41-50, vehicle 1-4 years
# old, bonus-malus 50, power 6-7, area C) is expected to have 0.081 claims a
# year. Every other band is a multiple of that.
#
# - **Bonus-malus is the strongest factor.** Relativities climb steadily
#   from 1.00 at the best level to about 3.8 at the entry level of 100 and
#   about 5.6 for drivers in malus. Past claims predict future claims.
# - **Brand-new vehicles stand out**, at about 3.3 times the frequency of a
#   1-4 year old vehicle. Remember this one; it comes back in section 9.
# - **Driver age looks backwards at first.** The `one_way` column says
#   18-20 year olds have about 2.3 times the raw frequency of 41-50 year
#   olds, yet their GLM relativity is only 1.07, and drivers aged 21-40
#   get relativities *below* 1. The reason is that the GLM measures each
#   factor "all else equal". Young drivers mostly sit at high bonus-malus
#   levels, and the bonus-malus factor already charges them for it. What is
#   left for age itself is small.
# - **Power and area matter little** once the other factors are in: all of
#   their relativities are within about 15% of 1.
#
# A dot whose line crosses the dashed 1× line cannot be told apart from the
# base band with this much data.

# %% [markdown]
# ## 7. Model B: gradient boosting on the raw factors
#
# Gradient boosting builds many small decision trees one after another.
# Each tree looks at where the model so far is wrong and corrects a little
# of it. Nobody tells it the bands: it chooses its own cut points, and it
# can treat a combination (say, new vehicle *and* petrol) differently from
# the two parts taken separately. The price is that there is no rating
# table to print.
#
# It gets all nine raw factors, including brand, fuel and region, which the
# GLM does not have. So this is not a like-for-like contest: it compares a
# small model an analyst can explain line by line with a flexible model fed
# everything. The loss is Poisson, the target is observed frequency, and
# each policy is weighted by its exposure. Settings are scikit-learn's
# defaults; nothing was tuned. All 508,510 training rows are used, since
# the fit takes a few seconds.

# %%
boosting = fit_boosting(train, RATING_FACTORS, seed=0)
print(f"Trees built: {boosting.n_iter_}")

# Each model's predicted claims per policy-year, for every test policy.
test["glm"] = predict_glm(glm, test, GLM_FACTORS, base)
test["boosting"] = boosting.predict(test[RATING_FACTORS])
test["baseline"] = claim_frequency(train["ClaimNb"], train["Exposure"])

# %% [markdown]
# ## 8. Which model predicts better overall?
#
# The yardstick is **mean Poisson deviance**. For each policy it compares
# the claims that happened with the claims the model expected, and gives a
# penalty that is zero for a perfect match and grows as they move apart. It
# plays the role that squared error plays in ordinary regression, but
# scaled for counts: missing by 0.2 claims is a bigger mistake when 0.05
# were expected than when 2 were. The penalties are added up and divided by
# total exposure. **Lower is better.**
#
# The **baseline** is the dumbest possible model: every policy gets the
# training set's average frequency. A model has to beat that to be worth
# anything.

# %%
scores = []
for name, column in [
    ("Baseline (one frequency for all)", "baseline"),
    ("Model A: Poisson GLM", "glm"),
    ("Model B: gradient boosting", "boosting"),
]:
    scores.append(
        {
            "model": name,
            "mean_poisson_deviance": poisson_deviance(test["ClaimNb"], test["Exposure"], test[column]),
            "predicted_frequency": claim_frequency(test[column] * test["Exposure"], test["Exposure"]),
        }
    )
scores = pd.DataFrame(scores).set_index("model")
scores["improvement_vs_baseline_%"] = 100 * (1 - scores["mean_poisson_deviance"] / scores["mean_poisson_deviance"].iloc[0])
print(f"Actual test frequency: {claim_frequency(test['ClaimNb'], test['Exposure']):.4f}")
scores.round(4)

# %% [markdown]
# On the test set the GLM lowers the deviance by about 4.9% against the
# baseline and boosting by about 8.1%. Those percentages look small, and
# that is normal for claim frequency: whether one driver has an accident
# this year is mostly luck, and no model can predict luck. All three get
# the *overall* level right (predicted frequency within about 1% of the
# actual 0.101). The models differ in how well they spread
# that total across drivers, which is what the rest of the notebook looks
# at.

# %% [markdown]
# ## 9. Where is the GLM wrong? Actual versus predicted by segment
#
# This is the core of the project. For each segment of the test set we
# compare:
#
# - **actual** frequency: claims ÷ exposure in the segment (grey bar);
# - **predicted** frequency: the claims each model expected ÷ exposure
#   (blue circle for the GLM, orange diamond for boosting).
#
# A marker *below* the top of the bar means the model expected too few
# claims: the segment is **underpriced**. A marker above it means
# overpriced. The thin whisker on each bar is the range chance alone could
# move it (about ±2 ÷ √claims, so ±20% for a segment with 100 claims). A
# marker inside the whisker is not evidence of anything.
#
# ### 9a. By driver age

# %%
MODELS = ["glm", "boosting"]
SHOW = ["exposure", "claims", "actual", "glm", "boosting", "glm_ratio", "boosting_ratio", "noise"]

by_age = frequency_by_segment(test, "driver_age_band", MODELS)
fig = charts.segment_chart(by_age, "Driver age band (years)", "Actual versus predicted claim frequency by driver age")
fig.savefig(FIGURES / "segments_driver_age.png", dpi=150, bbox_inches="tight")
by_age[SHOW].round(3)

# %% [markdown]
# Both models track driver age closely. The largest gap is for 18-20 year
# olds, where both expect about 10% fewer claims than happened, but that
# band has only 176 test claims and the gap is inside its ±15% noise range.
#
# This is not luck on the GLM's part. A Poisson GLM has a built-in
# property: for every band it was given, its predicted claims on the
# training data add up *exactly* to the actual claims. So on new data a GLM
# will look right, give or take noise, whenever you slice by one of its own
# factors. To find its mistakes you have to slice some other way.
#
# ### 9b. By bonus-malus

# %%
by_bonus_malus = frequency_by_segment(test, "bonus_malus_band", MODELS)
fig = charts.segment_chart(by_bonus_malus, "Bonus-malus band", "Actual versus predicted claim frequency by bonus-malus")
fig.savefig(FIGURES / "segments_bonus_malus.png", dpi=150, bbox_inches="tight")
by_bonus_malus[SHOW].round(3)

# %% [markdown]
# Same story: bonus-malus is one of the GLM's own factors, so every band is
# within its noise range for both models.
#
# ### 9c. A first guess at an interaction: young drivers in powerful cars
#
# An **interaction** is when two factors together behave differently from
# what you get by multiplying their separate effects. The GLM above has
# none. A natural guess is that young drivers in powerful cars are worse
# than "young" × "powerful" suggests.

# %%
test["driver_group"] = np.where(test["DrivAge"] <= 25, "Under 26", "26 and over")
by_young_power = frequency_by_segment(test, ["driver_group", "vehicle_power_band"], MODELS)
by_young_power = by_young_power.loc[["Under 26", "26 and over"]]
fig = charts.interaction_chart(
    by_young_power,
    panel_titles={"Under 26": "Drivers under 26", "26 and over": "Drivers 26 and over"},
    x_label="Vehicle power band (class)",
    title="Young drivers by vehicle power: actual versus predicted claim frequency",
)
fig.savefig(FIGURES / "segments_young_by_power.png", dpi=150, bbox_inches="tight")
by_young_power[SHOW].round(3)

# %% [markdown]
# The guess mostly does not hold up. For drivers 26 and over the GLM is
# within about 3% in every power band. For drivers under 26, the two big
# bands (power 4-5 and 6-7) are also within noise. The one visible gap is
# under-26 drivers in power 8-9, where the GLM expected about a third fewer
# claims than happened (boosting about a sixth fewer), but that rests on 69
# claims, with a noise range of ±24%. Under-26 drivers in power 10+ have
# only 26 claims, too few to say anything. So there may be something here,
# but this test set is too small to prove it.
#
# ### 9d. A systematic search
#
# Guessing interactions one at a time is slow. `largest_gaps` checks every
# factor and every pair of factors, including the three the GLM never saw
# (brand, fuel, region), and ranks segments by `z`: the gap between actual
# and GLM-expected claims, measured in standard deviations of chance. Only
# segments with at least 150 test claims are kept.

# %%
SEARCH_FACTORS = GLM_FACTORS + ["VehBrand", "VehGas", "Region"]
gaps = largest_gaps(test, SEARCH_FACTORS, model="glm", other_models=["boosting"], min_claims=150, top=12)
gaps.round(3)

# %% [markdown]
# Because about 500 segments were checked, a few would reach a `z` of 2 or
# 3 by chance alone. The top of this list is far beyond that, at around 10,
# and one theme repeats: **brand-new vehicles**.
#
# - New vehicles running on regular petrol had about 45% *more* claims than
#   the GLM expected (ratio 1.45).
# - New diesel vehicles had about 39% *fewer* (ratio 0.61).
# - New vehicles of brand B12 had about 36% more.
#
# The GLM gives every new vehicle the same ×3.3 factor. The data says that
# factor should be much bigger for some new vehicles and much smaller for
# others. Boosting's ratio for the same segments is close to 1.
#
# A one-line summary of the whole search: how many segments is each model
# off by more than 3 standard deviations?

# %%
all_glm_gaps = largest_gaps(test, SEARCH_FACTORS, model="glm", min_claims=150, top=None)
all_boosting_gaps = largest_gaps(test, SEARCH_FACTORS, model="boosting", min_claims=150, top=None)
print(f"Segments checked (at least 150 test claims): {len(all_glm_gaps)}")
print(f"  GLM off by more than 3 standard deviations:      {(all_glm_gaps['z'].abs() > 3).sum()}")
print(f"  Boosting off by more than 3 standard deviations: {(all_boosting_gaps['z'].abs() > 3).sum()}")
print(f"  Boosting's largest gap: {all_boosting_gaps.loc[0, 'segment']}, z = {all_boosting_gaps.loc[0, 'z']:.1f}")

# %% [markdown]
# Of 498 segments, the GLM is beyond 3 standard deviations in 21 and
# boosting in 5. Pure chance would put about one or two segments there, so
# boosting is not perfect either (its largest gap is one region, at
# z = 4.2), but it has far fewer and smaller misses. The segments overlap,
# so these counts are a rough guide, not a formal test.
#
# The chart below shows the top finding: vehicle age split by fuel.

# %%
by_vehicle_fuel = frequency_by_segment(test, ["VehGas", "vehicle_age_band"], MODELS)
fig = charts.interaction_chart(
    by_vehicle_fuel,
    panel_titles={"Diesel": "Diesel", "Regular": "Regular petrol"},
    x_label="Vehicle age band (years)",
    title="Vehicle age by fuel: actual versus predicted claim frequency",
)
fig.savefig(FIGURES / "segments_vehicle_age_by_fuel.png", dpi=150, bbox_inches="tight")

new_regular = by_vehicle_fuel.loc[("Regular", "0 (new)")]
print(f"New regular-petrol vehicles: {new_regular['exposure'] / test['Exposure'].sum():.1%} of test exposure, "
      f"{new_regular['claims'] / test['ClaimNb'].sum():.1%} of test claims")
by_vehicle_fuel[SHOW].round(3)

# %% [markdown]
# For vehicles one year old and over, both models sit close to the bars
# (the one exception is diesels aged 15+, where both are about 20% low).
# The big problem is in the first bar of each panel. New regular-petrol
# vehicles had 0.47 claims per policy-year against 0.32 expected by the
# GLM; new diesels had 0.18 against 0.30. Boosting is close on both. The
# underpriced group is about 2% of the exposure but nearly 10% of all
# claims, so it is not a rounding error.
#
# The data cannot say *why* new petrol vehicles claim so often, or why
# brand B12 keeps appearing in the same list. That is a question to take to
# underwriting before changing a price.

# %% [markdown]
# ## 10. Lift chart: can each model tell safe from risky?
#
# Sort the test policies from the lowest to the highest predicted
# frequency, cut them into ten groups of equal exposure, and plot the
# actual frequency of each group. A model that separates risks well shows
# bars rising steeply from left to right, with its predictions (the line)
# on top of the bars.

# %%
lift = {
    "glm": lift_table(test["ClaimNb"], test["Exposure"], test["glm"]),
    "boosting": lift_table(test["ClaimNb"], test["Exposure"], test["boosting"]),
}
fig = charts.lift_chart(lift, claim_frequency(test["ClaimNb"], test["Exposure"]))
fig.savefig(FIGURES / "lift_chart.png", dpi=150, bbox_inches="tight")

lift_summary = pd.concat(
    {name: table[["actual", "predicted"]] for name, table in lift.items()}, axis=1
)
for name, table in lift.items():
    print(f"{name}: riskiest group / safest group = "
          f"{table['actual'].iloc[-1] / table['actual'].iloc[0]:.1f}x")
lift_summary.round(3)

# %% [markdown]
# Both models rank risks in the right order. The GLM's actual frequency is
# within about 10% of its own prediction in every group, boosting's within
# about 4%. Boosting also separates the ends further: its
# safest tenth had 0.040 claims per policy-year and its riskiest tenth
# 0.308, a ratio of 7.6. For the GLM the same figures are 0.045 and 0.266,
# a ratio of 5.9. Most of the difference is at the risky end, which fits
# section 9: boosting has found a high-risk pocket the GLM averages away.

# %% [markdown]
# ## 11. What to take from this, and what not to
#
# What the run showed:
#
# - The small GLM gets the overall level and its own five factors right.
# - Its largest errors are not where the first guess looked (young drivers
#   in powerful cars) but in brand-new vehicles, split by fuel and brand.
# - Boosting finds that pocket without being told, and scores better
#   overall (8.1% versus 4.9% deviance improvement over the baseline).
#
# Limits to keep in mind:
#
# - **Not like-for-like.** Boosting was given brand, fuel and region; the
#   GLM was not. Part of the gap is missing factors, not the GLM's form.
# - **One split, no tuning.** A different seed moves the small segments.
#   The whiskers are approximate and assume claims are Poisson.
# - **The search used the test set.** Section 9d looked for gaps in the
#   same data used to score the models. That is fine for a diagnosis. If
#   you then change the GLM to fix those gaps, find them on the training
#   data and keep the test set for the final score.
# - **Frequency only.** Price depends on claim cost too.
# - **French data.** The method carries over to Canadian auto insurance;
#   the numbers do not.

# %% [markdown]
# ## 12. Next steps
#
# `TODO(you)`: write your own conclusions in the README's Findings section.
#
# `TODO(you)` **Stretch 1, severity.** Load `freMTPL2sev` (OpenML data id
# 41215), add up claim amounts per policy, and model average claim cost.
# Pure premium = frequency × severity. Does the new-vehicle pocket also
# have unusual claim sizes? A stub is at the bottom of
# `claims_frequency/data.py`.
#
# `TODO(you)` **Stretch 2, fix the GLM.** Add an interaction for the gap
# found above (for example new vehicle × fuel) as one more 0/1 column, refit,
# and re-run sections 8 to 10. How much of boosting's lead does one extra
# term close? A stub is at the bottom of `claims_frequency/models.py`.

# %%
# TODO(you): stretch 2 starts here. Sketch (a yes/no flag is the simplest
# interaction; design_matrix needs it stored as a category):
#
#   def new_petrol(table):
#       flag = (table["VehAge"] == 0) & (table["VehGas"] == "Regular")
#       return pd.Categorical(np.where(flag, "yes", "no"), categories=["no", "yes"])
#
#   train["new_petrol"] = new_petrol(train)
#   test["new_petrol"] = new_petrol(test)
#   factors_v2 = GLM_FACTORS + ["new_petrol"]
#   base_v2 = base_levels(train, factors_v2)
#   glm_v2 = fit_glm(train, factors_v2, base_v2)
#   test["glm_v2"] = predict_glm(glm_v2, test, factors_v2, base_v2)
#   poisson_deviance(test["ClaimNb"], test["Exposure"], test["glm_v2"])
