# Claims Frequency

An insurance pricing notebook that compares the actuarial standard, a Poisson GLM, with gradient boosting, and looks for the groups of drivers the simple model misprices.

![Actual versus predicted claim frequency by vehicle age and fuel](figures/segments_vehicle_age_by_fuel.png)

## The question

A motor insurer has to predict how many claims each policy will produce. The usual tool is a Poisson GLM, which is simple enough to print as a table of rating factors. Which groups of drivers does a small GLM get wrong, and does a machine-learning model find them? A group that is undercharged loses money and a group that is overcharged leaves for a competitor, so pricing teams at insurers run this kind of check all the time.

## Findings

- Both models beat charging everyone the same rate, and boosting beats the GLM. On the test set the Poisson GLM improves the deviance by 4.9% over a single flat frequency, and gradient boosting by 8.1%. Boosting was given brand, fuel and region and the GLM was not, so this is not a like-for-like comparison.
- A high raw claim rate does not always mean a high rating factor. Drivers aged 18 to 20 have 2.31 times the claim frequency of drivers aged 41 to 50, but their GLM relativity is only 1.07, because the bonus-malus score already accounts for most of the difference.
- The GLM's largest misses are all brand-new vehicles. New regular-petrol vehicles had 0.468 claims per policy-year against the GLM's 0.323 (boosting predicted 0.458). New diesel vehicles had 0.183 against the GLM's 0.301. The GLM gives every new vehicle the same factor whatever its fuel, so it is too low for one group and too high for the other.
- As a pricing analyst I would add fuel type and a vehicle age by fuel interaction to the GLM, and ask underwriting who is insuring new petrol vehicles. That segment is 2.1% of exposure and 9.6% of claims.

## Results from the first run (2026-12-20)

Real numbers from running the notebook on the full dataset with seed 42. They describe one French portfolio and one train/test split.

**Data.** 678,013 policies. After cleaning: 36,056 claims over 358,360 policy-years, or 0.1006 claims per policy-year. Cleaning touched 9 policies with more than 4 claims and 1,224 with exposure above one year. Train: 508,510 policies. Test: 169,503 policies, 89,536 policy-years, 9,041 claims.

**Overall fit on the test set** (mean Poisson deviance per policy-year, lower is better):

| Model | Deviance | Improvement on baseline |
|---|---|---|
| Baseline: one frequency for everyone | 0.6258 | |
| Poisson GLM, 5 banded factors | 0.5952 | 4.9% |
| Gradient boosting, 9 raw factors | 0.5753 | 8.1% |

**GLM relativities** (multiple of the base band's frequency, 95% interval in brackets). Largest: bonus-malus above 100 at 5.64 (5.27 to 6.04), bonus-malus exactly 100 at 3.84 (3.61 to 4.09), brand-new vehicle at 3.28 (3.15 to 3.41). Drivers aged 18-20 have 2.31 times the raw frequency of drivers aged 41-50 but a relativity of only 1.07 (0.97 to 1.18), because bonus-malus already accounts for most of it.

**Segments.**

- By driver age band and by bonus-malus band, both models are within the noise range in every band. These are the GLM's own factors, so this is expected.
- Young drivers by vehicle power: no clear gap. The largest is drivers under 26 in power class 8-9, where actual claims were 1.48 times the GLM's expectation, but on only 69 claims (noise range about ±24%).
- A search over 498 segments with at least 150 test claims found the GLM off by more than 3 standard deviations in 21 of them, and boosting in 5. The three largest GLM gaps all involve brand-new vehicles:

| Segment (test set) | Claims | Actual | GLM | Boosting |
|---|---|---|---|---|
| New vehicle, regular petrol | 868 | 0.468 | 0.323 | 0.458 |
| New vehicle, diesel | 406 | 0.183 | 0.301 | 0.190 |
| New vehicle, brand B12 | 1,044 | 0.449 | 0.330 | 0.452 |

  (Figures are claims per policy-year.) New regular-petrol vehicles are 2.1% of test exposure and 9.6% of test claims.

**Lift.** Sorting the test set into ten equal-exposure groups by predicted frequency, the GLM's safest group had 0.045 claims per policy-year and its riskiest 0.266 (5.9 times). For boosting: 0.040 and 0.308 (7.6 times).

**Caveats.** Boosting was given brand, fuel and region and the GLM was not, so this is not a like-for-like comparison. Nothing was tuned. The noise ranges assume claims are Poisson. The gap search and the scores use the same test set. The notebook runs in about 10 seconds once the data is downloaded.

![Lift chart](figures/lift_chart.png)

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab notebooks/analysis.ipynb
```

The first run downloads the data (about 7 MB) into `data/raw/`. Later runs read the saved copy.

`notebooks/analysis.ipynb` is the notebook to open and read; it is saved with its outputs. `notebooks/analysis.py` is the same notebook as plain text, which keeps git history readable. After editing the `.py`, rebuild and re-run the notebook with:

```bash
jupytext --to ipynb notebooks/analysis.py -o notebooks/analysis.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb
```

If you edit the `.ipynb` in Jupyter instead, update the text copy with `jupytext --to py:percent notebooks/analysis.ipynb`.

Run the tests:

```bash
pytest
```

## How it works

| File | What it does |
|---|---|
| `claims_frequency/data.py` | Downloads and caches the data, applies the cleaning rules, splits train and test |
| `claims_frequency/features.py` | Cuts driver age, vehicle age, bonus-malus and power into bands for the GLM |
| `claims_frequency/models.py` | Fits the Poisson GLM and the boosting model; builds the relativities table |
| `claims_frequency/metrics.py` | Exposure-weighted frequency by segment, Poisson deviance, lift table, gap search |
| `claims_frequency/charts.py` | Matplotlib charts |
| `notebooks/analysis.ipynb` | The report: question, data, method, charts and what each one shows |
| `figures/` | The charts as PNG files |
| `tests/` | Checks the calculations on small hand-worked examples |

**Exposure.** A policy in force for half a year should expect half the claims of a full-year policy. So the quantity modelled is claim frequency: claims divided by years of exposure. For a group it is always total claims over total exposure, never the average of each policy's own ratio.

**Model A, Poisson GLM.** Claim counts are whole numbers, never negative and mostly zero, which ordinary linear regression handles badly. A Poisson GLM predicts on a log scale, so predictions stay positive and effects multiply: frequency = base × one factor per rating band. Those factors are the relativities. The model is fitted on claim counts with log(exposure) as an offset, which fixes "expected claims = exposure × frequency". Five factors, each cut into bands by hand: driver age, vehicle age, bonus-malus, vehicle power, area.

**Model B, gradient boosting.** `HistGradientBoostingRegressor(loss="poisson")` from scikit-learn, on all nine raw factors. It has no offset option, so the target is observed frequency and each policy is weighted by its exposure, which is the same Poisson fit written another way (a test checks this). Default settings, all training rows.

**Mean Poisson deviance.** For each policy, a penalty that is zero when expected claims equal actual claims and grows as they move apart, scaled the way counts vary. Summed over policies and divided by total exposure. It does for counts what squared error does for ordinary regression.

**Segments and lift.** For each segment of the test set: actual frequency, each model's predicted frequency, their ratio, and a noise range of about 2 ÷ √claims. The lift table sorts policies by predicted frequency into ten groups of equal exposure.

## Data

[freMTPL2freq on OpenML](https://www.openml.org/d/41214), data id 41214, loaded with `sklearn.datasets.fetch_openml`. No key or account needed.

| Item | Detail |
|---|---|
| Content | French motor third-party liability policies: claim count, exposure in years, nine rating factors |
| Size | 678,013 rows, one per policy (OpenML's description says 677,991) |
| Frequency | A single snapshot, not a time series; most policies were observed for a year or less |
| Licence | CC0, as stated on OpenML |
| Origin | R package CASdatasets, C. Dutang and A. Charpentier |

The raw file is not committed. scikit-learn's documentation has an example on this dataset ("Poisson regression and non-normal loss") that compares models on overall metrics. This project asks a different question, where the simple model is wrong segment by segment, and all the code here is its own. Worth reading for another angle.

## Limitations

- Frequency only. A price also needs claim cost (severity).
- Boosting sees brand, fuel and region; the GLM does not. Part of the gap is missing factors and not the GLM's form.
- One train/test split, default settings, no cross-validation. Small segments would move with a different seed.
- The noise ranges and z-scores assume claims are Poisson. If real claims vary more than that (common in practice, not checked here), the ranges are too narrow.
- The gap search was run on the test set. Good enough for a diagnosis; a fix to the GLM should be found on the training data.
- Band edges for the GLM are judgement calls and were not optimised.
- French data with coded brands and regions, and no date given by the source. The method carries over to Canadian auto insurance; the numbers do not.

## Roadmap

- [x] Load, clean and split the data
- [x] Poisson GLM with a relativities table
- [x] Gradient boosting with a Poisson loss
- [x] Deviance, segment and lift comparisons with tests
- [x] Write the Findings section
- [ ] Add severity (`freMTPL2sev`, OpenML data id 41215) for a pure-premium view
- [ ] Add an interaction to the GLM where boosting found a gap, and re-measure
