# Technical Audit — Surplus Prediction Baseline (Task 002)

**Data source:** synthetic — demonstration only. This audit checks the code and the
generated data. It makes no claim about real-world accuracy.

## 1. Target and future leakage

Checked `training/surplus_predictor/schema.py`, `generator.py` and `models.py`.

- `FEATURE_COLUMNS` contains no column starting with `final_`. The target columns
  `final_leftover_quantity` and `final_sold_quantity` are disjoint from the feature list.
- Excluded from features: `observation_date`, `product_name`, `weekday_name`,
  `data_source` (identifiers, display text, time keys used for splitting).
- `historical_demand` is the mean `final_sold_quantity` of the same product over the
  previous 7 calendar days. Recomputed from the CSV for 3,850 rows: **0 mismatches**.
  The current day is added to history only after both snapshots are written.
- A test changes the target values in the input rows and confirms that predictions do
  not change. Another test changes current and future target outcomes and confirms that
  baseline predictions do not change.
- `sold_quantity_at_observation` is a legitimate observation-time value. However, the
  generator builds it from `final_sold_quantity` (see section 4). That is not future
  leakage, but it is a very strong signal. This is recorded as a limitation.

**Result:** no target or future leakage found in the feature set.

## 2. Snapshots stay together in the split

`chronological_split` splits by `observation_date`. Every row with the same date goes
to the same part. Verified on the generated data:

- Each product-day has exactly 2 rows: one early snapshot (150–240 minutes before
  closing) and one near-closing snapshot (30–75 minutes before closing).
- **0** product-days are split across train, validation and test.
- Static product-day fields (`prepared_quantity`, `final_sold_quantity`,
  `final_leftover_quantity`, `historical_demand`, `closing_time`) are identical in the
  two snapshots of a product-day.

A new test checks this.

## 3. Same-weekday-last-week baseline

**Finding — fixed.** The first version called the baseline with `reference = train` for
validation and `reference = train + validation` for test. Rows dated 7 days earlier only
exist in those references for the first 7 days of a part. So only about **26%** of
validation rows and **25%** of test rows used last week's actual leftover. The other
rows used the fallback rule `prepared_quantity - sold_quantity_at_observation`. The
reported baseline was a mix of two different rules.

Fix in `training/surplus_predictor/models.py` and `experiment.py`:

- Pass the full dataset as `reference`. For every target row the function joins only the
  row dated exactly 7 days earlier, with the same `product_id` and the same snapshot type
  (`early` or `near_closing`). That row is always strictly in the past. Current and
  future outcomes are never used.
- Duplicate reference rows for the same date, product and snapshot type now raise an
  error instead of being silently dropped.
- A test confirms that changing current or future outcomes does not change any baseline
  prediction, and that matched values equal the row from 7 days earlier.

Effect on the reported baseline (rest of the experiment is unchanged):

| Metric | Old (mixed rules) | Fixed (pure last-week) |
| --- | --- | --- |
| Validation MAE | 13.7618 | 9.5236 |
| Validation RMSE | 18.4376 | 13.7015 |
| Validation R² | -1.8581 | -0.5784 |
| Test MAE | 13.6599 | 8.7744 |
| Test RMSE | 18.2083 | 12.9291 |
| Test R² | -1.9809 | -0.5029 |

The fixed baseline is stronger, and the trained models still beat it clearly.

## 4. Generator formulas and why the scores are high

The generator creates each product-day as:

- `actual_demand = round(normal(expected_demand, 0.18 × expected_demand))`, where
  `expected_demand = base × weekday_factor × lognormal(0, 0.10)`.
- `prepared = round(expected_demand × prep_bias × uniform(0.90, 1.10))`.
- `final_sold = min(prepared, actual_demand)`; `final_leftover = prepared - final_sold`.
- `sold_at_observation = round(final_sold × progress × uniform(0.90, 1.10))`, where
  `progress = (480 - minutes_until_closing) / 480` is a fixed, deterministic function of
  a feature.

This makes the target close to a known formula:

1. `minutes_until_closing` gives `progress` exactly (fixed 480-minute window).
2. `sold_quantity_at_observation` is `final_sold × progress × pace` with pace in 0.9–1.1.
3. So `final_sold ≈ sold_at_observation / progress`, and
   `final_leftover ≈ max(0, prepared - sold_at_observation / progress)`.

Test on the held-out dates:

| Predictor | MAE | RMSE | R² |
| --- | --- | --- | --- |
| Random Forest (selected model) | 2.3152 | 3.3323 | 0.9002 |
| Analytical baseline `analytical_progress_inverse` (no training) | 2.2680 | 3.2040 | 0.9077 |

This formula is now implemented as the second baseline in `models.py` and appears in
the experiment and stability reports. It uses only prediction-time columns:
`prepared_quantity`, `sold_quantity_at_observation` and `minutes_until_closing`. It clips
progress to [0.05, 0.98], clips sold to [0, prepared] and clips the result at 0. Missing
minutes fall back to the remaining stock at observation. It is not a realistic
forecasting method for actual restaurants; it only works because the generator's sales
curve is fixed.

A one-line formula that uses no learning matches the Random Forest. So the high score
(R² ≈ 0.90) comes from the **simple, low-noise structure of the generator**, not from a
clever model. The model learned the generator's own sales curve. Additional facts:
36.7% of test rows have leftover 0; test leftover mean is 8.2 units; `prepared` and
`historical_demand` correlate at 0.895.

Conclusion: the generator is overly predictable compared with real restaurant data.
The experiment is valid as a pipeline demonstration. It is not evidence that a model
will reach MAE 2.3 on real surplus data. The progress-inverse formula is now a second
baseline in the experiment. Adding more realistic demand noise (variable selling
windows, nonlinear intraday curves) is a recommended follow-up. It was not done in
Task 002 because the generator must stay unchanged for this experiment.

## 5. Early and near-closing snapshots

| Snapshot | Minutes before closing | Mean sold fraction | Std sold fraction | Mean remaining units |
| --- | --- | --- | --- | --- |
| Early | 150–240 | 0.525 | 0.097 | 32.25 |
| Near-closing | 30–75 | 0.785 | 0.126 | 14.93 |

- Sales never decrease between snapshots within a product-day (0 violations).
- Mean sold fraction rises by 0.26 and mean remaining stock falls by about 17 units.
- The difference is meaningful and usable. The linear progress curve with ±10% pace
  noise is a simple assumption; real intraday curves are not linear.

## 6. Internal consistency

On the generated CSV: no negative quantities, `sold_at_observation ≤ final_sold ≤
prepared`, `final_leftover = prepared - final_sold`, `remaining = prepared - sold`,
no duplicate observations, no missing values. The validator now also checks
`sold_fraction_at_observation`, `is_weekend`, `weekday_name`, positive `price_pkr`,
`shelf_life_days ≥ 1` and non-negative `historical_demand`.

## 7. Chronological split and test isolation

- Split by date: train 2025-01-01…2025-05-07 (5,588 rows), validation 2025-05-08…2025-06-03
  (1,188 rows), test 2025-06-04…2025-07-01 (1,232 rows). No date appears in two parts.
- Hyperparameters are fixed constants. No tuning loop exists.
- `experiment.py` selects the model with `min(validation MAE)` only. Test predictions
  are computed after selection, once, for the selected model and the baseline.
- After the baseline fix, the selected model and its test metrics did not change
  (Random Forest, test MAE 2.3152). This is expected: selection uses validation only.
- The new stability script scores validation folds only and never touches test dates
  (reported as `"test_dates_scored_here": false`).

## 8. Stability evaluation

See `docs/surplus_prediction_experiment.md` for the tables. Source:
`evaluation/reports/surplus_stability.json`. The held-out test result stays separate
and unchanged.
