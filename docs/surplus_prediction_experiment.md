# Surplus Prediction Experiment (Synthetic Data)

**Data source:** synthetic — demonstration only. These numbers come from
`training/surplus_predictor/generator.py` with seed 42, 2025-01-01, 182 days.
They show that the pipeline runs and how the models compare on this generated data.
They are **not** evidence of real-world accuracy for any Faisalabad business.

Report file: `evaluation/reports/surplus_experiment.json`
Stability report: `evaluation/reports/surplus_stability.json`
Technical audit: [docs/surplus_baseline_audit.md](surplus_baseline_audit.md)
Model metadata: `artifacts/models/surplus/v1/metadata.json` (local, not committed)

## Task

Predict `final_leftover_quantity` at closing from prediction-time inputs only.
`final_sold_quantity` and `final_leftover_quantity` are never used as features.

Features: `product_id`, `category`, `weekday`, `is_weekend`, `price_pkr`,
`shelf_life_days`, `closing_minute`, `observation_minute`, `minutes_until_closing`,
`prepared_quantity`, `sold_quantity_at_observation`,
`remaining_quantity_at_observation`, `sold_fraction_at_observation`,
`historical_demand`. See [docs/data_dictionary.md](data_dictionary.md).

## Data and split

| Part | Dates | Rows |
| --- | --- | --- |
| Train | 2025-01-01 to 2025-05-07 | 5,588 |
| Validation | 2025-05-08 to 2025-06-03 | 1,188 |
| Test | 2025-06-04 to 2025-07-01 | 1,232 |

Split is chronological by observation date (70% / 15% / 15%). No date appears in two
parts. Both snapshots of a product-day stay in the same part. All models and the
baseline use the same split and seed.

## Models and selection

- **Baseline 1 — same-weekday-last-week:** uses the actual leftover of the same product,
  same weekday and same snapshot type (early or near-closing) from exactly 7 days
  earlier. Only that strictly past row is read; current and future outcomes are never
  used. If no row exists 7 days earlier, it uses
  `prepared_quantity - sold_quantity_at_observation`.
- **Baseline 2 — analytical progress-inverse:** estimates
  `final_sold ≈ sold_quantity_at_observation / progress` with
  `progress = clip((480 - minutes_until_closing) / 480, 0.05, 0.98)`, then
  `leftover ≈ max(0, prepared_quantity - estimated final sold)`. It reads only
  prediction-time columns. Missing or invalid progress falls back to the stock still on
  the shelf; sold so far is clipped to `[0, prepared]`, so sell-outs give 0.
  **This baseline exploits a simplifying mathematical relationship in the synthetic
  generator** (fixed 480-minute window and `sold_at_observation = final_sold × progress ×
  pace` with pace 0.9–1.1). It is **not necessarily a realistic forecasting method for
  actual restaurants**.
- **Linear Regression**, **Random Forest Regressor** (300 trees, `min_samples_leaf=3`),
  **XGBoost Regressor** (400 trees, learning rate 0.05, max depth 6, `tree_method="hist"`).
- Baselines are never candidates for selection.
- Preprocessing: one-hot encoding for `product_id`, `category`, `weekday`; numeric
  features passed through. All inside one scikit-learn `Pipeline`.
- Predictions are clipped at 0, because leftover cannot be negative.
- **Selection rule (fixed before training):** lowest validation MAE. The test set is
  scored once, only for the selected model and the baseline. No hyperparameter tuning.

## Results

Validation (used for selection):

| Model | MAE | RMSE | R² |
| --- | --- | --- | --- |
| Baseline 1: same-weekday-last-week | 9.5236 | 13.7015 | -0.5784 |
| Baseline 2: analytical progress-inverse | 2.2267 | 3.1298 | 0.9176 |
| Linear Regression | 3.0217 | 4.5102 | 0.8290 |
| Random Forest Regressor | **2.3489** | 3.4616 | 0.8993 |
| XGBoost Regressor | 2.3558 | 3.5209 | 0.8958 |

Selected model: **Random Forest Regressor** (lowest validation MAE among the trained
models, 2.3489). The analytical baseline has a lower validation MAE (2.2267), but it is
not a trained model and was not a selection candidate. The selection rule was not
changed after looking at the results.

Held-out test (selected model and baselines only):

| Model | MAE | RMSE | R² |
| --- | --- | --- | --- |
| Baseline 1: same-weekday-last-week | 8.7744 | 12.9291 | -0.5029 |
| Baseline 2: analytical progress-inverse | 2.2680 | 3.2040 | 0.9077 |
| Random Forest Regressor (selected) | **2.3152** | 3.3323 | 0.9002 |

The three trained models beat the last-week baseline clearly. Random Forest and XGBoost
are close (difference 0.0069 MAE). The last-week baseline R² is negative because it
predicts last week's leftover level and ignores `prepared_quantity`. The analytical
baseline is marginally better than the trained models on this synthetic data. That is
expected: it uses the generator's own sales-curve formula.

Note: the first version of the baseline reported MAE 13.7618 (validation) and 13.6599
(test). It was fixed during the Task 002 audit: it used last week's row for only about
25% of rows and the fallback for the rest. The numbers above are the fixed, pure
baseline. The selected model and its test metrics did not change.

## Why the scores are high

The generator makes the target close to a known formula. The selling window is a fixed
480 minutes, so `minutes_until_closing` gives the sales progress exactly. And
`sold_quantity_at_observation = final_sold × progress × pace` with pace in 0.9–1.1.
Therefore `final_leftover ≈ max(0, prepared - sold_observation / progress)`.

| Predictor on held-out test dates | MAE | RMSE | R² |
| --- | --- | --- | --- |
| Random Forest (selected) | 2.3152 | 3.3323 | 0.9002 |
| Analytical baseline (no training) | 2.2680 | 3.2040 | 0.9077 |

The analytical baseline (in the report as `analytical_progress_inverse`) needs no
training and is slightly better than the Random Forest. So R² ≈ 0.90 reflects the
**simple, low-noise generator**, not strong model skill. The pipeline is demonstrated
correctly. Real restaurant data will be harder. See
[docs/surplus_baseline_audit.md](surplus_baseline_audit.md) section 4.

## Stability evaluation (separate from the held-out test)

Run: `python -m training.surplus_predictor.stability`

The official test result above stays unchanged. These checks use validation data only
and never score the test dates (`"test_dates_scored_here": false`). They were not used
to tune anything.

### Repeated seeds (seeds 42–46, validation part of the same split)

| Model | MAE mean | MAE std | MAE min | MAE max | MAE range |
| --- | --- | --- | --- | --- | --- |
| Baseline 1: same-weekday-last-week | 9.0656 | 0.4526 | 8.5690 | 9.5236 | 0.9546 |
| Baseline 2: analytical progress-inverse | 2.2626 | 0.0345 | 2.2267 | 2.3038 | 0.0771 |
| Linear Regression | 2.9784 | 0.0878 | 2.8329 | 3.0595 | 0.2266 |
| Random Forest | 2.3250 | 0.0390 | 2.2608 | 2.3548 | 0.0940 |
| XGBoost | 2.3068 | 0.0379 | 2.2580 | 2.3558 | 0.0978 |

### Rolling-origin validation (seed 42, 4 expanding folds, 21 validation days each)

| Fold | Validation dates | Linear Regression MAE | Random Forest MAE | XGBoost MAE | Baseline 1 MAE | Baseline 2 MAE |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 2025-03-12 to 2025-04-01 | 2.9593 | 2.4395 | 2.4080 | 9.1818 | 2.2938 |
| 2 | 2025-04-02 to 2025-04-22 | 2.8179 | 2.3479 | 2.3620 | 8.1061 | 2.2854 |
| 3 | 2025-04-23 to 2025-05-13 | 2.8962 | 2.2147 | 2.2900 | 9.1104 | 2.1790 |
| 4 | 2025-05-14 to 2025-06-03 | 3.0071 | 2.3589 | 2.3782 | 9.5152 | 2.2464 |

| Model | MAE mean | MAE std | MAE min | MAE max | MAE range |
| --- | --- | --- | --- | --- | --- |
| Baseline 1: same-weekday-last-week | 8.9784 | 0.6077 | 8.1061 | 9.5152 | 1.4091 |
| Baseline 2: analytical progress-inverse | 2.2511 | 0.0523 | 2.1790 | 2.2938 | 0.1148 |
| Linear Regression | 2.9201 | 0.0819 | 2.8179 | 3.0071 | 0.1892 |
| Random Forest | 2.3403 | 0.0931 | 2.2147 | 2.4395 | 0.2248 |
| XGBoost | 2.3596 | 0.0501 | 2.2900 | 2.4080 | 0.1180 |

Reading: Random Forest validation MAE varies by 0.094 across five seeds and by 0.225
across four time folds. XGBoost is marginally better in 4 of 5 seeds (validation MAE
difference < 0.05). The fixed selection rule picked Random Forest on seed 42. The gap
between tree models and Linear Regression (~0.6 MAE) and between models and Baseline 1
(~6.5 MAE) is stable across all runs. Baseline 2 stays around 2.25–2.26 mean MAE in all
runs and is at least as good as the best trained model, because it uses the generator's
formula directly.

## How to reproduce

```bash
# 1. Optional: regeneration of the dataset
python training/generate_synthetic_surplus_data.py --seed 42 --n-days 182

# 2. Run the full experiment (writes artifact, metadata and metrics)
python training/train_surplus_models.py
# or:
python -m training.surplus_predictor.experiment

# 3. Stability checks (validation folds only; writes stability report)
python -m training.surplus_predictor.stability

# 4. Exploration figures (artifacts/figures/surplus/, not committed)
python -m training.surplus_predictor.explore
```

Notebook: `notebooks/surplus_prediction_experiment.ipynb`.

Local environment checked: Windows, Python 3.13.14, scikit-learn 1.9.1, pandas 3.0.6,
numpy 2.5.0, matplotlib 3.11.2, xgboost 3.5.0 (installed with pip). MLflow is not
installed locally; its logging stays optional. No Colab, cloud or external service is
needed.

## Artifacts and storage

| File | Location | Committed? |
| --- | --- | --- |
| Dataset (~1.0 MB CSV) | `data/processed/synthetic_surplus.csv` | No (ignored) |
| Model pipeline (~35 MB joblib) | `artifacts/models/surplus/v1/model.joblib` | No (ignored) |
| Metadata JSON | `artifacts/models/surplus/v1/metadata.json` | No (ignored folder) |
| Metrics report (~1.8 KB) | `evaluation/reports/surplus_experiment.json` | Yes (small) |
| Stability report (small) | `evaluation/reports/surplus_stability.json` | Yes (small) |
| Figures (PNG) | `artifacts/figures/surplus/` | No (ignored) |

The model file is about 35 MB because it holds 300 Random Forest trees. It is not
committed to Git. It is rebuilt by the experiment command above.

## MLflow

MLflow logging is implemented in `training/surplus_predictor/experiment.py`. The tracking
call runs only if `mlflow` is installed. In this local environment MLflow is **not
installed**, so the run wrote
`"mlflow": {"used": false, "reason": "mlflow is not installed in this environment"}`
into the metadata file. Metrics were saved as JSON. `mlflow` is listed in
`requirements.txt`, so on a full install the same script logs parameters, validation and
test metrics, and metadata to a local `mlruns/` folder.

## Limitations

- **Synthetic data only.** The data is built from simple assumptions. The high score is
  largely explained by the generator's simple structure (see "Why the scores are high").
  Real restaurants will be harder.
- **No real validation.** No owner or manager has reviewed the model or the data.
- **Assumed sales curve.** Sales at observation are generated from one linear progress
  curve with ±10% noise and a fixed 480-minute window. A simple progress-inverse formula
  matches the Random Forest on this data.
- **No price, weather, event or competitor features.**
- **Simple historical demand.** `historical_demand` is a 7-day mean of final sold and
  ignores the time of day.
- **Baseline choice.** Baseline 1 uses last week's actual leftover at the same snapshot
  type. Baseline 2 (analytical progress-inverse) is stronger than all trained models on
  this data (test MAE 2.2680 vs 2.3152). It relies on the generator's fixed 480-minute
  window and linear sales curve, so it is a demonstration formula, not a realistic
  forecasting method for actual restaurants. On real data this baseline would likely be
  weak, because sales progress is unknown and not linear.
- **Stability scope.** Repeated seeds and rolling-origin folds use validation data only.
  The held-out test is still one fixed period with one seed.
- **Random Forest file size.** The selected model artifact is ~35 MB. A smaller model
  can be chosen later if artifact size matters for deployment.
- **XGBoost version.** XGBoost 3.5.0 was installed locally for this run. The project
  requires `xgboost>=2.0`.
