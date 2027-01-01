# Integrated Surplus Prediction and Discount Pipeline

**Status: implemented in Task 004 on `feat/surplus-discount-integration`.**

This document describes how the Task 002 surplus predictor and the Task 003
discount engine work together. It uses synthetic data only. No real restaurant
validation has been done.

## Data flow

```text
Merchant observation (JSON)
  -> Pydantic validation (MerchantObservationInput)
  -> Task 002 feature row (exact FEATURE_COLUMNS, no target columns)
  -> Task 002 predict_surplus(model, feature_row)
  -> prediction checks: finite, non-negative, not above remaining stock
  -> Task 003 RecommendationInput
  -> Task 003 recommend_discount(...)
  -> combined prediction + recommendation response
```

The service is in `training/surplus_discount_service/`. The API route is in
`app/surplus_discount_api.py`.

## Component boundaries

- **Task 002 predictor:** `training/surplus_predictor/models.py`. The service calls
  the existing `predict_surplus` function. It does not copy or change model logic.
- **Task 003 recommender:** `training/discount_recommender/engine.py`. The service
  calls the existing `recommend_discount` function. It does not copy or change
  discount rules.
- **Service layer:** validates merchant input, builds the Task 002 row, loads the
  model artifact once, checks the prediction, maps fields to Task 003 and returns a
  combined response.
- **API layer:** `POST /api/v1/surplus-discount/recommend` calls the service and
  turns service errors into safe HTTP errors.

## Field mapping

| Merchant observation input | Task 002 feature | Task 003 input |
| --- | --- | --- |
| `product_id` | `product_id` | `product_id` |
| `category` | `category` | `category` |
| `observation_date` | `weekday`, `is_weekend` | not used |
| `observation_time` | `observation_minute` | `observation_time` |
| `closing_time` | `closing_minute` | `closing_time` |
| `minutes_until_closing` | `minutes_until_closing` | `minutes_until_closing` |
| `original_price` | `price_pkr` | `original_price` |
| `shelf_life_days` | `shelf_life_days` | not used |
| `prepared_quantity` | `prepared_quantity` | `prepared_quantity` |
| `current_remaining_quantity` | `remaining_quantity_at_observation` | `current_remaining_quantity` |
| derived `prepared - remaining` | `sold_quantity_at_observation` | not used |
| derived `sold / prepared` | `sold_fraction_at_observation` | not used |
| `historical_demand` | `historical_demand` | `historical_demand` |
| Model prediction | `final_leftover_quantity` target | `predicted_surplus_quantity` |
| `recent_sales_velocity` | not a Task 002 feature | `recent_sales_velocity` |
| `max_discount_percent` | not a Task 002 feature | `max_discount_percent` |
| `minimum_selling_price` | not a Task 002 feature | `minimum_selling_price` |

### Data semantics

- `predicted_surplus_quantity` is the forecast of leftover units at closing with
  no discount. It is **not** added to current remaining stock.
- `current_remaining_quantity` is observed stock on the shelf now.
- `sold_quantity_at_observation` is calculated as `prepared_quantity -
  current_remaining_quantity`. `sold_fraction_at_observation` is `sold /
  prepared`, rounded to 4 decimal places.
- Actual outcome columns `final_leftover_quantity` and `final_sold_quantity` are
  not accepted in merchant input (`extra="forbid"`) and are not in
  `FEATURE_COLUMNS`. The service cannot introduce target leakage.
- Missing merchant inputs are rejected. The service does not fill them with
  made-up values.

## Validation and error handling

Validation happens in layers:

1. Pydantic rejects bad types, missing fields, unknown fields, negative
   quantities, invalid prices, bad discount limits, a price floor above the
   original price, remaining stock above prepared stock, and times that do not
   match `minutes_until_closing`. The API returns HTTP 422.
2. The model loader checks that the artifact and metadata exist and that metadata
   features and target match the current Task 002 schema. Missing artifact returns
   HTTP 503. Invalid artifact metadata or an unreadable artifact returns HTTP 503.
3. The service checks the prediction. Non-finite or negative predictions are
   rejected (HTTP 422). A prediction above current remaining stock raises
   `ContradictoryPredictionError` (HTTP 422). The service never clips a
   contradictory prediction to hide it.
4. Task 003 validates `RecommendationInput` and enforces merchant maximum
   discount and minimum selling price constraints.

## Model loading and reproducibility

- The model artifact is `<MODEL_DIR>/surplus/<SURPLUS_MODEL_VERSION>/model.joblib`
  with `metadata.json` beside it.
- The API loads and caches the service on first use. It does not train a model
  during a request.
- If the artifact is missing, the API returns a clear error telling the operator
  to run `python training/train_surplus_models.py`.
- No model binaries or generated datasets are committed to git.
- Task 002 training and task selection are unchanged. The integrated evaluation
  compares the service output with direct Task 002 and Task 003 calls.

## Known limitation: sold-out rows

In the synthetic evaluation, the Random Forest artifact predicts a very small
positive leftover (about 0.01 to 0.14 units) for some rows where current remaining
stock is zero. The service rejects these rows as contradictory predictions instead
of clipping them. This lowers the simulated success rate. See
[integrated_pipeline_evaluation.md](integrated_pipeline_evaluation.md).
