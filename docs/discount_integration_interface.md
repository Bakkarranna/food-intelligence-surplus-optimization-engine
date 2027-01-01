# Discount Engine and Surplus Predictor Integration Interface

**Status: implemented in Task 004.** The integration layer is in
`training/surplus_discount_service/`, and the endpoint is
`POST /api/v1/surplus-discount/recommend`. Task 002 and Task 003 still work as
standalone packages. This document records the interface between them. See
[integrated_pipeline_methodology.md](integrated_pipeline_methodology.md) for the
implemented data flow and [api_usage.md](api_usage.md) for the endpoint.

## 1. Surplus predictor output (Task 002)

`training.surplus_predictor.models.predict_surplus(model, df)` returns a NumPy
array of predicted `final_leftover_quantity` values at closing, clipped at 0.
The forecast uses prediction-time features only. Actual target columns
`final_leftover_quantity` and `final_sold_quantity` must never be passed as
inputs.

One forecast row maps to one discount request.

## 2. Field mapping

| Task 003 input field | Task 002 source |
| --- | --- |
| `product_id` | `product_id` feature column. |
| `category` | `category` feature column. |
| `original_price` | `price_pkr` feature column. |
| `predicted_surplus_quantity` | `predict_surplus(model, feature_row)[0]`. This is the forecast of leftover units at closing. |
| `current_remaining_quantity` | `remaining_quantity_at_observation` (observed stock now). |
| `prepared_quantity` | `prepared_quantity`. |
| `minutes_until_closing` | `minutes_until_closing`. |
| `historical_demand` | `historical_demand`. |
| `observation_time` | `observation_time` if needed (optional). |
| `closing_time` | `closing_time` if needed (optional). |
| `recent_sales_velocity` | **Not in the Task 002 schema.** The adapter gets recent units per hour from the merchant input. See section 3. |
| `max_discount_percent` | Merchant configuration. Not in the Task 002 dataset. |
| `minimum_selling_price` | Merchant configuration. Not in the Task 002 dataset. Optional. |

## 3. Required adapter inputs

Two inputs are missing from Task 002 and must be supplied by the API request or
merchant UI:

1. `recent_sales_velocity`: recent units sold per hour at observation time. Use
   real recent sales data. Do **not** compute it from the synthetic generator's
   fixed 480-minute sales window on real business data.
2. Merchant limits: `max_discount_percent` and optional `minimum_selling_price`.

For synthetic demonstration only, a velocity estimate could be derived from the
Task 002 row as `sold_quantity_at_observation / ((480 - minutes_until_closing) /
60)` when elapsed selling time is positive. This assumes the synthetic
generator's fixed 480-minute window. Label it clearly as synthetic-only and do not
use it for real shops without confirming the selling window.

## 4. Predicted surplus vs remaining stock

- `predicted_surplus_quantity` is the model forecast of units left at closing
  with no discount.
- `current_remaining_quantity` is observed stock on the shelf at observation
  time.
- Never add the two values.
- The engine rejects a predicted surplus above `current_remaining_quantity`. The
  adapter passes the raw model forecast. If the forecast exceeds observed stock,
  it treats that as a model inconsistency and returns an explicit error; it does
  not silently subtract or double count stock.

## 5. Implemented adapter

`SurplusDiscountService.recommend(...)` in
`training/surplus_discount_service/service.py` performs the mapping shown above.
It validates the merchant observation, calls `predict_surplus`, checks the
prediction against current remaining stock, builds `RecommendationInput` and calls
`recommend_discount`. The API route calls this service.

`recent_sales_velocity`, `max_discount_percent` and `minimum_selling_price` are
merchant input fields, not model outputs.
