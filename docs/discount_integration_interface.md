# Discount Engine and Surplus Predictor Integration Interface

**Status: not integrated yet.** Task 002 and Task 003 live in separate packages.
The discount engine does not call the surplus predictor, and no API endpoint is
implemented. This document gives the exact interface for future integration.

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
| `recent_sales_velocity` | **Not in the Task 002 schema.** The future adapter must get recent units per hour from the merchant or POS. See section 3. |
| `max_discount_percent` | Merchant configuration. Not in the Task 002 dataset. |
| `minimum_selling_price` | Merchant configuration. Not in the Task 002 dataset. Optional. |

## 3. Required adapter inputs

Two inputs are missing from Task 002 and must be supplied by the future API or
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
- The engine rejects a predicted surplus above `current_remaining_quantity`. A
  future adapter must pass the raw model forecast. If the forecast exceeds
  observed stock, treat that as a model inconsistency and show an error or
  warning; do not silently subtract or double count stock.

## 5. Example future adapter call (not implemented)

```python
prediction = float(predict_surplus(model, feature_row_df)[0])
request = {
    "product_id": row["product_id"],
    "category": row["category"],
    "original_price": row["price_pkr"],
    "predicted_surplus_quantity": prediction,
    "current_remaining_quantity": row["remaining_quantity_at_observation"],
    "prepared_quantity": row["prepared_quantity"],
    "minutes_until_closing": int(row["minutes_until_closing"]),
    "historical_demand": row["historical_demand"],
    "recent_sales_velocity": merchant_or_pos_velocity,
    "max_discount_percent": merchant_max_discount,
    "minimum_selling_price": merchant_min_price_floor,
}
output = recommend_discount(request)
```

`merchant_or_pos_velocity`, `merchant_max_discount` and
`merchant_min_price_floor` are required adapter inputs, not model outputs.
