# API Usage: Integrated Surplus and Discount Endpoint

## Endpoint

`POST /api/v1/surplus-discount/recommend`

It validates a merchant observation, predicts surplus with the Task 002 model,
then returns a Task 003 discount recommendation with explanation and constraints.

Before calling it, train the Task 002 artifact locally:

```bash
python training/train_surplus_models.py
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Artifacts are not committed. If the artifact is missing, the endpoint returns
HTTP 503 with a clear message.

## Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `MODEL_DIR` | `artifacts/models` | Folder that contains `surplus/<version>/model.joblib`. |
| `SURPLUS_MODEL_VERSION` | `v1` | Artifact version folder name. |

## Request body

All fields are required except `minimum_selling_price`, which is optional.

| Field | Type | Rules |
| --- | --- | --- |
| `product_id` | string | Not empty. |
| `category` | string | Not empty. |
| `observation_date` | date string | `YYYY-MM-DD`. Used for weekday and weekend features. |
| `observation_time` | time string | `HH:MM`. |
| `closing_time` | time string | `HH:MM`. Must match `minutes_until_closing`. |
| `minutes_until_closing` | integer | 0 to 1440. |
| `original_price` | number | Greater than 0. |
| `shelf_life_days` | integer | At least 1. |
| `prepared_quantity` | integer | At least 1. |
| `current_remaining_quantity` | integer | 0 to `prepared_quantity`. |
| `historical_demand` | number | 0 or more units per day. |
| `recent_sales_velocity` | number | 0 or more units per hour. From the merchant or POS. |
| `max_discount_percent` | number | 0 to 100. |
| `minimum_selling_price` | number or null | 0 to `original_price`. |

Unknown fields are rejected. In particular, target columns such as
`final_leftover_quantity` and `final_sold_quantity` are rejected.

## Actual request and response

This request and response came from a local run with the real Task 002
`random_forest` artifact in `artifacts/models/surplus/v1/` and the FastAPI test
client. The data is synthetic.

Request:

```json
{
  "product_id": "P001",
  "category": "bakery",
  "observation_date": "2025-06-15",
  "observation_time": "19:00",
  "closing_time": "21:00",
  "minutes_until_closing": 120,
  "original_price": 40.0,
  "shelf_life_days": 2,
  "prepared_quantity": 60,
  "current_remaining_quantity": 45,
  "historical_demand": 60.0,
  "recent_sales_velocity": 4.0,
  "max_discount_percent": 40.0,
  "minimum_selling_price": null
}
```

Response (HTTP 200):

```json
{
  "prediction": {
    "predicted_surplus_quantity": 32.8067775280275,
    "current_remaining_quantity": 45.0,
    "prediction_source": "model_inference",
    "target_column": "final_leftover_quantity",
    "model_name": "surplus_predictor",
    "model_version": "v1",
    "selected_model": "random_forest",
    "data_source": "synthetic",
    "data_notice": "Synthetic data - demonstration only. Not real-world validation."
  },
  "recommendation": {
    "product_id": "P001",
    "category": "bakery",
    "original_price": 40.0,
    "recommended_discount_percent": 25.7,
    "discounted_price": 29.72,
    "discount_amount_per_unit": 10.28,
    "explanation": "Recommend a 25.7% discount for P001 (bakery): PKR 40.00 -> PKR 29.72 per unit (PKR 10.28 off). Inputs used: predicted surplus 32.8068 units, current remaining 45 units, 120 minutes until closing, historical demand 60 units/day and recent sales velocity 4 units/hour. Main factors: Surplus pressure: 37 of 45 reference units (82%) are expected to remain unsold without a discount (score 0.82, weight 0.45); Time urgency: 120 minutes remain before closing (score 0.75, weight 0.20); Sales velocity gap: recent velocity 4 units/hour does not cover the stock at risk in the remaining time (82% gap) (score 0.82, weight 0.15). Merchant limits: maximum discount 40%, no minimum selling price supplied; effective maximum discount 40%.",
    "main_factors": [
      {
        "name": "surplus_pressure",
        "value": 0.822222,
        "weight": 0.45,
        "contribution": 0.37,
        "description": "Surplus pressure: 37 of 45 reference units (82%) are expected to remain unsold without a discount"
      },
      {
        "name": "time_urgency",
        "value": 0.75,
        "weight": 0.2,
        "contribution": 0.15,
        "description": "Time urgency: 120 minutes remain before closing"
      },
      {
        "name": "sales_velocity_gap",
        "value": 0.822222,
        "weight": 0.15,
        "contribution": 0.123333,
        "description": "Sales velocity gap: recent velocity 4 units/hour does not cover the stock at risk in the remaining time (82% gap)"
      },
      {
        "name": "historical_demand_softness",
        "value": 0.0,
        "weight": 0.2,
        "contribution": 0.0,
        "description": "Historical demand softness: demand 60 units/day against 45 reference units (0% softness)"
      }
    ],
    "warnings": [],
    "constraints": {
      "max_discount_percent": 40.0,
      "minimum_selling_price": null,
      "effective_max_discount_percent": 40.0,
      "price_floor_binding": false
    },
    "strategy": "rule_based_engine"
  }
}
```

The response also has an `X-Request-ID` header. The recommendation strategy is
`rule_based_engine`, not a trained model. The prediction comes from the saved
`random_forest` Task 002 artifact and is marked `prediction_source =
"model_inference"`.

### Sold-out request

When `current_remaining_quantity` is `0`, the service does not load or call the
model. It returns `prediction_source = "deterministic_sold_out"`, zero predicted
surplus and a sold-out recommendation with zero discount, zero discount amount and
the original price. This works even if the model artifact is missing. The prediction
block looks like this:

```json
{
  "predicted_surplus_quantity": 0.0,
  "current_remaining_quantity": 0.0,
  "prediction_source": "deterministic_sold_out",
  "target_column": "final_leftover_quantity",
  "model_name": "not_invoked",
  "model_version": "v1",
  "selected_model": "deterministic_sold_out",
  "data_source": "deterministic_business_rule",
  "data_notice": "Deterministic business rule: zero remaining stock means zero surplus. The ML model was not loaded or called for this request."
}
```

## Error responses

| Status | When | Example detail |
| --- | --- | --- |
| 422 | Request body fails Pydantic validation. | `detail` list with field errors. |
| 422 | Predicted surplus exceeds current remaining stock (positive stock only). | `Predicted surplus 100.0000 exceeds current remaining stock 45.0000...` |
| 422 | Model prediction is not finite or is negative. | `Surplus model returned a non-finite prediction` |
| 503 | Model artifact or metadata is missing for a positive-stock request. Sold-out requests still return 200. | `Surplus model artifact not found at ... Train the model first with: python training/train_surplus_models.py` |
| 503 | Model artifact cannot be loaded or metadata does not match the Task 002 feature schema. | `Surplus model artifact error: ...` |

The service never clips a contradictory prediction. It returns an explicit error.
