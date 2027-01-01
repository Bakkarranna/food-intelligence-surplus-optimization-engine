# Discount Recommender

Explainable, constraint-aware discount recommendations for remaining food stock.

**This is rule-based decision logic. It is NOT a trained machine-learning model.**
No model weights are fitted or saved by this package. The Task 002 surplus
predictor remains the upstream forecast component and is not changed here.

Synthetic simulation results are a demonstration only. They are not real-world
sales uplift or business validation.

## Modules

| File | Purpose |
| --- | --- |
| `schema.py` | Pydantic input and output schemas, validation and clear errors. |
| `constraints.py` | Merchant maximum discount, minimum selling price and price calculations. |
| `engine.py` | Four-factor scoring rule, zero-case handling, flat 30% baseline. |
| `explanation.py` | Human-readable explanation builder. |
| `scenarios.py` | Ten hand-written representative scenarios. |
| `simulation.py` | Reproducible scenario generation, demand response, metrics, sensitivity. |
| `evaluation.py` | Runs the evaluation and writes the JSON report. |

## Quick use

```python
from training.discount_recommender import recommend_discount

result = recommend_discount(
    {
        "product_id": "P022",
        "category": "dessert",
        "original_price": 200.0,
        "predicted_surplus_quantity": 20.0,
        "current_remaining_quantity": 25.0,
        "prepared_quantity": 30.0,
        "minutes_until_closing": 180,
        "historical_demand": 30.0,
        "recent_sales_velocity": 4.0,
        "max_discount_percent": 50.0,
        "minimum_selling_price": None,
    }
)
print(result.recommended_discount_percent, result.discounted_price)
print(result.explanation)
```

Invalid input raises `pydantic.ValidationError` when using the model directly, or
`ValueError` with a readable message when using `parse_recommendation_input` or
`recommend_discount`. The engine never returns a discount above the merchant
maximum or a price below the merchant minimum selling price.

## Run the evaluation

```bash
python -m training.discount_recommender.evaluation
# or:
python training/evaluate_discount_engine.py
```

Writes `evaluation/reports/discount_evaluation.json`. To print representative
scenario outputs as well:

```bash
python -m training.discount_recommender.evaluation --show-representative
```

Optional flags: `--seed`, `--scenarios`, `--response-strength`,
`--saturation-discount`, `--report-path`.

## Rules

- No training code imports the API layer.
- The engine does not know product costs; revenue is not profit.
- Do not commit generated datasets or model binaries.
- Documentation lives in `docs/discount_recommendation_methodology.md`,
  `docs/discount_simulation_assumptions.md` and `docs/discount_evaluation.md`.
