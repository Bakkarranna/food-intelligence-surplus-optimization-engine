# Discount Recommendation Methodology (Task 003)

**Decision logic, not machine learning.** The discount recommendation engine is
plain, readable rule-based logic. It does not train or load a model. The
Task 002 surplus predictor remains the upstream inventory forecast component.

**Synthetic simulation only.** Evaluation results are a demonstration of the
method on assumed scenarios. They are not evidence of real-world sales uplift.
No real restaurant transaction data is used.

## 1. Goal

Help a food business decide how much to discount remaining stock before closing.
The engine returns:

- recommended discount percentage,
- discounted selling price,
- original selling price,
- discount amount per unit,
- a human-readable explanation,
- the main factors and their scores,
- warnings and constraint limitations.

The merchant keeps the final decision. The engine never changes prices by itself.

## 2. Input schema

Defined in `training/discount_recommender/schema.py` as `RecommendationInput`
(Pydantic, extra fields rejected, NaN and infinity rejected).

| Field | Required | Meaning and validation |
| --- | --- | --- |
| `product_id` | Yes | Non-empty product code, for example `P001`. |
| `category` | Yes | Non-empty category, for example `bakery`. |
| `original_price` | Yes | Price per unit in PKR, greater than 0. |
| `predicted_surplus_quantity` | Yes | Upstream forecast of units left at closing without a discount. Must be >= 0. |
| `current_remaining_quantity` | No | Observed units on the shelf now. Must be >= 0. |
| `prepared_quantity` | No | Units prepared for the sale period. Must be >= 0. |
| `minutes_until_closing` | Yes | Minutes from observation to closing. Integer from 0 to 1440. |
| `historical_demand` | Yes | Average units sold per day. Must be >= 0. |
| `recent_sales_velocity` | Yes | Recent sales speed in units per hour. Must be >= 0. |
| `observation_time` | No | `HH:MM`. If both times are supplied, they must match `minutes_until_closing`. |
| `closing_time` | No | `HH:MM`. |
| `max_discount_percent` | Yes | Merchant maximum discount, 0 to 100. |
| `minimum_selling_price` | No | Merchant price floor per unit, >= 0 and <= `original_price`. |

### Predicted surplus vs observed remaining stock

- `predicted_surplus_quantity` is a **forecast** of units left unsold at closing.
- `current_remaining_quantity` is **observed stock** on the shelf now.
- They are never added.
- If both are supplied, the predicted surplus cannot exceed the remaining stock.
  A larger value is contradictory and is rejected.
- If remaining stock is supplied, the stock at risk is remaining stock. The
  predicted surplus is one forecast signal about that stock.
- If remaining stock is not supplied, the predicted surplus is used as the stock
  at risk and the output carries a warning.

Other contradictory inputs are rejected: negative values, remaining stock above
prepared quantity, predicted surplus above prepared quantity, a price floor above
the original price, and times that do not agree with `minutes_until_closing`.

## 3. Recommendation rule

The engine builds a transparent score from four bounded factors (each 0 to 1).
Weights are fixed policy weights, not learned parameters.

| Factor | Weight | Formula and meaning |
| --- | --- | --- |
| Surplus pressure | 0.45 | `expected_unsold / reference_stock`, clipped to 0..1. |
| Time urgency | 0.20 | `clip((480 - minutes) / 480, 0, 1) x clip(minutes / 30, 0, 1)`. Rises near closing, but falls when less than 30 minutes remain because there is little time to sell. |
| Historical demand softness | 0.20 | `clip(1 - historical_demand / reference_stock, 0, 1)`. High when daily demand is low compared with stock. |
| Sales velocity gap | 0.15 | `clip(1 - (velocity x hours_left) / stock_at_risk, 0, 1)`. High when recent sales cannot clear the stock in the time left. |

Definitions:

- `reference_stock` = observed remaining stock if supplied; else prepared
  quantity if supplied; else `max(predicted_surplus, historical_demand)`.
- `stock_at_risk` = observed remaining stock if supplied; else predicted surplus.
- If remaining stock is supplied:
  `expected_unsold = min(remaining, max(predicted_surplus, max(0, remaining - velocity x hours_left)))`.
  The larger forecast signal is used, not the sum.
- If remaining stock is not supplied: `expected_unsold = predicted_surplus`.

Then:

```
score = sum(factor_value x factor_weight)          # 0..1
raw_discount_percent = max_discount_percent x score
```

So the merchant maximum discount is the ceiling of the recommendation. A higher
predicted surplus alone does not force the maximum discount: the other factors
also limit the score. For example, a high predicted surplus with high demand, high
velocity and ample time receives a smaller discount.

### Zero cases

The discount is 0% with a warning and explanation when:

- remaining stock is 0 (sold out),
- predicted surplus is 0 and no remaining stock is supplied,
- `minutes_until_closing` is 0 (no selling time remains),
- the merchant maximum discount is 0%,
- the price floor equals the original price.

## 4. Business constraints

Applied in `training/discount_recommender/constraints.py` after the raw discount:

1. The discount is never below 0% or above `max_discount_percent`.
2. The price floor caps the discount at
   `floor_cap_percent = (1 - minimum_selling_price / original_price) x 100`.
3. `effective_max_discount_percent = min(max_discount_percent, floor_cap_percent)`.
4. The discount is rounded down to one decimal place so it never passes a limit.
5. The price is `round(original_price x (1 - discount / 100), 2)` and is never
   below the price floor. If the floor binds, the price sits at the floor and the
   effective discount is reported from that price. If a floor has more than two
   decimal places, the engine reduces the discount in 0.01 steps until the
   2-decimal price is at or above the floor.

When the price floor limits the discount, `constraints.price_floor_binding` is
true, a warning is added, and the explanation says the price floor limited the
discount. The merchant maximum is always reported in the constraints block and
explanation.

## 5. Output schema

`RecommendationOutput`:

| Field | Meaning |
| --- | --- |
| `product_id`, `category` | Copied from the input. |
| `original_price` | Input price in PKR. |
| `recommended_discount_percent` | Final bounded discount percentage. |
| `discounted_price` | Final price per unit after discount. |
| `discount_amount_per_unit` | `original_price - discounted_price`, rounded to 2 decimals. |
| `explanation` | Plain-English explanation of inputs, main factors and limits. |
| `main_factors` | List of `FactorContribution`: name, value (0..1), weight, contribution, description. Sorted by contribution. |
| `warnings` | List of missing-input, zero-case and constraint messages. |
| `constraints` | Merchant maximum, price floor, effective maximum and `price_floor_binding`. |
| `strategy` | Always `rule_based_engine` (the baseline uses `flat_30_baseline`). |

## 6. Why the approach is explainable

- Every factor has a stated formula, range and weight.
- Every output lists the factor values and contributions that produced the score.
- The explanation repeats the main inputs and constraints in plain English.
- No hidden model, no category-specific exceptions and no learned parameters are
  used.
- The engine is deterministic: the same input always gives the same output.

## 7. Flat 30% baseline

`recommend_flat_30` applies a flat 30% discount whenever there is stock and selling
time. It obeys the same merchant maximum and price floor as the intelligent engine,
so the comparison measures decision logic, not constraint compliance. It is a
baseline only and is not a trained model.

## 8. Integration with Task 002

Integration with Task 002 is implemented in Task 004 through
`training/surplus_discount_service/` and the endpoint
`POST /api/v1/surplus-discount/recommend`. See
`docs/integrated_pipeline_methodology.md` for the implemented flow and
`docs/discount_integration_interface.md` for the field mapping.

## 9. Assumptions and limits

- Historical demand and recent velocity are treated as recent, relevant signals.
- The scoring weights are policy choices, not estimates from real customer data.
- The engine does not know product costs, margins, spoilage rules, local laws or
  competitor prices unless supplied later.
- A discount percentage does not guarantee extra sales; customer response is
  assumed only in the simulation (see `docs/discount_simulation_assumptions.md`).
- Real-world validation is not claimed.
