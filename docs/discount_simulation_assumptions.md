# Discount Simulation Assumptions (Task 003)

**Synthetic simulation - demonstration only.** The scenarios are generated from
the assumptions below. They are not real restaurant transactions. The simulation
was not designed to guarantee that the intelligent strategy wins. Measured
results are reported as they are in `docs/discount_evaluation.md`.

## 1. Scenario generation

Source: `training/discount_recommender/simulation.py`,
`generate_simulated_scenarios` with default seed 42 and 3,000 scenarios.

- Products, categories and prices come from the Task 002 synthetic product
  catalog (`training/surplus_predictor/generator.py`): 22 products, 7 categories,
  prices from PKR 35 to PKR 650. The Task 002 generator itself is not changed.
- Each scenario cycles through one of eight profiles: `high_demand`, `low_demand`,
  `high_surplus`, `low_surplus`, `near_closing`, `early_window`,
  `price_floor_restricted`, `sold_out`. With 3,000 scenarios each profile has 375
  scenarios.
- Historical demand starts from the product base demand times lognormal noise
  (sigma 0.20); high-demand profiles multiply it by 1.40 and low-demand profiles
  by 0.50.
- Prepared quantity is historical demand x product prep bias x uniform(0.85, 1.20).
- Remaining time is 10 to 300 minutes. Near-closing profiles use 5 to 30 minutes;
  early-window profiles use 180 to 420 minutes.
- Remaining stock is prepared quantity x a fraction (0.15 to 0.85), with high
  surplus at 0.70 to 0.95 and low surplus at 0.05 to 0.25. Sold-out profiles have
  remaining stock 0.
- Recent sales velocity is derived from a natural selling pace over the remaining
  window with lognormal noise (sigma 0.25), scaled up for high demand and down for
  low demand.
- Predicted surplus is the upstream forecast input: remaining stock minus a noisy
  share of natural window sales, clipped to 0..remaining. High-surplus profiles
  raise it, low-surplus profiles lower it.
- Merchant maximum discount is 5% chance of 0%, otherwise one of 20%, 25%, 30%,
  40% or 50%.
- A price floor is set in all `price_floor_restricted` scenarios and in 30% of
  other scenarios. The floor is 60% to 92% of the original price (70% to 88% for
  the restricted profile). The floor never exceeds the original price.
- All quantities are non-negative, remaining stock never exceeds prepared
  quantity, and predicted surplus never exceeds remaining stock.

## 2. Demand response model

Defined before results are reported.

Each scenario has a realized baseline demand `D` for the remaining time:

```
D = round(velocity x (minutes_until_closing / 60) x lognormal(0, sigma=0.25))
```

The same `D` is used for both strategies in the same scenario.

A discount `d` (as a fraction 0..1) changes demand by:

```
multiplier(d) = 1 + response_strength x d / (d + saturation_discount)
```

- Base case: `response_strength = 0.60`, `saturation_discount = 0.25`.
- At zero discount the multiplier is 1.
- The multiplier rises with discount but with diminishing returns and saturates
  at `1 + response_strength`. Extra discount never guarantees extra sales.
- Units sold = `min(remaining_stock, round(D x multiplier(d)))`.
- Unsold units = remaining stock - units sold.

This is an assumed curve, not measured customer behaviour. Sensitivity analysis
varies `response_strength` (0.0, 0.25, 0.60, 1.00) and `saturation_discount`
(0.15, 0.25, 0.40), 12 runs on the same scenarios.

## 3. Strategies compared

Both strategies run on exactly the same 3,000 scenarios with the same `D`, stock,
prices and merchant limits.

- **A. Flat 30% baseline:** apply 30% whenever stock and selling time exist,
  limited by the merchant maximum and price floor.
- **B. Intelligent engine:** `recommend_discount` from
  `docs/discount_recommendation_methodology.md`.

## 4. Metric definitions

Source: `summarize_results` in `training/discount_recommender/simulation.py`.

| Metric | Calculation |
| --- | --- |
| `available_units` | Sum of current remaining units over all scenarios. |
| `units_sold` | Sum of simulated units sold. |
| `unsold_units` | Sum of simulated units left unsold. |
| `sell_through_rate` | `units_sold / available_units`. Reported also as a percent. |
| `gross_sales_revenue` | `units_sold x original_price`. Value before discount, **not profit**. |
| `discounted_revenue` | `units_sold x discounted_price`. Actual sales revenue; costs are not modelled, so **not profit**. |
| `revenue_recovered_from_surplus` | Sum over scenarios of `max(0, units_sold - units_sold_without_discount) x discounted_price`. Incremental discounted revenue from units that would not have sold without a discount. It is not full-price value and not profit. |
| `incremental_units_sold_vs_no_discount` | Sum of `max(0, units_sold - units_sold_without_discount)`. |
| `average_discount_percent` | **Unweighted** mean recommended discount over scenarios with remaining stock > 0 and minutes until closing > 0. Each such scenario has equal weight. |
| `revenue_per_available_unit` | `discounted_revenue / available_units`. |

`sold_without_discount = min(remaining_stock, D)`.

## 5. Assumptions and limitations

- Synthetic scenarios, synthetic demand and an assumed demand-response curve.
- No product costs, waste disposal costs, staff costs, taxes or fixed costs are
  modelled. Revenue is not profit, and no profit claim is made.
- No weather, events, competitors, seasonality, shelf-life penalties or
  cannibalisation between products are modelled.
- Category has no special rule in the engine. Prices and categories come from the
  synthetic catalog only for scenario variety.
- Scenario profiles are simple and balanced; real shops have different mixes.
- The result is a method demonstration. Real business validation is not claimed.
