# Discount Recommendation Evaluation (Task 003)

**Data source:** synthetic simulation - demonstration only. No real restaurant
transactions are used. These numbers do not prove real-world sales uplift, and
revenue is not profit (costs are not modelled).

Report file: `evaluation/reports/discount_evaluation.json`
Reproduce:

```bash
python -m training.discount_recommender.evaluation
# or:
python training/evaluate_discount_engine.py
```

Settings: seed 42, 3,000 scenarios (375 per profile), demand-response base case
`response_strength = 0.60`, `saturation_discount = 0.25`, demand noise sigma
0.25. Both strategies use the same scenarios, demand draws and merchant limits.
Definitions and assumptions are in `docs/discount_simulation_assumptions.md` and
`docs/discount_recommendation_methodology.md`.

## 1. Main comparison

| Metric | Intelligent engine | Flat 30% baseline | Difference (engine - flat 30) |
| --- | ---: | ---: | ---: |
| Scenarios | 3,000 | 3,000 | 0 |
| Scenarios with positive stock | 2,625 | 2,625 | 0 |
| Available units | 85,377 | 85,377 | 0 |
| Units sold | 44,965 | 46,373 | -1,408 |
| Remaining unsold units | 40,412 | 39,004 | +1,408 |
| Sell-through rate | 52.6664% | 54.3156% | -1.6492 percentage points |
| Gross sales revenue (before discount, not profit) | PKR 7,334,830.00 | PKR 7,555,400.00 | -PKR 220,570.00 |
| Discounted revenue (after discount, not profit) | PKR 6,536,013.78 | PKR 5,758,850.84 | +PKR 777,162.94 |
| Revenue recovered from otherwise-surplus units | PKR 602,027.74 | PKR 708,682.27 | -PKR 106,654.53 |
| Incremental units sold vs no discount | 4,574 | 5,982 | -1,408 |
| Average discount percentage (unweighted) | 12.7130% | 23.2567% | -10.5437 percentage points |
| Revenue per available unit | PKR 76.5547 | PKR 67.4520 | +PKR 9.1027 |

The average discount is an unweighted mean over the 2,625 scenarios with stock and
selling time. For transparency, weighting by available units gives 14.4990% for
the engine and 23.5166% for flat 30%. Weighting by units sold gives 10.8791% and
23.6582%.

Reading the result:

- The intelligent engine sold **fewer units** and had **1.65 percentage points
  lower sell-through** than the flat 30% baseline. The flat baseline discounts
  more, so under the assumed demand curve it sells more units.
- The intelligent engine gave a much smaller average discount (12.7% vs 23.3%)
  and kept **PKR 777,163 more discounted revenue** on the same scenarios. Its
  revenue per available unit is also higher.
- Revenue recovered from otherwise-surplus units is lower for the engine because
  fewer incremental units were sold. Gross sales revenue (units at original price)
  is lower because fewer units were sold. Neither figure is profit.
- Units are integer simulated units, so small rounding differences can happen.

## 2. Evaluation target

Approved proposal target: **at least 10 percentage points higher sell-through than
the flat 30% strategy in simulation**.

| Item | Value |
| --- | ---: |
| Target gap | +10.0 percentage points |
| Measured gap (engine - flat 30) | -1.6492 percentage points |
| Target achieved | **No** |

The target was **not achieved**. The engine does not beat the flat 30% baseline on
sell-through in this simulation. It beats the baseline on discounted revenue,
revenue per available unit and average discount. The target is reported honestly
and the simulation was not tuned after seeing this result.

## 3. Results by scenario profile

Same scenarios and demand model. Gap is intelligent minus flat 30 in percentage
points. Revenue difference is discounted revenue.

| Profile | Engine sell-through | Flat 30 sell-through | Sell-through gap (pp) | Discounted revenue difference (PKR) | Engine avg discount | Flat avg discount |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| early_window | 87.0805% | 90.4778% | -3.3973 | +292,653.81 | 4.9965% | 24.6733% |
| high_demand | 63.9203% | 65.6567% | -1.7364 | +225,359.24 | 12.2179% | 24.2912% |
| high_surplus | 44.6980% | 46.2224% | -1.5244 | +66,578.94 | 18.1544% | 24.0128% |
| low_demand | 34.1770% | 35.8313% | -1.6543 | +24,070.68 | 15.6389% | 23.4816% |
| low_surplus | 89.8840% | 90.7742% | -0.8902 | +91,468.53 | 7.0907% | 23.5933% |
| near_closing | 8.4263% | 8.6973% | -0.2710 | +1,391.08 | 20.1328% | 23.6643% |
| price_floor_restricted | 60.9181% | 62.6113% | -1.6932 | +75,640.66 | 10.7597% | 19.0805% |
| sold_out | 0.0000% | 0.0000% | 0.0000 | 0.00 | 0.0000% | 0.0000% |

The engine gives a higher discounted revenue in every profile with stock, and a
lower average discount in every profile. It gives lower sell-through in every
profile with stock. The engine is most restrained in early-window and low-surplus
scenarios. In near-closing scenarios both strategies sell only about 8–9% of
stock because little selling time remains.

## 4. Sensitivity analysis

Demand-response assumptions changed; scenarios, stock and demand draws stay the
same. Base case is strength 0.60, saturation 0.25 (bold). The three runs at
strength 0 share the same result because saturation does not matter when demand
does not respond.

| Response strength | Saturation discount | Engine sell-through | Flat 30 sell-through | Sell-through gap (pp) | Discounted revenue difference (PKR) | Target achieved |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0.00 | 0.15 | 47.3090% | 47.3090% | 0.0000 | +883,817.47 | No |
| 0.00 | 0.25 | 47.3090% | 47.3090% | 0.0000 | +883,817.47 | No |
| 0.00 | 0.40 | 47.3090% | 47.3090% | 0.0000 | +883,817.47 | No |
| 0.25 | 0.15 | 50.2548% | 51.1484% | -0.8936 | +829,740.59 | No |
| 0.25 | 0.25 | 49.5005% | 50.3625% | -0.8620 | +820,109.54 | No |
| 0.25 | 0.40 | 48.8492% | 49.6469% | -0.7977 | +822,784.49 | No |
| **0.60** | **0.25** | **52.6664%** | **54.3156%** | **-1.6492** | **+777,162.94** | **No** |
| 0.60 | 0.15 | 54.2570% | 55.7644% | -1.5074 | +811,587.90 | No |
| 0.60 | 0.40 | 51.2363% | 52.8761% | -1.6398 | +762,884.74 | No |
| 1.00 | 0.15 | 58.1609% | 60.0490% | -1.8881 | +819,494.44 | No |
| 1.00 | 0.25 | 55.8698% | 58.0273% | -2.1575 | +763,333.34 | No |
| 1.00 | 0.40 | 53.7803% | 55.9073% | -2.1270 | +743,925.99 | No |

Reading the sensitivity analysis:

- With no demand response (strength 0), both strategies sell the same units and
  the engine keeps the most revenue because it discounts less.
- With stronger demand response, both strategies sell more units. Flat 30% always
  sells more units and has higher sell-through, by 0.8 to 2.2 percentage points.
- Across all 12 demand-response settings, the engine has the same average discount
  (12.7130% vs 23.2567%) and higher discounted revenue. The revenue advantage is
  positive but shrinks when demand responds more strongly (from PKR 883,817 to
  PKR 743,926).
- The +10 percentage point sell-through target is not achieved in any setting.
- The engine stays useful for revenue efficiency and discount restraint across
  scenarios. It does not win on sell-through under the tested assumptions.

## 5. Representative scenarios

Output from `python -m training.discount_recommender.evaluation --show-representative`.
The full outputs, factors and explanations are in the JSON report.

| Scenario | Intelligent discount / price | Flat 30 discount / price | Note |
| --- | ---: | ---: | --- |
| high_demand_low_surplus | 12.0% / PKR 35.20 | 30.0% / PKR 28.00 | Little surplus, high demand: small discount. |
| low_demand_high_surplus | 28.1% / PKR 143.80 | 30.0% / PKR 140.00 | Low demand and high surplus: larger discount under the 50% limit. |
| near_closing_high_surplus | 29.0% / PKR 24.85 | 30.0% / PKR 24.50 | 15 minutes left: time urgency is reduced by the short window. |
| ample_time_low_surplus | 8.4% / PKR 229.00 | 30.0% / PKR 175.00 | Plenty of time and low surplus: strong restraint. |
| price_floor_restriction | 10.0% / PKR 270.00 | 10.0% / PKR 270.00 | Price floor PKR 270 limits both strategies; floor warning shown. |
| sold_out | 0.0% / PKR 120.00 | 0.0% / PKR 120.00 | No stock; sold-out warning. |
| merchant_max_discount_cap | 16.8% / PKR 540.80 | 30.0% / PKR 455.00 | Merchant maximum 30% scales the engine score. |
| missing_remaining_stock | 13.4% / PKR 129.90 | 30.0% / PKR 105.00 | Remaining stock missing; predicted surplus used with a warning. |
| zero_max_discount | 0.0% / PKR 180.00 | 0.0% / PKR 180.00 | Merchant maximum 0% blocks any discount. |
| no_time_remaining | 0.0% / PKR 100.00 | 0.0% / PKR 100.00 | No selling time; no discount. |

## 6. Checks run

```bash
python -m pytest -o addopts="" -q          # full test suite
python -m ruff check .
python -m training.discount_recommender.evaluation
```

The tests cover input validation, zero stock, sold out, little time, high
surplus, low demand, high velocity, merchant limits, price floors (including
sub-cent floor precision), price calculations, explanation consistency,
reproducible simulation, metric calculations (including unweighted average
discount), fair comparison on identical scenarios, sensitivity structure and the
saved report. Task 002 tests also run in the same full suite.

## 7. Limitations

- Synthetic simulation only; no real restaurant transactions or owner review.
- Demand response is an assumed curve. Real customer response may be weaker,
  stronger or shaped differently.
- Revenue is sales revenue, not profit. Costs, waste disposal, staff time and
  taxes are not modelled.
- Profile scenarios are simple and balanced.
- The engine uses fixed policy weights. They were not learned from data.
- The proposal target of +10 percentage points sell-through was not met. The
  engine's measured advantage is on discounted revenue, revenue per available unit
  and lower average discount.
