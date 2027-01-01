# Synthetic Data Assumptions

**Synthetic data — demonstration only.** This dataset is generated from the assumptions
below. It is **not** collected from real Faisalabad restaurants and makes no claim about
their real demand, prices or waste. Real business data is not available yet.

Generator: `training/surplus_predictor/generator.py`
Validation: `training/surplus_predictor/validation.py`
Product catalog and constants: `generator.py` (`PRODUCT_CATALOG`, `CATEGORY_WEEKDAY_FACTORS`).

## Reproducibility

- Fixed seed (default 42), start date (default 2025-01-01) and day count (default 182).
- The same seed and settings always produce the same rows. A test checks this.
- Random numbers come from `numpy.random.default_rng(seed)` in a fixed loop order:
  day → product → early snapshot → near-closing snapshot.

## Assumptions, in order

1. **Catalog.** 22 products across 7 categories: bakery, rice, curry, grill, snack,
   beverage, dessert. Each product has an assumed base daily demand, price in PKR,
   shelf life in days, closing time and a preparation bias.
2. **Weekday effect.** Each category has a 7-value weekday factor (Monday…Sunday).
   Weekends (Saturday, Sunday) are higher for most categories. Friday is also higher for
   rice, curry, grill and dessert.
3. **Expected demand.**
   `expected_demand = base_daily_demand × weekday_factor × lognormal(0, 0.10)`.
   The lognormal term is a small day-level random shock.
4. **Actual demand.**
   `actual_demand = round(normal(expected_demand, 0.18 × expected_demand))`, clipped at 0.
   Sales variability is 18% of expected demand.
5. **Prepared quantity.**
   `prepared = max(1, round(expected_demand × prep_bias × uniform(0.90, 1.10)))`.
   `prep_bias` is above 1 for products that tend to be over-prepared (for example snack
   and dessert items) and below 1 for products that sometimes sell out (for example
   chicken karahi order and soft drink bottle).
6. **Final outcome.**
   `final_sold = min(prepared, actual_demand)` and
   `final_leftover = prepared - final_sold`.
   This guarantees `0 ≤ final_sold ≤ prepared`, `final_leftover ≥ 0`, and that leftover is
   exactly consistent with prepared and sold.
7. **Sold out.** When `actual_demand ≥ prepared`, final leftover is 0. This happens often
   enough for zero-leftover rows to exist.
8. **Closing time.** Varies by product, between 20:00 and 23:30. Snack items close early,
   grill items close late.
9. **Selling window and snapshots.** The assumed selling window is 480 minutes.
   Each product-day gets one early snapshot (150–240 minutes before closing) and one
   near-closing snapshot (30–75 minutes before closing).
10. **Sales pace at observation.**
    `progress = clip((480 - minutes_until_closing) / 480, 0.05, 0.98)`.
    `sold_at_observation = round(final_sold × progress × uniform(0.90, 1.10))`, then
    clipped so that `0 ≤ sold_at_observation ≤ final_sold ≤ prepared` and that the
    near-closing snapshot is never below the early snapshot.
11. **Historical demand.** Mean `final_sold` of the same product over the previous 7
    calendar days. It never uses the current or future day. For the first 7 days it uses
    the catalog base demand as a stated fallback.

## What the synthetic data does not capture

- Real customer counts, weather, holidays, exams, weddings, local events or competition.
- Staff choices, recipe changes or price changes over time.
- Real waste, spoilage, donations or staff meals.
- Real differences between businesses, locations or seasons.

## Why synthetic metrics can look strong

The generator is regular and low-noise compared with real life. A model can score well
because the relation between prepared quantity, sold-so-far and leftover is simple. Any
metric in `docs/surplus_prediction_experiment.md` shows that the **pipeline works** on
synthetic data. It is **not** evidence of real-world accuracy.

One relation is especially direct. The selling window is a fixed 480 minutes, so
`progress = (480 - minutes_until_closing) / 480` is known exactly. And
`sold_quantity_at_observation = final_sold × progress × pace` with pace in 0.9–1.1.
So `prepared - sold_quantity_at_observation / progress` already estimates leftover
with test MAE 2.2680, slightly better than the Random Forest (2.3152). This formula is
now reported as the analytical baseline (`analytical_progress_inverse`). The model
mostly learns this generator formula. See `docs/surplus_baseline_audit.md` section 4.
