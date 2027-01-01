# Data Strategy and Synthetic-Data Limitations

## Current state

**Real business data is not available.** No business has confirmed yet that it can provide
daily prepared, sold and leftover quantities. No owner interviews have been recorded yet.

Instructor feedback asked for:

1. Anonymised findings from two Faisalabad food-business owners or managers.
2. Confirmation that businesses can provide daily prepared, sold and leftover quantities.
3. Clear presentation of synthetic-data forecasts as a demonstration, not proof of
   real-world performance.

Items 1 and 2 are still open. This document will be updated with real, approved findings
when they exist. Until then, no business validation is claimed.

## Synthetic data plan

A generator script in `data/` will create a documented synthetic dataset. Every synthetic
table, chart and report must carry a visible label: **Synthetic data — demonstration only**.

The generator will model:

- daily prepared quantity per product category,
- daily sold quantity,
- leftover (surplus) quantity,
- day of week, weekend and holiday flags,
- weather or season indicators (simple, documented),
- price and shelf life in days.

Each field and each relation in the generator will be documented as an assumption. The
assumptions must be simple and stated. The generator uses a fixed random seed for
reproducibility.

## Limits of synthetic data

- Synthetic patterns come from our assumptions, not from real customers.
- A model can score well on synthetic data because the data is easy and regular.
- Real surplus depends on weather, events, competition, staff choices and other factors
  that the generator does not capture.
- Metrics on synthetic data show that the pipeline works. They are **not** evidence of
  real-world accuracy.

## Rules

- Never commit datasets or uploaded images.
- Never mix real and synthetic rows without marking each row's source.
- Every evaluation report states the data source.
- If real data arrives later, it will be anonymised, kept local, and reported separately
  from synthetic results.
