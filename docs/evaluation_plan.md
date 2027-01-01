# Model Evaluation Plan

## Surplus prediction

**Task:** predict surplus quantity for a product and sale period from documented inputs.

**Models:** Linear Regression (baseline), Random Forest, XGBoost.

**Data split:** time-based split when possible (train on earlier days, validate on later
days) so that evaluation reflects forecasting forward. If a time split is not practical, use
a fixed random split with a stated seed. All models use the same split.

**Model selection:** choose the model with the best validation score on the primary metric.
The selection rule and the metrics are fixed before training.

**Metrics:**

| Metric | Meaning |
| --- | --- |
| MAE | Mean absolute error in surplus units. Easy to explain to a merchant. |
| RMSE | Root mean squared error. Penalises large misses. |
| R² | Share of variance explained. Context only. |
| Baseline MAE | Error of a simple baseline (for example, the mean by day of week). A model must beat it to be useful. |

All metrics will be reported with the data source label (synthetic or real).

**Error analysis:**

- Errors by product category.
- Errors by day of week.
- Cases where the model over-predicts surplus (leads to too much discount) and
  under-predicts surplus (leads to waste).

## Discount recommendation

Rules are deterministic logic. Evaluation checks that:

- each rule gives the expected discount for test inputs,
- each suggestion includes a readable explanation,
- discount limits and price floors are respected,
- both strategies run on identical synthetic scenarios in simulation,
- the simulation reports sell-through, units sold, unsold units, gross and discounted
  revenue, recovered revenue, average discount and revenue per available unit,
- sensitivity analysis tests different demand-response assumptions.

These are synthetic simulation checks, not real-world sales validation. Revenue is not
profit. See [docs/discount_evaluation.md](discount_evaluation.md).

## Integrated pipeline

Evaluation of the combined Task 002 and Task 003 service checks:

- prediction and recommendation outputs match direct standalone calls,
- merchant discount limits and price-floor constraints are respected,
- contradictory predictions above remaining stock are rejected, not clipped,
- invalid inputs are rejected,
- repeated requests give stable recommendations,
- execution time is measured and reported on the local machine.

See [docs/integrated_pipeline_evaluation.md](integrated_pipeline_evaluation.md) and
`evaluation/reports/integrated_pipeline_evaluation.json`. These are synthetic checks,
not real-world validation.

## Image classification (secondary)

- Top-1 and top-3 accuracy on a held-out split, per class.
- Confusion matrix.
- Metrics are reported only after real training runs.
- The classifier is evaluated for food *type*, never for freshness or safety.

## Testing and reporting

- Unit tests cover logic, validation and error paths.
- Integration tests cover API endpoints end to end.
- A golden dataset checks that fixed inputs give expected outputs for a fixed artifact
  version.
- Evaluation scripts read saved artifacts and write a report into `evaluation/`.
- No metric is written down before the script that produces it has run.

## Reproducibility

- Fixed random seeds.
- Pinned artifact versions.
- The data source (synthetic or real) is recorded with every report.
