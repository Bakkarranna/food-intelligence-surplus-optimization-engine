# Integrated Pipeline Evaluation

**Data source: synthetic scenarios and a synthetic-trained Task 002 model.**
This is a demonstration only. It is not validation in real restaurants.

Report file: `evaluation/reports/integrated_pipeline_evaluation.json`.

This is a separate evaluation. It does not replace or change
`evaluation/reports/surplus_experiment.json` or
`evaluation/reports/discount_evaluation.json`.

## Method

Run:

```bash
python -m training.surplus_discount_service.evaluation --scenarios 160
```

The evaluation:

1. Loads the versioned Task 002 artifact lazily through the service. The local run
   used `artifacts/models/surplus/v1/` with the `random_forest` artifact.
2. Builds 160 synthetic merchant observations from the Task 003 scenario profiles,
   using product shelf life and closing time from the synthetic product catalog.
   Dates and times are synthetic. Scenario generation, seed and profiles are
   unchanged from the first Task 004 run.
3. Calls the real service for each observation. For `current_remaining_quantity ==
   0`, the service uses the deterministic sold-out rule and does not load or call
   the model. Otherwise it builds the Task 002 feature row, calls `predict_surplus`,
   checks the prediction, maps fields to Task 003 and calls `recommend_discount`.
4. Checks every response by its `prediction_source`:
   - `model_inference`: compares with direct Task 002 and Task 003 calls on the same
     inputs.
   - `deterministic_sold_out`: checks zero predicted surplus and compares the
     recommendation with the standalone Task 003 engine given zero predicted surplus.
5. Runs 15 invalid-input cases and checks that all are rejected.
6. Repeats 25 successful requests to check reproducibility.
7. Measures service call time on the local Windows machine.
8. Writes the JSON report.

## Deterministic sold-out path

The Task 002 Random Forest can predict a small positive leftover for rows where the
observed remaining stock is zero. A sold-out product cannot have positive surplus, so
zero remaining stock is handled before model loading or inference:

- Detection: `current_remaining_quantity == 0` after input validation.
- The model artifact is not loaded and `predict_surplus` is not called.
- Response has `predicted_surplus_quantity = 0.0`.
- Response has `prediction_source = "deterministic_sold_out"`.
- Model fields identify that no model was used (`model_name = "not_invoked"`,
  `selected_model = "deterministic_sold_out"`, `data_source =
  "deterministic_business_rule"`).
- Task 003 receives `predicted_surplus_quantity = 0` and
  `current_remaining_quantity = 0`. It returns zero discount, zero discount amount
  and the original price, with a sold-out warning and explanation.

For positive remaining stock, the normal ML path is unchanged. A positive-stock
prediction above remaining stock is still rejected as a contradictory prediction and
is never clipped.

## Results (160 synthetic scenarios, seed 42)

### Pipeline results

| Metric | Result |
| --- | --- |
| Total scenarios | 160 |
| Successful requests | 160 / 160 (100%) |
| Model-inference requests | 140 |
| Deterministic sold-out requests | 20 |
| Other rejected scenarios (contradictory or prediction errors) | 0 |
| Deterministic sold-out rule checks | 20 / 20 passed |
| Mean predicted surplus | 15.41 units |
| Predicted surplus range | 0.0 to 69.128 units |
| Mean recommended discount | 12.421% |
| Discount range | 0.0% to 38.5% |
| Discounted price range | PKR 23.17 to PKR 650.00 |
| Total warnings | 41 |
| Scenarios with a merchant price floor | 56 |
| Price-floor violations | 0 |
| Scenarios where the price floor was binding | 14 |
| Maximum-discount violations | 0 |
| Price formula violations | 0 |

The 160 successes are verified, not assumed. Each response is counted by its
`prediction_source`, and every success is checked against either the standalone
model/engine or the deterministic rule. All 20 deterministic sold-out checks passed;
all 140 model-inference comparisons matched.

### Component comparison

- Model-inference requests compared with direct Task 002 and Task 003 calls: **140**.
  - Prediction mismatches: **0**.
  - Recommendation mismatches: **0**.
- Deterministic sold-out requests compared with Task 003 given zero surplus: **20**.
  - Mismatches: **0**.

The integration layer does not change the intended behavior of either component.

### Invalid-input handling

All 15 invalid cases were rejected. The cases covered negative remaining stock,
negative prepared stock, remaining stock above prepared stock, negative and zero
prices, negative demand, negative sales velocity, maximum discount above 100% and
below 0%, minimum price above original price, negative minimum price, time mismatch,
invalid time format, missing `product_id`, and an extra target field
`final_leftover_quantity`.

### Reproducibility

25 successful requests were repeated:

- Recommendation mismatches: **0**.
- Prediction mismatches beyond tolerance `1e-9`: **0**.
- Maximum absolute prediction difference: **7.11e-15**.
- Exact serialization mismatches: **7**.

The exact serialization mismatches are ordinary floating-point variation. The Random
Forest artifact uses `n_jobs=-1`, so parallel tree sums can differ in the last
floating-point bits for the same row (observed differences are about `1e-15`). The
service does not round model predictions and does not change model behavior.
Predictions are compared with a numerical tolerance of `1e-9`. Recommendation outputs
match exactly in every repeat. Reproducible under the stated tolerance: **true**.

### Execution time

Measured for the full service call on the local machine:

| Set | Count | Mean | Median | p95 | Max | Total |
| --- | --- | --- | --- | --- | --- | --- |
| All requests | 160 | 184.06 ms | 186.959 ms | 282.65 ms | 833.163 ms | 29.45 s |
| Successful requests | 160 | 184.06 ms | 186.959 ms | 282.65 ms | 833.163 ms | 29.45 s |

Sold-out requests skip the model call and are faster. Latency varies by machine and
load.

## Limitations

- Synthetic scenarios and a synthetic-trained model only.
- Zero remaining stock uses a fixed business rule (zero surplus, zero discount). This
  is correct by definition, but it does not test model behavior for those rows.
- No revenue or profit evaluation is part of this integrated report.
- No real merchant data, owner interviews or real-world validation exist yet.
- The integrated report does not tune the model, weights or simulation to get
  favorable numbers.
