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

1. Trains or loads the versioned Task 002 artifact, then loads it through the
   service. The local run used `artifacts/models/surplus/v1/` with the
   `random_forest` artifact.
2. Builds 160 synthetic merchant observations from the Task 003 scenario profiles,
   using product shelf life and closing time from the synthetic product catalog.
   Dates and times are synthetic.
3. Calls the real service for each observation. The service builds the Task 002
   feature row, calls `predict_surplus`, checks the prediction, maps fields to
   Task 003 and calls `recommend_discount`.
4. Compares each successful integrated result with direct calls to the standalone
   Task 002 and Task 003 functions on the same inputs.
5. Runs 15 invalid-input cases and checks that all are rejected.
6. Repeats 25 successful requests to check reproducibility.
7. Measures service call time on the local Windows machine.
8. Writes the JSON report and failure examples.

## Results (160 synthetic scenarios, seed 42)

### Pipeline results

| Metric | Result |
| --- | --- |
| Successful requests | 140 / 160 (87.5%) |
| Contradictory predictions rejected | 20 |
| Other prediction errors | 0 |
| Mean predicted surplus | 17.61 units |
| Predicted surplus range | 0.0146 to 69.128 units |
| Mean recommended discount | 14.195% |
| Discount range | 0.0% to 38.5% |
| Discounted price range | PKR 23.17 to PKR 573.30 |
| Total warnings | 20 |
| Scenarios with a merchant price floor | 51 |
| Price-floor violations | 0 |
| Scenarios where the price floor was binding | 14 |
| Maximum-discount violations | 0 |
| Price formula violations | 0 |

### Failure cases

All 20 failures were `sold_out` profile scenarios where current remaining stock is
zero. The Random Forest artifact predicted a small positive leftover (about 0.01
to 0.14 units) for these rows. The service rejected each one as a contradictory
prediction because predicted surplus cannot exceed zero remaining stock. The
service did not clip these outputs.

This is a real weakness of using the current Task 002 model output directly for a
sold-out observation. A future separate prediction endpoint or a retrained model
could handle this case explicitly, but that is outside this task. The failure is
reported honestly and lowers the integrated success rate to 87.5%.

### Component comparison

For all 140 successful requests:

- Prediction mismatches against direct Task 002 calls: **0**.
- Recommendation mismatches against direct Task 003 calls: **0**.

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
- Exact serialization mismatches: **13**. These come from tiny floating-point
  differences (about `1e-14`) in Random Forest tree sums because the artifact uses
  `n_jobs=-1`.
- Reproducible under the stated tolerance: **true**.

### Execution time

Measured for the full service call (prediction plus recommendation) on the local
machine:

| Set | Count | Mean | Median | p95 | Max |
| --- | --- | --- | --- | --- | --- |
| All requests | 160 | 244.885 ms | 197.38 ms | 412.886 ms | 981.271 ms |
| Successful requests | 140 | 251.0 ms | 200.086 ms | 414.741 ms | 981.271 ms |

Total time for all 160 calls was about 39.18 seconds. Latency varies by machine
and load.

## Limitations

- Synthetic scenarios and a synthetic-trained model only.
- The served `sold_out` rows show that the model can predict a small positive
  leftover when remaining stock is zero. The pipeline rejects these predictions.
- No revenue or profit evaluation is part of this integrated report.
- No real merchant data, owner interviews or real-world validation exist yet.
- The integrated report does not tune the model, weights or simulation to get
  favorable numbers.
