# Surplus and Discount Service

Integration layer for Task 004. It connects the Task 002 surplus predictor with
the Task 003 discount engine. Synthetic data only: results are a demonstration,
not real-world validation.

## Files

- `schemas.py` — validated merchant observation and combined response schemas.
- `model_store.py` — loads the versioned Task 002 artifact and checks metadata.
- `service.py` — end-to-end validation, prediction, prediction checks and
  recommendation mapping.
- `errors.py` — clear error types for missing artifacts and invalid predictions.
- `evaluation.py` — integrated synthetic evaluation and report writer.

## Run the integrated evaluation

Train the Task 002 artifact first if it is missing (artifacts are not committed):

```bash
python training/train_surplus_models.py
python -m training.surplus_discount_service.evaluation --scenarios 160
```

The evaluation writes `evaluation/reports/integrated_pipeline_evaluation.json`.
It does not change the Task 002 or Task 003 reports.

## Rules

- No training runs during requests. The API reads an existing artifact lazily on
  the first positive-stock request.
- Zero remaining stock uses a deterministic sold-out rule
  (`prediction_source = "deterministic_sold_out"`) with zero predicted surplus and
  no model load or call. Positive stock uses the model
  (`prediction_source = "model_inference"`).
- Predicted surplus maps to `predicted_surplus_quantity`. It is never added to
  current remaining stock.
- Target columns (`final_leftover_quantity`, `final_sold_quantity`) are never
  accepted as inputs.
- Predicted surplus above current remaining stock returns an explicit error.
  The service never clips a contradictory prediction.
- Merchant velocity, maximum discount and minimum selling price come from the
  merchant observation input.
