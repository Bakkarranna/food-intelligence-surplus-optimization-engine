# Training

Training code lives here and is kept separate from inference in `app/`.

Implemented scripts:

- `generate_synthetic_surplus_data.py` — build the documented synthetic surplus dataset.
- `train_surplus_models.py` — train Linear Regression, Random Forest and XGBoost. Select the
  best model by validation MAE. Save artifacts with a version and metadata.
- `surplus_predictor/` — package with schema, generator, validation, split, models,
  experiment runner, validation-only stability checks (`stability.py`) and exploration
  figures.
- `evaluate_discount_engine.py` and `discount_recommender/` — explainable rule-based
  discount engine, merchant constraints, explanation, representative scenarios,
  synthetic simulation, sensitivity analysis and report writer.

Planned scripts (not implemented yet):

- `train_image_classifier.py` — fine-tune MobileNetV2 on a small food image dataset (later).

Rules:

- No training code imports the API layer.
- Artifacts go to `artifacts/models/<name>/<version>/` with a metadata JSON file.
- Datasets and model weights are not committed.
- MLflow records parameters, metrics and artifact locations locally (`mlruns/`).
