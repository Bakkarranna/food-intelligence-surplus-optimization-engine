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
- `surplus_discount_service/` — integration service that connects Task 002 prediction
  and Task 003 recommendation. Includes schemas, model artifact loader, service,
  errors and integrated evaluation.
- `evaluate_integrated_pipeline.py` — run the integrated synthetic pipeline evaluation.

Planned scripts (not implemented yet):

- `train_image_classifier.py` — fine-tune MobileNetV2 on a small food image dataset (later).

Rules:

- No training code imports the API layer. The integration service only reads saved
  artifacts during requests and does not train models.
- Artifacts go to `artifacts/models/<name>/<version>/` with a metadata JSON file.
- Datasets and model weights are not committed.
- MLflow records parameters, metrics and artifact locations locally (`mlruns/`).
