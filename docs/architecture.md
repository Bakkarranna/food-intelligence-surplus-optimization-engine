# Project Architecture

## Goal

Give a small food business a simple daily estimate of surplus stock and an explainable
discount suggestion. Keep the system small enough to run on a modest Windows laptop with
CPU only.

## Components

```
+--------------------+        HTTP         +------------------+
| Streamlit merchant |  -------------->   | FastAPI service  |
| demo (streamlit_app|                    | (app/)           |
+--------------------+                    +------------------+
                                            |  |  |
                    +-----------------------+  |  +-----------------------+
                    |                          |                          |
            +-------v--------+     +-----------v---------+     +----------v---------+
            | Surplus model  |     | Discount rules      |     | Image classifier   |
            | artifact       |     | (explainable)       |     | artifact (later)   |
            +----------------+     +---------------------+     +--------------------+
                    ^                          ^                          ^
                    |                          |                          |
            +-------+--------------------------+--------------------------+
            | Training scripts (training/) -> artifacts/models/ + MLflow  |
            +---------------------------------------------------------------+
```

## Main decisions

1. **Training is separate from inference.** `training/` writes artifacts. `app/` only reads
   artifacts. No training code runs inside the API.
2. **Versioned artifacts.** Each artifact lives in `artifacts/models/<name>/<version>/`
   with a metadata file (version, features, metrics, data source). Artifacts are not
   committed to git. Small metadata files are kept.
3. **Surplus prediction first.** Three candidate models: Linear Regression, Random Forest and
   XGBoost. The best model by validation score is saved. The same split and seed are used
   for all three.
4. **Rule-based recommendations.** Discount rules are plain, readable logic based on
   predicted surplus, observed remaining stock, time to closing, historical demand, recent
   sales velocity and merchant limits. Each suggestion carries a short explanation.
5. **Safe API.** Pydantic validates inputs. Errors return safe messages. File size and type
   are checked for image uploads. The API works without a trained model and returns a clear
   error if the artifact is missing.
6. **Integration service.** `training/surplus_discount_service/` validates the merchant
   observation, builds the Task 002 feature row, calls `predict_surplus`, checks the
   prediction against current remaining stock, then calls Task 003
   `recommend_discount`. It caches the loaded model artifact and never trains during a
   request. Target columns are rejected and contradictory predictions return an error.
7. **Structured logging.** One JSON log line per request with request ID, model version,
   latency and confidence. No image content or personal data in logs.

## API endpoints

| Method | Path | Purpose | State |
| --- | --- | --- | --- |
| GET | `/health` | Service status and version | Implemented |
| POST | `/api/v1/surplus-discount/recommend` | Integrated surplus prediction and discount recommendation | Implemented (synthetic model; separate endpoints not built) |
| POST | `/predict/surplus` | Predicted surplus only for a sale period | Planned |
| POST | `/recommend/discount` | Discount suggestion only with explanation | Planned |
| POST | `/classify` | Food type from an image (secondary) | Planned |

## Repository layout

- `app/` — FastAPI service, config, logging and integrated endpoint route.
- `training/` — model training scripts and the `surplus_discount_service/` integration layer.
- `data/` — data notes and generators (datasets ignored).
- `evaluation/` — evaluation scripts and reports.
- `streamlit_app/` — merchant demo UI.
- `tests/` — pytest tests.
- `docs/` — design documents.
- `notebooks/` — Colab and exploration notebooks.
- `artifacts/models/` — versioned model artifacts (ignored by git).
- `.github/workflows/` — continuous integration.

## Runtime targets

- Python 3.11 or newer.
- CPU inference on a modest Windows laptop.
- Training on Google Colab or a laptop CPU.
- Docker for local execution of the API.
