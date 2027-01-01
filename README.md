# Food Intelligence and Surplus Optimization Engine

PSEB AI Engineering Bootcamp capstone project.

## The real problem

Small restaurants, cafes and bakeries in Faisalabad, Pakistan often prepare food without a
reliable forecast of how much will sell. Unsold food becomes waste and lost income. Many
owners also lack a simple way to decide how much discount to offer, and when, to sell
leftover stock before it loses value.

The project shows how a small, explainable tool can help a merchant:

- estimate likely surplus for a day or a shift,
- get a clear discount suggestion for that surplus,
- accept, edit or reject the suggestion.

## Approved scope

The original proposal has five MVP functions. Per instructor feedback (46/50), the work
prioritises surplus prediction and discount recommendation. Image classification comes later
as a secondary feature.

| # | Function | Priority | State |
| --- | --- | --- | --- |
| 1 | Surplus inventory prediction (Linear Regression, Random Forest, XGBoost; best model chosen by validation score) | Primary | Baseline experiment and integrated inference endpoint done on synthetic data; separate prediction endpoint not started |
| 2 | Explainable rule-based discount recommendation | Primary | Engine, constraints, simulation, evaluation and integrated endpoint done on synthetic scenarios; separate discount endpoint not started |
| 3 | FastAPI service and Streamlit merchant demo | Supporting | `/health` and integrated `/api/v1/surplus-discount/recommend` endpoint; Streamlit demo not started |
| 4 | Testing, golden dataset evaluation, structured logging, reproducible reports | Supporting | Core tests and synthetic reports done; golden dataset not started |
| 5 | Food image classification (PyTorch MobileNetV2) | Secondary | Not started |

**Out of scope:** LLM, RAG, payments, delivery, customer accounts, loyalty programs and
full restaurant commerce features. The image classifier identifies *food type only*. It
does **not** judge freshness or safety.

## Data notice

Real business data is **not available** at this time. Development and evaluation will use
**documented synthetic data**. Synthetic-data results are a **demonstration** of the method,
not proof of real-world performance. See [docs/data_strategy.md](docs/data_strategy.md).

No interview findings have been collected yet. No business validation is claimed.

## Planned architecture

```
Streamlit merchant UI  --->  FastAPI service  --->  Model artifacts (versioned)
                                    |
                                    +-->  Structured JSON logs (request ID, latency, confidence)
Training scripts (Colab / laptop) --> data/ --> artifacts/models/ + MLflow run records
```

| Layer | Technology |
| --- | --- |
| API | Python, FastAPI, Pydantic |
| UI demo | Streamlit |
| Surplus models | scikit-learn, XGBoost, pandas, joblib |
| Image model (later) | PyTorch, MobileNetV2, OpenCV |
| Tracking | MLflow (local) |
| Tests | pytest |
| Lint | ruff |
| CI | GitHub Actions |
| Container | Docker (CPU only) |

More detail: [docs/architecture.md](docs/architecture.md).

## Repository layout

```
app/              FastAPI backend (config, logging, endpoints)
training/         Model training scripts (separate from inference)
data/             Data notes and generators; datasets are not committed
evaluation/       Evaluation scripts and reports
streamlit_app/    Streamlit merchant demonstration
tests/            pytest unit and integration tests
docs/             Architecture, data, evaluation, responsible AI, roadmap
notebooks/        Colab / exploration notebooks
artifacts/models/ Versioned model artifacts (not committed)
.github/workflows CI workflow
```

## Local setup

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash; use .venv/bin/activate on Linux/macOS
pip install -r requirements-dev.txt
cp .env.example .env
```

## Run the API

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Health check: `GET http://127.0.0.1:8000/health`

Integrated endpoint: `POST http://127.0.0.1:8000/api/v1/surplus-discount/recommend`

Each response has an `X-Request-ID` header. Each request writes one JSON log line with
`request_id`, `method`, `path`, `status_code`, `latency_ms`, `model_version` and
`confidence`. Uploaded images and personal data are never logged.

## Run checks

```bash
ruff check .
pytest -q
```

## Docker

```bash
docker compose up --build
```

## Synthetic data and surplus experiment

```bash
python training/generate_synthetic_surplus_data.py   # writes data/processed/ (ignored)
python training/train_surplus_models.py              # writes artifact + metrics report
python -m training.surplus_predictor.stability       # validation-only stability report
python -m training.surplus_predictor.explore         # writes exploration figures (ignored)
```

See [docs/data_dictionary.md](docs/data_dictionary.md),
[docs/synthetic_data_assumptions.md](docs/synthetic_data_assumptions.md),
[docs/surplus_prediction_experiment.md](docs/surplus_prediction_experiment.md) and
[docs/surplus_baseline_audit.md](docs/surplus_baseline_audit.md).

## Discount recommendation engine

Rule-based, explainable logic (not a trained model). It uses the upstream predicted
surplus, observed remaining stock, time to closing, historical demand, recent sales
velocity and merchant limits.

```bash
python -m training.discount_recommender.evaluation   # writes evaluation report
python training/evaluate_discount_engine.py          # same evaluation via script
python -m training.discount_recommender.evaluation --show-representative
```

Report: `evaluation/reports/discount_evaluation.json` (synthetic simulation only).
See [docs/discount_recommendation_methodology.md](docs/discount_recommendation_methodology.md),
[docs/discount_simulation_assumptions.md](docs/discount_simulation_assumptions.md) and
[docs/discount_evaluation.md](docs/discount_evaluation.md).

## Integrated surplus and discount pipeline

`training/surplus_discount_service/` connects the Task 002 predictor and the Task 003
engine. It validates merchant input, predicts surplus, checks the prediction against
remaining stock and returns a combined explanation and recommendation through
`POST /api/v1/surplus-discount/recommend`.

```bash
python -m training.surplus_discount_service.evaluation --scenarios 160
```

Report: `evaluation/reports/integrated_pipeline_evaluation.json` (synthetic scenarios
and synthetic-trained model only). See [docs/integrated_pipeline_methodology.md](docs/integrated_pipeline_methodology.md),
[docs/api_usage.md](docs/api_usage.md) and
[docs/integrated_pipeline_evaluation.md](docs/integrated_pipeline_evaluation.md).

## Google Colab

Training notebooks will run on Colab (CPU or T4). The saved model artifacts are copied back
to `artifacts/models/` for local CPU inference. No Colab-specific code is needed in `app/`.

## Documentation

- [Architecture](docs/architecture.md)
- [Data strategy and synthetic-data limitations](docs/data_strategy.md)
- [Model evaluation plan](docs/evaluation_plan.md)
- [Responsible AI and limitations](docs/responsible_ai.md)
- [Discount recommendation methodology](docs/discount_recommendation_methodology.md)
- [Discount simulation assumptions](docs/discount_simulation_assumptions.md)
- [Discount evaluation report](docs/discount_evaluation.md)
- [Discount integration interface](docs/discount_integration_interface.md)
- [Integrated pipeline methodology](docs/integrated_pipeline_methodology.md)
- [API usage](docs/api_usage.md)
- [Integrated pipeline evaluation](docs/integrated_pipeline_evaluation.md)
- [Development roadmap](docs/roadmap.md)
