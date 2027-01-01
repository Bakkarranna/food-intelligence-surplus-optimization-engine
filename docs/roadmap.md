# Development Roadmap

Order follows instructor feedback: surplus prediction and discount recommendation first.

| Phase | Work | State |
| --- | --- | --- |
| 0 | Repository initialization, docs, CI, base API, logging | Done |
| 1 | Synthetic surplus data generator with documented assumptions | Done (synthetic data only) |
| 2 | Surplus model training (Linear Regression, Random Forest, XGBoost), validation-based selection, versioned artifacts, MLflow | Done (synthetic baseline experiment) |
| 3 | Surplus prediction endpoint with input validation and structured logs | Integrated prediction + discount endpoint done; separate prediction endpoint planned |
| 4 | Explainable rule-based discount recommendation and endpoint | Engine, constraints, explanation, simulation and integrated endpoint done; separate discount endpoint planned |
| 5 | Streamlit merchant demo: review, accept, edit or reject suggestions | Planned |
| 6 | Evaluation report, golden dataset, automated tests | Discount and integrated pipeline reports and automated tests done; golden dataset planned |
| 7 | Food image classifier (MobileNetV2) as a secondary feature | Later |

## Open questions

- Can two Faisalabad food businesses provide anonymised daily prepared, sold and leftover
  quantities? (Required for real data.)
- Which fields are realistic to collect daily from a small shop?

## Working rules

- Work in small increments. One focused commit per task.
- Report real command output. Never invent results.
- Keep training separate from inference.
- Update docs when assumptions change.
