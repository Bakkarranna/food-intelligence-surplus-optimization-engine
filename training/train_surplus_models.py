"""CLI: run the surplus prediction baseline and model comparison experiment.

Example:
    python training/train_surplus_models.py

Writes:
- data/processed/synthetic_surplus.csv (ignored by git)
- artifacts/models/surplus/<version>/model.joblib + metadata.json (ignored by git)
- evaluation/reports/surplus_experiment.json (small metrics report)
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.surplus_predictor.experiment import main  # noqa: E402

if __name__ == "__main__":
    main()
