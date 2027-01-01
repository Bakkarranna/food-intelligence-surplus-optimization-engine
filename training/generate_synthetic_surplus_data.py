"""CLI: generate the synthetic surplus dataset.

Example:
    python training/generate_synthetic_surplus_data.py --seed 42 --n-days 182

Synthetic data only. Writes CSV to data/processed/ (ignored by git).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.surplus_predictor.generator import (  # noqa: E402
    DEFAULT_N_DAYS,
    DEFAULT_SEED,
    DEFAULT_START_DATE,
    generate_synthetic_dataset,
)
from training.surplus_predictor.schema import DATA_SOURCE_LABEL  # noqa: E402
from training.surplus_predictor.validation import validate_dataset  # noqa: E402

DEFAULT_OUTPUT = REPO_ROOT / "data" / "processed" / "synthetic_surplus.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic surplus data.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--start-date", default=DEFAULT_START_DATE)
    parser.add_argument("--n-days", type=int, default=DEFAULT_N_DAYS)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()

    df = generate_synthetic_dataset(
        seed=args.seed, start_date=args.start_date, n_days=args.n_days
    )
    result = validate_dataset(df)
    if not result.is_valid:
        raise SystemExit("Validation failed: " + "; ".join(result.errors))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    print(
        json.dumps(
            {
                "data_source": DATA_SOURCE_LABEL,
                "rows": len(df),
                "columns": list(df.columns),
                "seed": args.seed,
                "start_date": args.start_date,
                "n_days": args.n_days,
                "output": str(output),
                "validation": "passed",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
