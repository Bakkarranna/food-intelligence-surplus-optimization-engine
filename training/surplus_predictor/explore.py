"""Exploratory analysis figures for the synthetic surplus dataset.

Writes PNG files to artifacts/figures/surplus/ (not committed).
All figures are labelled as synthetic demonstration data.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from training.surplus_predictor.generator import (  # noqa: E402
    DEFAULT_N_DAYS,
    DEFAULT_SEED,
    DEFAULT_START_DATE,
    generate_synthetic_dataset,
)
from training.surplus_predictor.schema import DATA_SOURCE_LABEL  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIGURES_DIR = REPO_ROOT / "artifacts" / "figures" / "surplus"
LABEL = "Synthetic data - demonstration only"


def _save(fig, path: Path) -> None:
    fig.suptitle(LABEL, fontsize=9, color="dimgray", y=0.995)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def make_figures(df: pd.DataFrame, output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # One row per product-day for day-level figures.
    daily = df.drop_duplicates(subset=["observation_date", "product_id"])

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(daily["prepared_quantity"], daily["final_sold_quantity"], s=6, alpha=0.35)
    limit = max(daily["prepared_quantity"].max(), daily["final_sold_quantity"].max())
    ax.plot([0, limit], [0, limit], color="crimson", linestyle="--", linewidth=1,
            label="sold = prepared")
    ax.set_xlabel("Prepared quantity")
    ax.set_ylabel("Final sold quantity")
    ax.set_title("Prepared versus sold quantity")
    ax.legend()
    path = output_dir / "prepared_vs_sold.png"
    _save(fig, path)
    written.append(path)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(daily["final_leftover_quantity"], bins=30, color="steelblue", edgecolor="white")
    ax.set_xlabel("Final leftover quantity")
    ax.set_ylabel("Product-days")
    ax.set_title("Leftover quantity distribution")
    path = output_dir / "leftover_distribution.png"
    _save(fig, path)
    written.append(path)

    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    by_weekday = [
        daily.loc[daily["weekday_name"] == name, "final_sold_quantity"] for name in weekday_order
    ]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot(by_weekday, tick_labels=[name[:3] for name in weekday_order])
    ax.set_xlabel("Weekday")
    ax.set_ylabel("Final sold quantity")
    ax.set_title("Demand by weekday")
    path = output_dir / "demand_by_weekday.png"
    _save(fig, path)
    written.append(path)

    by_category = daily.groupby("category")["final_leftover_quantity"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    by_category.plot(kind="bar", ax=ax, color="darkseagreen")
    ax.set_xlabel("Category")
    ax.set_ylabel("Mean leftover quantity")
    ax.set_title("Surplus by product category")
    path = output_dir / "surplus_by_category.png"
    _save(fig, path)
    written.append(path)

    remaining_by_window = (
        df.groupby(pd.cut(df["minutes_until_closing"], bins=[0, 60, 120, 180, 240, 300]),
                   observed=True)["remaining_quantity_at_observation"]
        .mean()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(
        range(len(remaining_by_window)),
        remaining_by_window["remaining_quantity_at_observation"],
        marker="o",
        color="darkorange",
    )
    ax.set_xticks(range(len(remaining_by_window)))
    ax.set_xticklabels(
        [str(interval) for interval in remaining_by_window["minutes_until_closing"]],
        rotation=20,
        ha="right",
        fontsize=8,
    )
    ax.set_xlabel("Minutes until closing (bin)")
    ax.set_ylabel("Mean remaining quantity")
    ax.set_title("Remaining surplus at observation versus time until closing")
    path = output_dir / "remaining_vs_time_until_closing.png"
    _save(fig, path)
    written.append(path)

    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Create exploration figures.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--start-date", default=DEFAULT_START_DATE)
    parser.add_argument("--n-days", type=int, default=DEFAULT_N_DAYS)
    parser.add_argument("--output-dir", default=str(DEFAULT_FIGURES_DIR))
    parser.add_argument("--data-path", default=None)
    args = parser.parse_args()

    if args.data_path:
        df = pd.read_csv(args.data_path)
    else:
        df = generate_synthetic_dataset(seed=args.seed, start_date=args.start_date, n_days=args.n_days)
    print(f"Data source: {DATA_SOURCE_LABEL} - demonstration only")
    print(f"Rows: {len(df)}")
    paths = make_figures(df, Path(args.output_dir))
    for path in paths:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
