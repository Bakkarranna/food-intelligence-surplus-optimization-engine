"""Reproducible synthetic restaurant surplus dataset generator.

SYNTHETIC DATA - DEMONSTRATION ONLY.
The patterns below are explicit assumptions written for this project. They are not
measured from real Faisalabad restaurants. See docs/synthetic_data_assumptions.md.

Assumptions (short form):
- Each product has a base daily demand, a price, a shelf life and a closing time.
- Expected demand = base demand * weekday factor * small random day noise.
- Actual demand = rounded normal draw around expected demand (18% standard deviation).
- Prepared quantity = expected demand * product preparation bias * random noise (10%).
- Final sold = min(prepared, actual demand). Final leftover = prepared - final sold.
- Sales happen over an assumed selling window of 480 minutes before closing.
- Each product-day has two observation snapshots: an early snapshot (150-240 minutes
  before closing) and a near-closing snapshot (30-75 minutes before closing).
- Sales at observation = final sold * progress at observation * pace noise (10%).
- Historical demand = mean final sold of the same product on the previous 7 days.
  For the first 7 days the base demand is used as a documented fallback.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from training.surplus_predictor.schema import (
    ALL_COLUMNS,
    DATA_SOURCE_LABEL,
    WEEKDAY_NAMES,
)

DEFAULT_SEED = 42
DEFAULT_START_DATE = "2025-01-01"
DEFAULT_N_DAYS = 182
SELLING_WINDOW_MINUTES = 480
DEFAULT_WEEKDAY_FACTORS = [1.00, 0.95, 1.00, 1.05, 1.15, 1.25, 1.15]  # Mon..Sun


@dataclass(frozen=True)
class ProductSpec:
    product_id: str
    product_name: str
    category: str
    base_daily_demand: float
    price_pkr: float
    shelf_life_days: int
    closing_time: str
    prep_bias: float


CATEGORY_WEEKDAY_FACTORS: dict[str, list[float]] = {
    "bakery": [1.00, 0.95, 0.98, 1.00, 1.10, 1.22, 1.15],
    "rice": [1.05, 0.95, 1.00, 1.05, 1.20, 1.25, 1.10],
    "curry": [0.95, 0.95, 1.00, 1.05, 1.15, 1.25, 1.15],
    "grill": [0.90, 0.90, 0.95, 1.05, 1.30, 1.30, 1.15],
    "snack": [1.00, 1.00, 1.00, 1.05, 1.15, 1.20, 1.05],
    "beverage": [0.95, 0.95, 1.00, 1.05, 1.10, 1.20, 1.15],
    "dessert": [0.95, 0.95, 1.00, 1.05, 1.15, 1.25, 1.20],
}

PRODUCT_CATALOG: list[ProductSpec] = [
    ProductSpec("P001", "Roghni Naan", "bakery", 60, 40, 2, "21:00", 1.15),
    ProductSpec("P002", "Sheermal", "bakery", 45, 60, 2, "21:00", 1.10),
    ProductSpec("P003", "Butter Croissant", "bakery", 40, 150, 1, "20:30", 1.18),
    ProductSpec("P004", "Chocolate Muffin", "bakery", 35, 120, 2, "20:30", 1.05),
    ProductSpec("P005", "Chicken Biryani Plate", "rice", 90, 250, 1, "23:00", 1.12),
    ProductSpec("P006", "Beef Pulao Plate", "rice", 60, 280, 1, "23:00", 1.08),
    ProductSpec("P007", "Vegetable Rice Plate", "rice", 45, 180, 1, "23:00", 0.95),
    ProductSpec("P008", "Chicken Karahi Order", "curry", 50, 650, 1, "23:00", 0.92),
    ProductSpec("P009", "Daal Fry Bowl", "curry", 55, 180, 1, "23:00", 1.10),
    ProductSpec("P010", "Mixed Vegetable Curry Bowl", "curry", 40, 200, 1, "22:30", 1.15),
    ProductSpec("P011", "Chicken Tikka Piece", "grill", 70, 300, 1, "23:30", 1.05),
    ProductSpec("P012", "Seekh Kebab Plate", "grill", 55, 350, 1, "23:30", 1.10),
    ProductSpec("P013", "Chicken Broast Piece", "grill", 60, 280, 1, "22:30", 0.95),
    ProductSpec("P014", "Samosa Piece", "snack", 120, 35, 1, "20:00", 1.20),
    ProductSpec("P015", "Spring Roll Piece", "snack", 80, 40, 1, "20:00", 1.12),
    ProductSpec("P016", "French Fries Portion", "snack", 70, 120, 1, "21:00", 1.00),
    ProductSpec("P017", "Lassi Glass", "beverage", 60, 100, 1, "21:30", 1.08),
    ProductSpec("P018", "Mint Lemonade Glass", "beverage", 55, 90, 1, "22:00", 1.15),
    ProductSpec("P019", "Soft Drink Bottle", "beverage", 50, 80, 1, "22:00", 0.90),
    ProductSpec("P020", "Kheer Bowl", "dessert", 40, 120, 1, "21:00", 1.25),
    ProductSpec("P021", "Gulab Jamun Piece", "dessert", 50, 60, 2, "21:30", 1.10),
    ProductSpec("P022", "Chocolate Cake Slice", "dessert", 30, 200, 2, "21:00", 1.15),
]


def _parse_hhmm(value: str) -> int:
    parsed = datetime.strptime(value, "%H:%M").time()
    return parsed.hour * 60 + parsed.minute


def _format_hhmm(minutes: int) -> str:
    minutes = minutes % (24 * 60)
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def catalog_as_records() -> list[dict]:
    """Return the product catalog as plain dicts, for documentation and tests."""
    return [asdict(spec) for spec in PRODUCT_CATALOG]


def generate_synthetic_dataset(
    seed: int = DEFAULT_SEED,
    start_date: str = DEFAULT_START_DATE,
    n_days: int = DEFAULT_N_DAYS,
    products: list[ProductSpec] | None = None,
) -> pd.DataFrame:
    """Generate the synthetic surplus dataset with a fixed random seed.

    The same seed, start date, day count and catalog always give the same rows.
    """
    if n_days < 1:
        raise ValueError("n_days must be at least 1")
    catalog = list(products) if products is not None else list(PRODUCT_CATALOG)
    rng = np.random.default_rng(seed)
    first_day = date.fromisoformat(start_date)

    history: dict[str, list[int]] = {spec.product_id: [] for spec in catalog}
    rows: list[dict] = []

    for day_offset in range(n_days):
        current_day = first_day + timedelta(days=day_offset)
        weekday = current_day.weekday()

        for spec in catalog:
            weekday_factors = CATEGORY_WEEKDAY_FACTORS.get(
                spec.category, DEFAULT_WEEKDAY_FACTORS
            )
            weekday_factor = weekday_factors[weekday]
            day_noise = float(rng.lognormal(mean=0.0, sigma=0.10))
            expected_demand = spec.base_daily_demand * weekday_factor * day_noise

            demand_draw = rng.normal(expected_demand, expected_demand * 0.18)
            actual_demand = max(0, int(round(demand_draw)))

            prep_noise = float(rng.uniform(0.90, 1.10))
            prepared = max(1, int(round(expected_demand * spec.prep_bias * prep_noise)))

            final_sold = min(prepared, actual_demand)
            final_leftover = prepared - final_sold

            past_sales = history[spec.product_id][-7:]
            historical_demand = (
                round(float(np.mean(past_sales)), 2) if past_sales else float(spec.base_daily_demand)
            )

            closing_minute = _parse_hhmm(spec.closing_time)
            early_offset = int(rng.integers(150, 241))
            near_offset = int(rng.integers(30, 76))
            offsets = sorted({early_offset, near_offset}, reverse=True)

            previous_sold_at_observation = 0
            for offset in offsets:
                progress = (SELLING_WINDOW_MINUTES - offset) / SELLING_WINDOW_MINUTES
                progress = float(np.clip(progress, 0.05, 0.98))
                pace = float(rng.uniform(0.90, 1.10))
                sold_at_observation = int(round(final_sold * progress * pace))
                sold_at_observation = min(
                    max(sold_at_observation, previous_sold_at_observation),
                    final_sold,
                    prepared,
                )
                sold_at_observation = max(0, sold_at_observation)
                previous_sold_at_observation = sold_at_observation

                observation_minute = (closing_minute - offset) % (24 * 60)
                remaining = prepared - sold_at_observation
                rows.append(
                    {
                        "observation_date": current_day.isoformat(),
                        "product_id": spec.product_id,
                        "product_name": spec.product_name,
                        "category": spec.category,
                        "weekday": weekday,
                        "weekday_name": WEEKDAY_NAMES[weekday],
                        "is_weekend": weekday in (5, 6),
                        "price_pkr": float(spec.price_pkr),
                        "shelf_life_days": int(spec.shelf_life_days),
                        "closing_time": spec.closing_time,
                        "observation_time": _format_hhmm(observation_minute),
                        "closing_minute": closing_minute,
                        "observation_minute": observation_minute,
                        "minutes_until_closing": int(offset),
                        "prepared_quantity": int(prepared),
                        "sold_quantity_at_observation": int(sold_at_observation),
                        "remaining_quantity_at_observation": int(remaining),
                        "sold_fraction_at_observation": round(sold_at_observation / prepared, 4),
                        "historical_demand": historical_demand,
                        "final_sold_quantity": int(final_sold),
                        "final_leftover_quantity": int(final_leftover),
                        "data_source": DATA_SOURCE_LABEL,
                    }
                )

            history[spec.product_id].append(final_sold)

    frame = pd.DataFrame(rows, columns=ALL_COLUMNS)
    frame["observation_date"] = frame["observation_date"].astype(str)
    return frame
