from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RESTAURANTS_PATH = Path("data/restaurants.csv")
ETA_NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "is_value_outlier",
    "hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "rest_freq",
    "distance_x_rain",
    "rating",
    "avg_prep_min",
    "price_tier",
]
ETA_CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band",
]
ETA_ALL_FEATURES = ETA_NUMERIC_FEATURES + ETA_CATEGORICAL_FEATURES


def compute_restaurant_freq(train_df: pd.DataFrame) -> Dict[int, int]:
    """Compute restaurant_id order counts once from the training set."""
    counts = train_df["restaurant_id"].value_counts()
    return {int(k): int(v) for k, v in counts.items()}


def get_eta_val_split(
    train_df: pd.DataFrame, test_size: float = 0.20, random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Single 80/20 split of train_df reused across ETA validation, RF OOB vs val, and XGB early stopping."""
    return train_test_split(train_df, test_size=test_size, random_state=random_state)


def build_features(df: pd.DataFrame, freq_counts: Dict[int, int] | None = None) -> pd.DataFrame:
    """Transform order rows into engineered ETA/order features without using target labels."""
    out = df.copy()
    freq_map = freq_counts or {}

    # Join restaurant metadata (order_id is unique, so left join preserves row order & count)
    if RESTAURANTS_PATH.exists() and not {"cuisine", "rating", "avg_prep_min", "price_tier"}.issubset(
        out.columns
    ):
        rest = pd.read_csv(RESTAURANTS_PATH)
        out = out.merge(rest, on="restaurant_id", how="left", suffixes=("", "_rest"))

    # Parse timestamp if still string
    ts = pd.to_datetime(out["order_ts"], errors="coerce")
    hour = ts.dt.hour.fillna(12).astype(float)
    out["hour"] = hour
    out["is_peak_hour"] = ((hour >= 19) & (hour <= 21)).astype(float)
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)

    # Frequency encoding from training counts only (unseen restaurant_id -> 0)
    out["rest_freq"] = (
        pd.to_numeric(out["restaurant_id"], errors="coerce")
        .fillna(-1)
        .astype(int)
        .map(lambda rid: float(freq_map.get(rid, 0)))
    )

    # Interaction feature: distance_km * rain indicator
    dist = pd.to_numeric(out["distance_km"], errors="coerce")
    weather_str = out["weather"].astype(str)
    is_rain = weather_str.isin(["rain", "heavy_rain"]).astype(float)
    out["distance_x_rain"] = dist * is_rain

    # Binned feature: distance_band (leaves NaN where distance_km is missing)
    out["distance_band"] = pd.cut(
        dist,
        bins=[0.0, 3.0, 7.0, np.inf],
        labels=["short", "medium", "long"],
        right=True,
        include_lowest=False,
    ).astype(object)
    out.loc[dist.isna(), "distance_band"] = np.nan

    keep_cols = [c for c in ETA_ALL_FEATURES if c in out.columns]
    return out[keep_cols].copy()