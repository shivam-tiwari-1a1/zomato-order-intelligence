from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

AUDIT_MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
VALID_CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
CITY_MAP = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "mumbai": "Mumbai",
    "delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "pune": "Pune",
}


@dataclass
class CleaningStepRecord:
    step: str
    rows: int
    missing_cells: int


def count_audit_missing(df: pd.DataFrame) -> int:
    """Total missing cells across distance_km, prep_time_min, rider_load, and weather."""
    present_cols = [c for c in AUDIT_MISSING_COLS if c in df.columns]
    return int(df[present_cols].isna().sum().sum())


def clean_orders_with_log(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[CleaningStepRecord]]:
    """Run the 4 required cleaning steps in exact order and return (cleaned_df, step_log)."""
    logs: List[CleaningStepRecord] = []
    out = df.copy()
    logs.append(CleaningStepRecord("raw", len(out), count_audit_missing(out)))

    # Step 1: Remove exact duplicate rows, keeping the first occurrence
    out = out.drop_duplicates(keep="first").reset_index(drop=True)
    logs.append(CleaningStepRecord("step_1_deduplicate", len(out), count_audit_missing(out)))

    # Step 2: Standardise strings; map Bangalore -> Bengaluru; turn text "NA" in weather into true NA
    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = out[col].astype("string").str.strip()

    city_clean = out["city"].astype("string").str.strip().str.lower().map(CITY_MAP)
    out["city"] = city_clean.str.title().map(
        lambda v: CITY_MAP.get(str(v).lower(), v) if pd.notna(v) else v
    )

    weather_series = out["weather"].astype("string").str.strip()
    out["weather"] = weather_series.replace({"NA": pd.NA, "na": pd.NA, "": pd.NA})
    logs.append(CleaningStepRecord("step_2_standardise_strings", len(out), count_audit_missing(out)))

    # Step 3: Correct types (order_value_inr -> float; order_ts via explicit format strings)
    val_clean = (
        out["order_value_inr"]
        .astype("string")
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    out["order_value_inr"] = pd.to_numeric(val_clean, errors="raise").astype(float)

    ts_raw = out["order_ts"].astype("string").str.strip()
    is_slash = ts_raw.str.contains("/", regex=False)
    parsed_ts = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns]")

    if (~is_slash).any():
        parsed_ts.loc[~is_slash] = pd.to_datetime(
            ts_raw.loc[~is_slash], format="%Y-%m-%d %H:%M", errors="raise"
        )
    if is_slash.any():
        parsed_ts.loc[is_slash] = pd.to_datetime(
            ts_raw.loc[is_slash], format="%d/%m/%Y %H:%M", errors="raise"
        )
    out["order_ts"] = parsed_ts
    logs.append(CleaningStepRecord("step_3_correct_types", len(out), count_audit_missing(out)))

    # Step 4: Remove impossible values (items == 0 or distance_km < 0); keep extreme baskets intact
    items_num = pd.to_numeric(out["items"], errors="raise")
    dist_num = pd.to_numeric(out["distance_km"], errors="raise")
    valid_mask = (items_num != 0) & (dist_num.isna() | (dist_num >= 0.0))
    out = out.loc[valid_mask].copy()
    out["items"] = items_num.loc[valid_mask].astype(int)
    out["distance_km"] = dist_num.loc[valid_mask].astype(float)
    out = out.reset_index(drop=True)
    logs.append(CleaningStepRecord("step_4_remove_impossible", len(out), count_audit_missing(out)))

    assert_cleaned_orders(out)
    return out, logs


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Public entry point clean_orders(df) returning only the cleaned DataFrame."""
    cleaned, _ = clean_orders_with_log(df)
    return cleaned


def assert_cleaned_orders(df: pd.DataFrame) -> None:
    """Fail loudly if post-cleaning invariants are violated."""
    assert df.duplicated().sum() == 0, "Duplicate rows remain after cleaning."
    assert set(df["city"].dropna().unique()).issubset(
        VALID_CITIES
    ), f"Unexpected cities: {df['city'].unique()}"
    assert (df["items"] >= 1).all(), "Found items < 1 after cleaning."

    present_dist = df["distance_km"].dropna()
    assert (present_dist > 0).all(), "Found non-positive distance_km after cleaning."

    assert df["order_ts"].notna().all(), "Unparsed order_ts values found."
    min_ts = pd.Timestamp("2026-01-01 00:00:00")
    max_ts = pd.Timestamp("2026-04-30 23:59:59")
    assert (
        (df["order_ts"] >= min_ts) & (df["order_ts"] <= max_ts)
    ).all(), "order_ts outside expected window."

    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr is not numeric."
    assert np.isfinite(
        df["order_value_inr"].to_numpy(dtype=float)
    ).all(), "Non-finite order_value_inr found."


def flag_outliers(train: pd.DataFrame, test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Add is_value_outlier using IQR fences (Q1 - 1.5*IQR, Q3 + 1.5*IQR) learned from train only."""
    tr = train.copy()
    te = test.copy()

    q1 = float(tr["order_value_inr"].quantile(0.25))
    q3 = float(tr["order_value_inr"].quantile(0.75))
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    tr["is_value_outlier"] = (
        (tr["order_value_inr"] < lower_fence) | (tr["order_value_inr"] > upper_fence)
    ).astype(int)
    te["is_value_outlier"] = (
        (te["order_value_inr"] < lower_fence) | (te["order_value_inr"] > upper_fence)
    ).astype(int)
    return tr, te


def impute_train_test(train: pd.DataFrame, test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Impute numeric columns with train medians and weather with train mode; assert zero missing cells."""
    tr = train.copy()
    te = test.copy()

    num_cols = tr.select_dtypes(include=[np.number]).columns.tolist()
    medians: Dict[str, float] = {col: float(tr[col].median()) for col in num_cols}

    for col, med in medians.items():
        tr[col] = tr[col].fillna(med)
        te[col] = te[col].fillna(med)

    weather_mode = str(tr["weather"].mode(dropna=True).iloc[0])
    tr["weather"] = tr["weather"].fillna(weather_mode).astype(str)
    te["weather"] = te["weather"].fillna(weather_mode).astype(str)

    for col in tr.select_dtypes(include=["object", "string"]).columns:
        if col != "weather" and tr[col].isna().any():
            m = str(tr[col].mode(dropna=True).iloc[0])
            tr[col] = tr[col].fillna(m)
            te[col] = te[col].fillna(m)

    assert tr.isna().sum().sum() == 0, "Missing values remain in imputed train set."
    assert te.isna().sum().sum() == 0, "Missing values remain in imputed test set."
    return tr, te