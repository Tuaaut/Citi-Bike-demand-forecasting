#!/usr/bin/env python3
"""
Build forecasting features from a complete hourly station demand panel.

Input:
- data/processed/hourly_station_demand.parquet

Output:
- data/processed/station_demand_features.parquet
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


DEFAULT_INPUT = Path("data/processed/hourly_station_demand.parquet")
DEFAULT_OUTPUT = Path("data/processed/station_demand_features.parquet")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build forecasting features for Citi Bike demand")
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="Path to hourly station demand parquet file",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Path to save engineered features parquet file",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        print(f"[fail] Input file not found: {input_path}")
        return 1

    try:
        df = pd.read_parquet(input_path)
    except Exception as exc:
        print(f"[fail] Could not read input parquet: {exc}")
        return 1

    required_cols = {"station_id", "hour_timestamp", "ride_count"}
    missing = required_cols - set(df.columns)
    if missing:
        print(f"[fail] Missing required columns: {sorted(missing)}")
        return 1

    df = df.copy()
    df["hour_timestamp"] = pd.to_datetime(df["hour_timestamp"], errors="coerce")
    df = df.dropna(subset=["hour_timestamp"])
    df = df.sort_values(["station_id", "hour_timestamp"]).reset_index(drop=True)

    # Time features
    df["hour_of_day"] = df["hour_timestamp"].dt.hour
    df["day_of_week"] = df["hour_timestamp"].dt.dayofweek
    df["month"] = df["hour_timestamp"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Group by station for lag/rolling features
    grouped = df.groupby("station_id")["ride_count"]

    df["lag_1h"] = grouped.shift(1)
    df["lag_24h"] = grouped.shift(24)
    df["lag_168h"] = grouped.shift(168)

    rolling_24 = grouped.shift(1).rolling(window=24, min_periods=24)
    rolling_168 = grouped.shift(1).rolling(window=168, min_periods=168)

    df["rolling_mean_24h"] = rolling_24.mean().reset_index(level=0, drop=True)
    df["rolling_mean_168h"] = rolling_168.mean().reset_index(level=0, drop=True)
    df["rolling_std_24h"] = rolling_24.std().reset_index(level=0, drop=True)

    df["rolling_std_24h"] = df["rolling_std_24h"].fillna(0)

    feature_cols = [
        "hour_of_day",
        "day_of_week",
        "month",
        "is_weekend",
        "lag_1h",
        "lag_24h",
        "lag_168h",
        "rolling_mean_24h",
        "rolling_mean_168h",
        "rolling_std_24h",
    ]

    before_rows = len(df)
    df_features = df.dropna(subset=feature_cols).reset_index(drop=True)
    after_rows = len(df_features)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_features.to_parquet(output_path, index=False)

    print("[ok] Forecasting features created from full hourly panel")
    print(f"Saved to: {output_path}")
    print(f"Rows before dropna: {before_rows:,}")
    print(f"Rows after dropna:  {after_rows:,}")

    print("\nFeature columns:")
    for col in feature_cols:
        print(f"- {col}")

    print("\nSample:")
    print(df_features.head(10).to_string(index=False))

    return 0


if __name__ == "__main__":
    sys.exit(main())
