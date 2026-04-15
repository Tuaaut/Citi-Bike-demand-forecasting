#!/usr/bin/env python3
"""
Train a baseline demand forecasting model from engineered Citi Bike features.

Input:
- data/processed/station_demand_features.parquet

Outputs:
- artifacts/model.pkl
- artifacts/station_id_mapping.json
- MLflow run with metrics and model artifact

Approach:
- chronological split (time-based, not random)
- simple station_id integer encoding
- baseline RandomForestRegressor
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


DEFAULT_INPUT = Path("data/processed/station_demand_features.parquet")
ARTIFACTS_DIR = Path("artifacts")
MODEL_PATH = ARTIFACTS_DIR / "model.pkl"
STATION_MAP_PATH = ARTIFACTS_DIR / "station_id_mapping.json"


def build_station_mapping(train_df: pd.DataFrame) -> dict[str, int]:
    station_ids = sorted(train_df["station_id"].astype(str).unique().tolist())
    return {station_id: idx for idx, station_id in enumerate(station_ids)}


def apply_station_mapping(df: pd.DataFrame, mapping: dict[str, int]) -> pd.DataFrame:
    out = df.copy()
    out["station_id"] = out["station_id"].astype(str)
    out["station_code"] = out["station_id"].map(mapping).fillna(-1).astype(int)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Citi Bike demand model")
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="Path to engineered feature parquet file",
    )
    parser.add_argument(
        "--experiment",
        default="Citi Bike Demand Forecasting",
        help="MLflow experiment name",
    )
    parser.add_argument(
        "--test-days",
        type=int,
        default=7,
        help="Number of last days to reserve for test set",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"[fail] Input file not found: {input_path}")
        return 1

    try:
        df = pd.read_parquet(input_path)
    except Exception as exc:
        print(f"[fail] Could not read features file: {exc}")
        return 1

    required_cols = {
        "station_id",
        "hour_timestamp",
        "ride_count",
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
    }
    missing = required_cols - set(df.columns)
    if missing:
        print(f"[fail] Missing required columns: {sorted(missing)}")
        return 1

    df = df.copy()
    df["hour_timestamp"] = pd.to_datetime(df["hour_timestamp"], errors="coerce")
    df = df.dropna(subset=["hour_timestamp"]).sort_values("hour_timestamp").reset_index(drop=True)

    split_time = df["hour_timestamp"].max() - pd.Timedelta(days=args.test_days)
    train_df = df[df["hour_timestamp"] < split_time].copy()
    test_df = df[df["hour_timestamp"] >= split_time].copy()

    if train_df.empty or test_df.empty:
        print("[fail] Train/test split produced an empty dataset. Try lowering --test-days.")
        return 1

    station_mapping = build_station_mapping(train_df)
    train_df = apply_station_mapping(train_df, station_mapping)
    test_df = apply_station_mapping(test_df, station_mapping)

    feature_cols = [
        "station_code",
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
    target_col = "ride_count"

    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    X_test = test_df[feature_cols]
    y_test = test_df[target_col]

    tracking_uri = f"file://{Path.cwd() / 'mlruns'}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(args.experiment)

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )

    with mlflow.start_run():
        mlflow.log_param("model_type", "RandomForestRegressor")
        mlflow.log_param("test_days", args.test_days)
        mlflow.log_param("n_estimators", 200)
        mlflow.log_param("max_depth", 12)
        mlflow.log_param("min_samples_leaf", 2)
        mlflow.log_param("n_features", len(feature_cols))
        mlflow.log_param("n_train_rows", len(train_df))
        mlflow.log_param("n_test_rows", len(test_df))

        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        mae = mean_absolute_error(y_test, preds)
        rmse = math.sqrt(mean_squared_error(y_test, preds))

        mlflow.log_metric("mae", mae)
        mlflow.log_metric("rmse", rmse)

        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

        with MODEL_PATH.open("wb") as f:
            pickle.dump(model, f)

        with STATION_MAP_PATH.open("w") as f:
            json.dump(station_mapping, f)

        mlflow.log_artifact(str(MODEL_PATH))
        mlflow.log_artifact(str(STATION_MAP_PATH))
        mlflow.sklearn.log_model(model, artifact_path="model")

        print("[ok] Model training complete")
        print(f"Feature date range: {df['hour_timestamp'].min()} -> {df['hour_timestamp'].max()}")
        print(f"Train cutoff: {split_time}")
        print(f"Train date range: {train_df['hour_timestamp'].min()} -> {train_df['hour_timestamp'].max()}")
        print(f"Test date range:  {test_df['hour_timestamp'].min()} -> {test_df['hour_timestamp'].max()}")
        print(f"Train rows: {len(train_df):,}")
        print(f"Test rows:  {len(test_df):,}")
        print(f"Train share: {len(train_df) / len(df):.1%}")
        print(f"Test share:  {len(test_df) / len(df):.1%}")
        print(f"MAE:  {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"Saved model to: {MODEL_PATH}")
        print(f"Saved station mapping to: {STATION_MAP_PATH}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
