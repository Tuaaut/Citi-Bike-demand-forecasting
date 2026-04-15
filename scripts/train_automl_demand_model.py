#!/usr/bin/env python3
"""
Train a demand forecasting model via lightweight AutoML with time-based validation.

Input:
- data/processed/station_demand_features.parquet

Outputs:
- artifacts/model.pkl
- artifacts/station_id_mapping.json
- artifacts/automl_summary.json
- MLflow parent run plus nested child runs for each candidate

Approach:
- chronological holdout test split
- expanding-window validation inside the training period
- compare multiple regression candidates using MAE and RMSE
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from copy import deepcopy
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error


DEFAULT_INPUT = Path("data/processed/station_demand_features.parquet")
ARTIFACTS_DIR = Path("artifacts")
MODEL_PATH = ARTIFACTS_DIR / "model.pkl"
STATION_MAP_PATH = ARTIFACTS_DIR / "station_id_mapping.json"
AUTOML_SUMMARY_PATH = ARTIFACTS_DIR / "automl_summary.json"


def build_station_mapping(train_df: pd.DataFrame) -> dict[str, int]:
    station_ids = sorted(train_df["station_id"].astype(str).unique().tolist())
    return {station_id: idx for idx, station_id in enumerate(station_ids)}


def apply_station_mapping(df: pd.DataFrame, mapping: dict[str, int]) -> pd.DataFrame:
    out = df.copy()
    out["station_id"] = out["station_id"].astype(str)
    out["station_code"] = out["station_id"].map(mapping).fillna(-1).astype(int)
    return out


def rmse(y_true: pd.Series, y_pred) -> float:
    return math.sqrt(mean_squared_error(y_true, y_pred))


def get_candidate_models() -> list[tuple[str, object, dict[str, object]]]:
    return [
        (
            "random_forest_small",
            RandomForestRegressor(
                n_estimators=150,
                max_depth=10,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
            ),
            {
                "model_family": "RandomForestRegressor",
                "n_estimators": 150,
                "max_depth": 10,
                "min_samples_leaf": 2,
            },
        ),
        (
            "random_forest_large",
            RandomForestRegressor(
                n_estimators=250,
                max_depth=14,
                min_samples_leaf=1,
                random_state=42,
                n_jobs=-1,
            ),
            {
                "model_family": "RandomForestRegressor",
                "n_estimators": 250,
                "max_depth": 14,
                "min_samples_leaf": 1,
            },
        ),
        (
            "extra_trees",
            ExtraTreesRegressor(
                n_estimators=250,
                max_depth=14,
                min_samples_leaf=1,
                random_state=42,
                n_jobs=-1,
            ),
            {
                "model_family": "ExtraTreesRegressor",
                "n_estimators": 250,
                "max_depth": 14,
                "min_samples_leaf": 1,
            },
        ),
        (
            "hist_gradient_boosting",
            HistGradientBoostingRegressor(
                learning_rate=0.08,
                max_depth=10,
                max_iter=250,
                min_samples_leaf=20,
                random_state=42,
            ),
            {
                "model_family": "HistGradientBoostingRegressor",
                "learning_rate": 0.08,
                "max_depth": 10,
                "max_iter": 250,
                "min_samples_leaf": 20,
            },
        ),
    ]


def build_time_folds(
    df: pd.DataFrame,
    n_folds: int,
    validation_days: int,
) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    unique_times = sorted(df["hour_timestamp"].unique().tolist())
    val_window_hours = validation_days * 24

    if len(unique_times) <= val_window_hours * n_folds:
        raise ValueError(
            "Not enough hourly timestamps to create the requested time-based folds. "
            "Reduce --n-folds or --validation-days."
        )

    folds: list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]] = []
    for fold_idx in range(n_folds):
        val_end_idx = len(unique_times) - (n_folds - fold_idx - 1) * val_window_hours
        val_start_idx = val_end_idx - val_window_hours
        train_end_idx = val_start_idx

        train_start = unique_times[0]
        train_end = unique_times[train_end_idx - 1]
        val_start = unique_times[val_start_idx]
        val_end = unique_times[val_end_idx - 1]
        folds.append((train_start, train_end, val_start, val_end))

    return folds


def main() -> int:
    parser = argparse.ArgumentParser(description="AutoML training for Citi Bike demand forecasting")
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
        help="Number of last days to reserve for final test set",
    )
    parser.add_argument(
        "--validation-days",
        type=int,
        default=3,
        help="Validation window size in days for each AutoML fold",
    )
    parser.add_argument(
        "--n-folds",
        type=int,
        default=3,
        help="Number of expanding-window validation folds",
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

    try:
        folds = build_time_folds(
            train_df,
            n_folds=args.n_folds,
            validation_days=args.validation_days,
        )
    except Exception as exc:
        print(f"[fail] Could not create time-based folds: {exc}")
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

    tracking_uri = f"file://{Path.cwd() / 'mlruns'}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(args.experiment)

    candidate_results: list[dict[str, object]] = []

    with mlflow.start_run(run_name="automl_search") as parent_run:
        mlflow.log_param("test_days", args.test_days)
        mlflow.log_param("validation_days", args.validation_days)
        mlflow.log_param("n_folds", args.n_folds)
        mlflow.log_param("n_candidates", len(get_candidate_models()))
        mlflow.log_param("n_features", len(feature_cols))
        mlflow.log_param("n_train_rows", len(train_df))
        mlflow.log_param("n_test_rows", len(test_df))
        mlflow.log_param("feature_start", str(df["hour_timestamp"].min()))
        mlflow.log_param("feature_end", str(df["hour_timestamp"].max()))
        mlflow.log_param("train_cutoff", str(split_time))

        for idx, (train_start, train_end, val_start, val_end) in enumerate(folds, start=1):
            mlflow.log_param(f"fold_{idx}_train_start", str(train_start))
            mlflow.log_param(f"fold_{idx}_train_end", str(train_end))
            mlflow.log_param(f"fold_{idx}_val_start", str(val_start))
            mlflow.log_param(f"fold_{idx}_val_end", str(val_end))

        for model_name, model_proto, model_params in get_candidate_models():
            fold_scores: list[dict[str, float]] = []

            with mlflow.start_run(run_name=model_name, nested=True):
                mlflow.log_param("candidate_name", model_name)
                for key, value in model_params.items():
                    mlflow.log_param(key, value)

                for fold_idx, (_, train_end, val_start, val_end) in enumerate(folds, start=1):
                    fold_train = train_df[train_df["hour_timestamp"] <= train_end]
                    fold_val = train_df[
                        (train_df["hour_timestamp"] >= val_start)
                        & (train_df["hour_timestamp"] <= val_end)
                    ]

                    X_fold_train = fold_train[feature_cols]
                    y_fold_train = fold_train[target_col]
                    X_fold_val = fold_val[feature_cols]
                    y_fold_val = fold_val[target_col]

                    model = deepcopy(model_proto)
                    model.fit(X_fold_train, y_fold_train)
                    preds = model.predict(X_fold_val)

                    fold_mae = mean_absolute_error(y_fold_val, preds)
                    fold_rmse = rmse(y_fold_val, preds)
                    fold_scores.append({"mae": fold_mae, "rmse": fold_rmse})

                    mlflow.log_metric(f"fold_{fold_idx}_mae", fold_mae)
                    mlflow.log_metric(f"fold_{fold_idx}_rmse", fold_rmse)

                cv_mae = sum(score["mae"] for score in fold_scores) / len(fold_scores)
                cv_rmse = sum(score["rmse"] for score in fold_scores) / len(fold_scores)

                mlflow.log_metric("cv_mae_mean", cv_mae)
                mlflow.log_metric("cv_rmse_mean", cv_rmse)

                candidate_results.append(
                    {
                        "model_name": model_name,
                        "cv_mae_mean": cv_mae,
                        "cv_rmse_mean": cv_rmse,
                        "params": model_params,
                    }
                )

        best_result = min(candidate_results, key=lambda item: item["cv_mae_mean"])
        best_name = best_result["model_name"]
        best_model_proto = next(
            model_proto
            for name, model_proto, _ in get_candidate_models()
            if name == best_name
        )

        X_train = train_df[feature_cols]
        y_train = train_df[target_col]
        X_test = test_df[feature_cols]
        y_test = test_df[target_col]

        best_model = deepcopy(best_model_proto)
        best_model.fit(X_train, y_train)
        preds = best_model.predict(X_test)

        holdout_mae = mean_absolute_error(y_test, preds)
        holdout_rmse = rmse(y_test, preds)

        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        with MODEL_PATH.open("wb") as f:
            pickle.dump(best_model, f)
        with STATION_MAP_PATH.open("w") as f:
            json.dump(station_mapping, f)

        summary = {
            "best_model": best_name,
            "cv_mae_mean": best_result["cv_mae_mean"],
            "cv_rmse_mean": best_result["cv_rmse_mean"],
            "holdout_mae": holdout_mae,
            "holdout_rmse": holdout_rmse,
            "test_days": args.test_days,
            "validation_days": args.validation_days,
            "n_folds": args.n_folds,
            "feature_cols": feature_cols,
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "train_share": len(train_df) / len(df),
            "test_share": len(test_df) / len(df),
            "candidate_results": candidate_results,
        }
        with AUTOML_SUMMARY_PATH.open("w") as f:
            json.dump(summary, f, indent=2)

        mlflow.log_param("best_model_name", best_name)
        mlflow.log_metric("best_cv_mae_mean", best_result["cv_mae_mean"])
        mlflow.log_metric("best_cv_rmse_mean", best_result["cv_rmse_mean"])
        mlflow.log_metric("holdout_mae", holdout_mae)
        mlflow.log_metric("holdout_rmse", holdout_rmse)
        mlflow.log_artifact(str(MODEL_PATH))
        mlflow.log_artifact(str(STATION_MAP_PATH))
        mlflow.log_artifact(str(AUTOML_SUMMARY_PATH))
        mlflow.sklearn.log_model(best_model, artifact_path="model")

        print("[ok] AutoML search complete")
        print(f"Feature date range: {df['hour_timestamp'].min()} -> {df['hour_timestamp'].max()}")
        print(f"Train cutoff: {split_time}")
        print(f"Train rows: {len(train_df):,}")
        print(f"Test rows:  {len(test_df):,}")
        print(f"Train share: {len(train_df) / len(df):.1%}")
        print(f"Test share:  {len(test_df) / len(df):.1%}")
        print("\nCandidate ranking (lower MAE is better):")
        for rank, result in enumerate(
            sorted(candidate_results, key=lambda item: item["cv_mae_mean"]),
            start=1,
        ):
            print(
                f"{rank}. {result['model_name']}: "
                f"cv_mae={result['cv_mae_mean']:.4f}, "
                f"cv_rmse={result['cv_rmse_mean']:.4f}"
            )

        print(f"\nBest model: {best_name}")
        print(f"Holdout MAE:  {holdout_mae:.4f}")
        print(f"Holdout RMSE: {holdout_rmse:.4f}")
        print(f"Saved best model to: {MODEL_PATH}")
        print(f"Saved station mapping to: {STATION_MAP_PATH}")
        print(f"Saved AutoML summary to: {AUTOML_SUMMARY_PATH}")
        print(f"MLflow parent run ID: {parent_run.info.run_id}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
