from __future__ import annotations

import json
import pickle
from pathlib import Path

import pandas as pd


ARTIFACTS_DIR = Path("artifacts")
MODEL_PATH = ARTIFACTS_DIR / "model.pkl"
STATION_MAP_PATH = ARTIFACTS_DIR / "station_id_mapping.json"
AUTOML_SUMMARY_PATH = ARTIFACTS_DIR / "automl_summary.json"


def _load_pickle(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)


def _load_json(path: Path) -> dict:
    with path.open("r") as f:
        return json.load(f)


if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Missing trained model artifact: {MODEL_PATH}")
if not STATION_MAP_PATH.exists():
    raise FileNotFoundError(f"Missing station mapping artifact: {STATION_MAP_PATH}")
if not AUTOML_SUMMARY_PATH.exists():
    raise FileNotFoundError(f"Missing AutoML summary artifact: {AUTOML_SUMMARY_PATH}")


MODEL = _load_pickle(MODEL_PATH)
STATION_MAPPING = _load_json(STATION_MAP_PATH)
AUTOML_SUMMARY = _load_json(AUTOML_SUMMARY_PATH)
FEATURE_COLS = AUTOML_SUMMARY["feature_cols"]

MODEL_METADATA = {
    "best_model": AUTOML_SUMMARY.get("best_model"),
    "holdout_mae": AUTOML_SUMMARY.get("holdout_mae"),
    "holdout_rmse": AUTOML_SUMMARY.get("holdout_rmse"),
    "feature_cols": FEATURE_COLS,
}


def build_feature_row(payload: dict) -> pd.DataFrame:
    station_id = str(payload["station_id"])
    station_code = STATION_MAPPING.get(station_id, -1)

    row = {
        "station_code": int(station_code),
        "hour_of_day": int(payload["hour_of_day"]),
        "day_of_week": int(payload["day_of_week"]),
        "month": int(payload["month"]),
        "is_weekend": int(payload["is_weekend"]),
        "lag_1h": float(payload["lag_1h"]),
        "lag_24h": float(payload["lag_24h"]),
        "lag_168h": float(payload["lag_168h"]),
        "rolling_mean_24h": float(payload["rolling_mean_24h"]),
        "rolling_mean_168h": float(payload["rolling_mean_168h"]),
        "rolling_std_24h": float(payload["rolling_std_24h"]),
    }

    return pd.DataFrame([row], columns=FEATURE_COLS)


def predict_demand(feature_row: pd.DataFrame) -> float:
    prediction = MODEL.predict(feature_row)[0]
    return float(prediction)
