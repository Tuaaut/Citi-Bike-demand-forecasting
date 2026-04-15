#!/usr/bin/env python3
"""
Build a complete hourly station-level demand panel from a Citi Bike raw tripdata file.

This version fixes the time-series issue by creating a full hourly grid for every
observed station and filling missing ride counts with 0.

Output:
- data/processed/hourly_station_demand.parquet

Usage:
    python scripts/build_hourly_station_demand.py \
        --input data/raw/202401-citibike-tripdata.zip
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import pandas as pd


OUTPUT_PATH = Path("data/processed/hourly_station_demand.parquet")


def load_from_zip(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path, "r") as zf:
        members = [name for name in zf.namelist() if not name.endswith("/")]
        if not members:
            raise ValueError("ZIP file is empty")

        frames: list[pd.DataFrame] = []

        print("Reading files inside ZIP:")
        for member_name in members:
            lower = member_name.lower()
            if not (lower.endswith(".csv") or lower.endswith(".parquet")):
                print(f"- Skipping unsupported file: {member_name}")
                continue

            print(f"- {member_name}")
            with zf.open(member_name) as f:
                if lower.endswith(".csv"):
                    frame = pd.read_csv(f, low_memory=False)
                else:
                    frame = pd.read_parquet(f)
            frames.append(frame)

        if not frames:
            raise ValueError("ZIP did not contain any supported CSV or Parquet files")

        combined = pd.concat(frames, ignore_index=True)
        print(f"Combined {len(frames)} file(s) from ZIP")
        return combined


def load_dataframe(path: Path) -> pd.DataFrame:
    lower = path.name.lower()

    if lower.endswith(".zip"):
        return load_from_zip(path)
    if lower.endswith(".csv"):
        return pd.read_csv(path, low_memory=False)
    if lower.endswith(".parquet"):
        return pd.read_parquet(path)

    raise ValueError("Unsupported file type. Use ZIP, CSV, or Parquet.")


def find_column(df: pd.DataFrame, candidates: list[str]) -> str:
    for name in candidates:
        if name in df.columns:
            return name
    raise ValueError(f"Could not find any of these columns: {candidates}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build complete hourly station demand panel")
    parser.add_argument(
        "--input",
        required=True,
        help="Path to raw Citi Bike ZIP/CSV/Parquet file",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"[fail] File not found: {input_path}")
        return 1

    try:
        df = load_dataframe(input_path)
    except Exception as exc:
        print(f"[fail] Could not load raw data: {exc}")
        return 1

    print(f"Loaded raw data: {df.shape[0]:,} rows, {df.shape[1]} columns")

    try:
        started_at_col = find_column(df, ["started_at", "starttime"])
        start_station_id_col = find_column(df, ["start_station_id"])
    except Exception as exc:
        print(f"[fail] Missing required columns: {exc}")
        return 1

    work = df[[started_at_col, start_station_id_col]].copy()
    work = work.rename(
        columns={
            started_at_col: "started_at",
            start_station_id_col: "station_id",
        }
    )

    work["started_at"] = pd.to_datetime(work["started_at"], errors="coerce")
    work["station_id"] = work["station_id"].astype(str).str.strip()

    work = work.dropna(subset=["started_at", "station_id"])
    work = work[work["station_id"] != ""]
    work = work[work["station_id"].str.lower() != "nan"]

    work["hour_timestamp"] = work["started_at"].dt.floor("h")

    observed = (
        work.groupby(["station_id", "hour_timestamp"])
        .size()
        .reset_index(name="ride_count")
    )

    min_hour = observed["hour_timestamp"].min()
    max_hour = observed["hour_timestamp"].max()
    all_hours = pd.date_range(start=min_hour, end=max_hour, freq="h")
    all_stations = sorted(observed["station_id"].astype(str).unique())

    print(f"Observed station-hour rows: {len(observed):,}")
    print(f"Unique stations: {len(all_stations):,}")
    print(f"Hour range: {min_hour} -> {max_hour}")
    print(f"Full hourly grid size: {len(all_stations) * len(all_hours):,}")

    full_index = pd.MultiIndex.from_product(
        [all_stations, all_hours],
        names=["station_id", "hour_timestamp"],
    )

    hourly = (
        observed.set_index(["station_id", "hour_timestamp"])
        .reindex(full_index, fill_value=0)
        .reset_index()
        .sort_values(["station_id", "hour_timestamp"])
        .reset_index(drop=True)
    )

    hourly["ride_count"] = hourly["ride_count"].astype(int)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    hourly.to_parquet(OUTPUT_PATH, index=False)

    print("[ok] Complete hourly station demand panel created")
    print(f"Saved to: {OUTPUT_PATH}")
    print(f"Rows: {len(hourly):,}")
    print("\nSample:")
    print(hourly.head(10).to_string(index=False))

    return 0


if __name__ == "__main__":
    sys.exit(main())
