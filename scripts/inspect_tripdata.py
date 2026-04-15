#!/usr/bin/env python3
"""
Inspect a downloaded Citi Bike tripdata ZIP or CSV/Parquet file.

Usage:
    python scripts/inspect_tripdata.py --path data/raw/202401-citibike-tripdata.zip
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import pandas as pd


def load_from_zip(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path, "r") as zf:
        members = [name for name in zf.namelist() if not name.endswith("/")]
        if not members:
            raise ValueError("ZIP file is empty")

        print("Files inside ZIP:")
        for name in members:
            print(f"- {name}")

        target_name = members[0]
        print(f"\nReading first file in ZIP: {target_name}")

        with zf.open(target_name) as f:
            lower = target_name.lower()
            if lower.endswith(".csv"):
                return pd.read_csv(f)
            if lower.endswith(".parquet"):
                return pd.read_parquet(f)

        raise ValueError(f"Unsupported file type inside ZIP: {target_name}")


def load_dataframe(path: Path) -> pd.DataFrame:
    lower = path.name.lower()

    if lower.endswith(".zip"):
        return load_from_zip(path)
    if lower.endswith(".csv"):
        return pd.read_csv(path)
    if lower.endswith(".parquet"):
        return pd.read_parquet(path)

    raise ValueError("Unsupported file type. Use ZIP, CSV, or Parquet.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect Citi Bike tripdata schema")
    parser.add_argument(
        "--path",
        required=True,
        help="Path to ZIP, CSV, or Parquet tripdata file",
    )
    args = parser.parse_args()

    path = Path(args.path)
    if not path.exists():
        print(f"[fail] File not found: {path}")
        return 1

    try:
        df = load_dataframe(path)
    except Exception as exc:
        print(f"[fail] Could not load data: {exc}")
        return 1

    print("\n=== Data Summary ===")
    print(f"Rows:    {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    print("\n=== Columns ===")
    for col in df.columns:
        print(f"- {col}")

    print("\n=== Dtypes ===")
    print(df.dtypes)

    print("\n=== Null Counts ===")
    print(df.isna().sum().sort_values(ascending=False))

    datetime_candidates = [
        "started_at",
        "ended_at",
        "starttime",
        "stoptime",
        "rideable_type",
        "start_station_id",
        "end_station_id",
    ]

    print("\n=== Key Column Preview ===")
    for col in datetime_candidates:
        if col in df.columns:
            print(f"{col}:")
            print(df[col].head(5).to_list())

    print("\n=== Sample Rows ===")
    print(df.head(5).to_string())

    return 0


if __name__ == "__main__":
    sys.exit(main())
