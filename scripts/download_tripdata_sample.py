#!/usr/bin/env python3
"""
Download one Citi Bike monthly tripdata file into data/raw/.

Usage:
    python scripts/download_tripdata_sample.py --month 2024-01

Notes:
- Citi Bike monthly files are typically published as YYYYMM-citibike-tripdata.zip
- This script downloads the ZIP file only
"""

from __future__ import annotations

import argparse
import os
import ssl
import sys
from pathlib import Path
from urllib.request import Request, urlopen

import certifi


BASE_URL = "https://s3.amazonaws.com/tripdata"
RAW_DIR = Path("data/raw")
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())


def build_filename(month: str) -> str:
    compact = month.replace("-", "")
    return f"{compact}-citibike-tripdata.zip"


def download_file(url: str, destination: Path) -> None:
    request = Request(
        url,
        headers={"User-Agent": "citi-bike-demand-forecasting/0.1"},
    )

    with urlopen(request, context=SSL_CONTEXT, timeout=60) as response:
        total_size = response.headers.get("Content-Length")
        if total_size:
            print(f"Remote file size: {int(total_size) / 1024 / 1024:.2f} MB")

        with destination.open("wb") as f:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download one Citi Bike monthly tripdata ZIP")
    parser.add_argument(
        "--month",
        required=True,
        help="Month in YYYY-MM format, e.g. 2024-01",
    )
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    filename = build_filename(args.month)
    url = f"{BASE_URL}/{filename}"
    destination = RAW_DIR / filename

    print(f"Downloading Citi Bike tripdata for {args.month}")
    print(f"Source URL: {url}")
    print(f"Saving to:   {destination}")

    try:
        download_file(url, destination)
    except Exception as exc:
        print(f"[fail] Download failed: {exc}")
        return 1

    print("[ok] Download complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
