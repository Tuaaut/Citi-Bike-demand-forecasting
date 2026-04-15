

#!/usr/bin/env python3
"""
Quick connectivity check for official Citi Bike data sources.
"""

from __future__ import annotations

import json
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


SYSTEM_DATA_URL = "https://citibikenyc.com/system-data"
TRIPDATA_INDEX_URL = "https://s3.amazonaws.com/tripdata/index.html"
GBFS_MANIFEST_URL = "https://gbfs.citibikenyc.com/gbfs/2.3/gbfs.json"


def fetch_text(url: str) -> str:
    request = Request(
        url,
        headers={
            "User-Agent": "citi-bike-demand-forecasting/0.1",
        },
    )
    with urlopen(request, timeout=20) as response:
        return response.read().decode("utf-8", errors="replace")


def fetch_json(url: str) -> dict:
    return json.loads(fetch_text(url))


def main() -> int:
    print("Checking Citi Bike official sources...")

    try:
        system_data_html = fetch_text(SYSTEM_DATA_URL)
        print(f"[ok] System data page reachable: {SYSTEM_DATA_URL}")
        print(f"     Page length: {len(system_data_html)} chars")
    except (HTTPError, URLError, TimeoutError) as exc:
        print(f"[fail] Could not reach system data page: {exc}")
        return 1

    try:
        tripdata_index_html = fetch_text(TRIPDATA_INDEX_URL)
        print(f"[ok] Tripdata bucket index reachable: {TRIPDATA_INDEX_URL}")
        print(f"     Index length: {len(tripdata_index_html)} chars")
    except (HTTPError, URLError, TimeoutError) as exc:
        print(f"[fail] Could not reach tripdata bucket index: {exc}")
        return 1

    try:
        manifest = fetch_json(GBFS_MANIFEST_URL)
        print(f"[ok] GBFS manifest reachable: {GBFS_MANIFEST_URL}")
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
        print(f"[fail] Could not read GBFS manifest: {exc}")
        return 1

    feeds = manifest.get("data", {}).get("en", {}).get("feeds", [])
    if not feeds:
        print("[fail] GBFS manifest did not include any English feeds.")
        return 1

    print("\nAvailable GBFS feeds:")
    for feed in feeds:
        name = feed.get("name", "<unknown>")
        url = feed.get("url", "<missing>")
        print(f"- {name}: {url}")

    station_status = next((f for f in feeds if f.get("name") == "station_status"), None)
    station_information = next((f for f in feeds if f.get("name") == "station_information"), None)

    if station_status and station_information:
        print("\nRecommended starting points:")
        print(f"- Station information: {station_information['url']}")
        print(f"- Station status: {station_status['url']}")

    print("\nConnection check complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
