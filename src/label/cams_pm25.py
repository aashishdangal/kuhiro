"""Fetch modelled PM2.5 in real ug/m3 from CAMS, via the Open-Meteo archive.

Why we want this alongside the station labels
---------------------------------------------
Our station labels are inverted from the US AQI index, because that is all the
WAQI API gives us. CAMS (the Copernicus Atmosphere Monitoring Service global
forecast) reports PM2.5 directly in ug/m3, hourly, gap-free, for any
coordinate. Having both lets us:

  * quantify how much the AQI inversion actually costs, by comparing the two
    series over the same hours;
  * keep a label for hours when every nearby station is faulty or stale;
  * run the "does the photo beat a physical model?" baseline that log.md D13
    lists as a candidate.

What it is NOT
--------------
CAMS is **model output, not a measurement**. It is a global model at roughly
40 km resolution, which cannot resolve the Kathmandu bowl or a winter
inversion inside it, and it is not a substitute for a station reading. So:

  * it is a *secondary* column, never the primary label;
  * any photo labelled only from CAMS is tier **D** (modelled value, log.md D8);
  * the paper must describe it as modelled, with the model name and resolution.

Usage:
    python -m src.label.cams_pm25 --start 2026-10-29 --end 2026-12-06
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

import requests
import yaml

API_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
RAW_DIR = Path("data/raw/weather")
DEFAULT_CONFIG = Path("configs/label_station.yaml")
REQUEST_TIMEOUT_SECONDS = 60

# Hourly variables we ask for. pm2_5 is the label; the rest are the companions
# that make it interpretable (and pm10 lets us sanity-check the ratio).
HOURLY_VARIABLES = ["pm2_5", "pm10", "aerosol_optical_depth", "dust"]

COLUMNS: list[str] = [
    "site",
    "latitude",
    "longitude",
    "time_utc",
    "pm25_ugm3_cams",
    "pm10_ugm3_cams",
    "aod_550_cams",
    "dust_ugm3_cams",
    "model",
    "fetched_at_utc",
]


def fetch_site(
    site: str, latitude: float, longitude: float, start: str, end: str
) -> list[dict[str, str]]:
    """Fetch the hourly CAMS series for one site and return it as rows."""
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ",".join(HOURLY_VARIABLES),
        "start_date": start,
        "end_date": end,
        # Ask for UTC explicitly: the Nepal offset is the classic bug here.
        "timezone": "UTC",
        # The global CAMS domain; the European one does not cover Nepal.
        "domains": "cams_global",
    }
    response = requests.get(API_URL, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
    response.raise_for_status()
    body = response.json()
    if "hourly" not in body:
        raise RuntimeError(f"unexpected response for {site}: {body}")

    hourly = body["hourly"]
    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def cell(name: str, index: int) -> str:
        value = hourly.get(name, [None] * len(hourly["time"]))[index]
        return "" if value is None else str(value)  # missing stays missing

    return [
        {
            "site": site,
            "latitude": str(latitude),
            "longitude": str(longitude),
            # Open-Meteo returns "YYYY-MM-DDTHH:MM"; make it explicit UTC.
            "time_utc": f"{stamp}:00Z",
            "pm25_ugm3_cams": cell("pm2_5", i),
            "pm10_ugm3_cams": cell("pm10", i),
            "aod_550_cams": cell("aerosol_optical_depth", i),
            "dust_ugm3_cams": cell("dust", i),
            "model": "cams_global",
            "fetched_at_utc": fetched_at,
        }
        for i, stamp in enumerate(hourly["time"])
    ]


def fetch(config: dict, start: str, end: str, out_dir: Path = RAW_DIR) -> Path:
    """Fetch every configured site and write one CSV covering the date range."""
    rows: list[dict[str, str]] = []
    for site, place in config["sites"].items():
        site_rows = fetch_site(site, place["latitude"], place["longitude"], start, end)
        print(f"{site}: {len(site_rows)} hourly rows")
        rows += site_rows

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"cams_pm25_{start}_{end}.csv"
    if out_path.exists():
        print(f"{out_path} already exists; keeping it (data/raw is append-only).")
        return out_path
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {out_path} ({len(rows)} rows).")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, help="first date, YYYY-MM-DD (UTC)")
    parser.add_argument("--end", required=True, help="last date, YYYY-MM-DD (UTC)")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out-dir", type=Path, default=RAW_DIR)
    args = parser.parse_args()

    with args.config.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    fetch(config, args.start, args.end, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
