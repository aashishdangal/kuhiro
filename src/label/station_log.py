"""Clean a raw station-log snapshot into the interim measurements table.

Input:  data/raw/aqms/station_log_<date>.csv  (as the logger wrote it, untouched)
Output: data/interim/measurements.csv         (one row per station per reading)

What the cleaning does, and why each rule exists:

* **Converts the reading time to UTC.** The logger stores the station's own
  local time in `station_reading_time` and the offset in `timezone`. Nepal is
  UTC+05:45; the 45 minutes is the classic bug in this project, so the offset
  is parsed from the data rather than assumed, and a row whose offset is not
  +05:45 is dropped (it is a station in India or Tibet that slipped through).
  Both times are kept: `reading_time_utc` for joining, `reading_time_local`
  because the original source timestamp must survive (log.md D9).

* **Turns `pm25_aqi == 0` into missing.** 4,116 of 35,115 rows in the
  2026-12-06 snapshot are exactly 0, which is physically impossible in Nepal
  and would otherwise pull the mean down and inflate the "Good" category.
  These are sensor or API faults, so they become missing with a reason, never
  a zero concentration.

* **Flags readings at AQI 500 as censored.** 500 is the top of the scale, so
  the true concentration is only bounded below (>= 500.4 ug/m3 on the legacy
  table). The value is kept with `aqi_censored=true` so these rows can be
  excluded from regression metrics instead of silently biasing them downward.

* **Inverts the AQI to ug/m3** via `epa_pm25`, storing the rounding half-width
  alongside, and recording which breakpoint table was used.

* **Deduplicates on (station_id, reading_time_utc)**, keeping the earliest
  fetch. The logger already skips repeats, but a rebase or a restored backup
  could reintroduce them.

Usage:
    python -m src.label.station_log                    # newest snapshot
    python -m src.label.station_log --snapshot <path>
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.ingest.fetch_station_log import latest_snapshot
from src.label.epa_pm25 import AQI_MAX, DEFAULT_TABLE, aqi_from_pm25, pm25_from_aqi_with_uncertainty

INTERIM_PATH = Path("data/interim/measurements.csv")

NEPAL_OFFSET = "+05:45"
NEPAL_DELTA = timedelta(hours=5, minutes=45)

COLUMNS: list[str] = [
    "station_id",
    "station",
    "latitude",
    "longitude",
    "source",
    "reading_time_utc",        # ISO 8601 with Z: what we join on
    "reading_time_local",      # the station's own timestamp, kept verbatim
    "timezone",
    "pm25_aqi",                # the index exactly as aqicn gave it
    "pm25_ugm3",               # inverted concentration, empty when missing
    "pm25_ugm3_halfwidth",     # rounding uncertainty of the inversion
    "aqi_censored",            # "true" when the index is at the 500 ceiling
    "breakpoint_table",        # which EPA table the inversion used
    "missing_reason",          # why pm25_ugm3 is empty, else empty
    "temperature",
    "humidity",
    "fetch_time_utc",
    "snapshot",                # filename of the raw snapshot this row came from
]


def parse_logger_time(stamp: str) -> datetime:
    """Parse the logger's 'YYYY-MM-DD HH:MM:SS' format as a naive datetime."""
    return datetime.strptime(stamp.strip(), "%Y-%m-%d %H:%M:%S")


def to_utc(local_stamp: str, offset: str) -> datetime:
    """Convert a station's local timestamp to an aware UTC datetime.

    Only Nepal time is accepted; anything else raises, because the logger is
    supposed to have filtered those rows out already.
    """
    if offset.strip() != NEPAL_OFFSET:
        raise ValueError(f"unexpected timezone offset {offset!r}, expected {NEPAL_OFFSET}")
    return (parse_logger_time(local_stamp) - NEPAL_DELTA).replace(tzinfo=timezone.utc)


def iso_z(moment: datetime) -> str:
    """Format an aware UTC datetime as ISO 8601 ending in Z."""
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def clean_row(raw: dict[str, str], snapshot_name: str, table: str) -> dict[str, str] | None:
    """Turn one raw logger row into one interim row, or None if it must be dropped."""
    try:
        reading_utc = to_utc(raw["station_reading_time"], raw["timezone"])
    except ValueError:
        return None  # not a Nepal station, or an unparseable timestamp

    index_text = raw["pm25_aqi"].strip()
    pm25 = halfwidth = missing_reason = ""
    censored = "false"

    if index_text == "":
        missing_reason = "api_gave_no_pm25"
    else:
        index = float(index_text)
        if index <= 0:
            # Physically impossible here: a sensor or API fault, not clean air.
            missing_reason = "aqi_zero_treated_as_fault"
        elif index > AQI_MAX:
            missing_reason = "aqi_above_scale"
        else:
            if index >= AQI_MAX:
                censored = "true"
            value, half = pm25_from_aqi_with_uncertainty(int(index), table)
            pm25, halfwidth = f"{value:.2f}", f"{half:.2f}"

    return {
        "station_id": raw["station_id"],
        "station": raw["station"],
        "latitude": raw["latitude"],
        "longitude": raw["longitude"],
        "source": raw["source"],
        "reading_time_utc": iso_z(reading_utc),
        "reading_time_local": raw["station_reading_time"],
        "timezone": raw["timezone"],
        "pm25_aqi": index_text,
        "pm25_ugm3": pm25,
        "pm25_ugm3_halfwidth": halfwidth,
        "aqi_censored": censored,
        "breakpoint_table": table if pm25 else "",
        "missing_reason": missing_reason,
        "temperature": raw["temperature"],
        "humidity": raw["humidity"],
        "fetch_time_utc": raw["fetch_time_utc"],
        "snapshot": snapshot_name,
    }


def clean(
    snapshot: Path,
    out_path: Path = INTERIM_PATH,
    table: str = DEFAULT_TABLE,
) -> dict[str, int]:
    """Clean one snapshot into `out_path`. Returns counts for the run summary."""
    counts = {"read": 0, "dropped_not_nepal": 0, "duplicates": 0, "written": 0, "missing": 0,
              "censored": 0}
    seen: set[tuple[str, str]] = set()
    rows: list[dict[str, str]] = []

    with snapshot.open(newline="", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            counts["read"] += 1
            cleaned = clean_row(raw, snapshot.name, table)
            if cleaned is None:
                counts["dropped_not_nepal"] += 1
                continue
            key = (cleaned["station_id"], cleaned["reading_time_utc"])
            if key in seen:
                counts["duplicates"] += 1
                continue
            seen.add(key)
            if cleaned["missing_reason"]:
                counts["missing"] += 1
            if cleaned["aqi_censored"] == "true":
                counts["censored"] += 1
            rows.append(cleaned)

    rows.sort(key=lambda r: (r["reading_time_utc"], r["station_id"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    counts["written"] = len(rows)
    return counts


def load_measurements(path: Path = INTERIM_PATH) -> list[dict[str, str]]:
    """Read the interim measurements table."""
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=None,
                        help="raw snapshot to clean (default: the newest one)")
    parser.add_argument("--out", type=Path, default=INTERIM_PATH)
    parser.add_argument("--table", default=DEFAULT_TABLE,
                        help="EPA breakpoint table: legacy or epa2024")
    args = parser.parse_args()

    snapshot = args.snapshot or latest_snapshot()
    counts = clean(snapshot, args.out, args.table)
    print(f"Cleaned {snapshot} -> {args.out}")
    for key, value in counts.items():
        print(f"  {key:18s} {value}")
    # Sanity check that the inversion is self-consistent.
    assert aqi_from_pm25(pm25_from_aqi_with_uncertainty(167, args.table)[0], args.table) == 167
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
