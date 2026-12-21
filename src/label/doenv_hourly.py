"""Read DoENV's hourly PM2.5 workbooks (2021-2025, sent by email) into one tidy table.

Source: five workbooks the Department of Environment sent on 2026-12-14 in reply to our
data request (log.md D90), stored untouched in `data/raw/aqms/doenv_hourly/`. They are
the same official network as the daily workbooks read by `src/label/doenv.py` (EDM Grimm
180+ monitors), but **hourly**, which removes the ~15 ug/m3 cost of substituting a day's
mean for an hour (D45) wherever they have data.

Output: `data/interim/aq_doenv_hourly.csv`, one row per (station, hour) with a value.

## The timestamps are Nepal time, and that was checked, not assumed (D90)

Each row is stamped with a whole local hour and no timezone. D90 tested this against
AirNow Phora Durbar: reading the stamps as UTC correlates at r=+0.69, shifting them by
-5 h/-6 h at +0.89, and the diurnal curve only takes the normal valley shape in NPT. So:

    start_utc = stamp - 5:45,  and the value is the mean over [start_utc, start_utc + 1 h)

Because of the 45 minutes, a DoENV hour never lines up with a UTC clock hour: NPT 08:00
is 02:15 UTC. `hour_utc` is the UTC clock hour the reading overlaps for 45 of its 60
minutes (floor of `start_utc`), which is only for joining against hourly tables such as
the station validator's. **Labelling uses `start_utc`, never `hour_utc`.**

## Layout traps, all found in the real files

* **The date is not always column A.** Most 2025 sheets carry a blank row-number column,
  so the header is `(None, 'date', 'PM2.5')`. The header row is searched for `date`.
* **`NA` is the missing-value token**, meaning the hour failed DoENV's 80% per-minute
  availability rule (D90). It is missing data, never zero.
* **Padding rows.** Many 2023/2024 sheets end with thousands of `NA, NA` rows that have
  no date at all. They are skipped and counted.
* **2022 `SImara` holds the year twice**, stacked: the second copy is all `NA`. Duplicate
  hours are resolved by keeping the numeric value; if two *different* numbers ever claim
  one hour, the read stops instead of guessing.
* **Spelling and case vary by year** (`rara`, `BHaratpur`, `GBS Pkr`, `Kritipur`,
  `Shankapark`, `Pulchwok `). Sheet names are mapped onto the station table through
  `CANONICAL` in `src/label/doenv.py` plus `HOURLY_ALIASES` here, and the match is
  case-insensitive. A sheet that still matches no station is kept with an empty
  `station_id` and reported: it cannot be positioned, so it can never label a photo.

Usage:
    python -m src.label.doenv_hourly
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime
from pathlib import Path
from typing import Any, Iterator

from src.label.doenv import as_pm25, canonical_name

RAW_DIR = Path("data/raw/aqms/doenv_hourly")
STATIONS_PATH = Path("data/interim/doenv_stations.csv")
OUT_PATH = Path("data/interim/aq_doenv_hourly.csv")

#: Nepal Standard Time is UTC+05:45, with no daylight saving.
NPT_OFFSET = datetime.timedelta(hours=5, minutes=45)

COLUMNS = [
    "station_id",      # doenv_* id from doenv_stations.csv; empty = cannot be positioned
    "station_name",    # canonical name
    "sheet",           # sheet name exactly as DoENV wrote it
    "stamp_local",     # the stamp as written: start of the NPT hour
    "start_utc",       # stamp - 5:45. The averaging hour is [start_utc, start_utc + 1h)
    "hour_utc",        # floor(start_utc): the UTC clock hour it overlaps 45 min of. Joins only
    "pm25",
    "source_file",
]

#: Sheet spellings in the hourly files that `doenv.CANONICAL` does not cover. Keys are
#: lowercased and stripped. Deukhuri is the Dang station (doenv.CANONICAL already maps
#: "deukhuri, dang" to Dang), and its 2022 sheet is called plain "Dang".
HOURLY_ALIASES = {
    "gbs pkr": "GBS Pokhara",
    "kritipur": "Kirtipur",
    "shankapark": "Shankhapark",
    "deukhuri": "Dang",
    "deukhuri dang": "Dang",
}


def station_name_for(sheet: str) -> str:
    """The canonical station name for a sheet, before the case-insensitive lookup."""
    key = sheet.strip().lower()
    return HOURLY_ALIASES.get(key) or canonical_name(sheet)


def load_station_ids(path: Path = STATIONS_PATH) -> dict[str, tuple[str, str]]:
    """{lowercased name: (station_id, name)} from the DoENV station table."""
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        return {row["name"].strip().lower(): (row["station_id"], row["name"].strip())
                for row in csv.DictReader(f)}


def to_utc(stamp: datetime.datetime) -> datetime.datetime:
    """An NPT wall-clock stamp as a UTC instant."""
    return stamp - NPT_OFFSET


def _date_column(header: tuple) -> int | None:
    for index, cell in enumerate(header):
        if isinstance(cell, str) and cell.strip().lower() == "date":
            return index
    return None


def read_sheet(rows: list[tuple], where: str = "") -> tuple[dict[datetime.datetime, float], dict]:
    """One sheet's {NPT stamp: value}, plus counts of what was skipped and why.

    Raises ValueError if the header has no date column, or if two different numbers
    claim the same hour.
    """
    if not rows:
        return {}, {}
    date_col = _date_column(rows[0])
    if date_col is None:
        raise ValueError(f"{where}: no 'date' column in header {rows[0]!r}")
    value_col = date_col + 1

    values: dict[datetime.datetime, float] = {}
    counts = collections.Counter()
    for row in rows[1:]:
        stamp = row[date_col] if len(row) > date_col else None
        raw = row[value_col] if len(row) > value_col else None
        if not isinstance(stamp, datetime.datetime):
            counts["no_date"] += 1
            continue
        if stamp.minute or stamp.second:
            raise ValueError(f"{where}: stamp {stamp} is not a whole hour")
        value = as_pm25(raw)
        if value is None:
            counts["missing"] += 1
            continue
        if stamp in values:
            if abs(values[stamp] - value) > 1e-6:
                raise ValueError(f"{where}: {stamp} has two readings, "
                                 f"{values[stamp]} and {value}; fix by hand, do not guess")
            counts["duplicate_same"] += 1
            continue
        values[stamp] = value
    # A stamp seen once as NA and once with a number (2022 Simara) keeps the number:
    # `missing` above counted the NA copy, and that is all it was.
    return values, dict(counts)


def read_workbook(path: Path, stations: dict[str, tuple[str, str]]) -> Iterator[tuple[dict, dict]]:
    """Yield (row, None) for every reading, then (None, sheet_summary) per sheet."""
    import openpyxl  # imported here so the pure functions above test without it

    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        for sheet in workbook.sheetnames:
            rows = list(workbook[sheet].iter_rows(values_only=True))
            values, counts = read_sheet(rows, where=f"{path.name}:{sheet}")
            name = station_name_for(sheet)
            station_id, name = stations.get(name.lower(), ("", name))
            for stamp in sorted(values):
                start = to_utc(stamp)
                yield {
                    "station_id": station_id,
                    "station_name": name,
                    "sheet": sheet,
                    "stamp_local": stamp.strftime("%Y-%m-%dT%H:%M:%S"),
                    "start_utc": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "hour_utc": start.replace(minute=0).strftime("%Y-%m-%dT%H:00:00Z"),
                    "pm25": f"{values[stamp]:.3f}",
                    "source_file": path.name,
                }, None
            yield None, {"file": path.name, "sheet": sheet, "station_id": station_id,
                         "station_name": name, "n_valid": len(values), **counts}
    finally:
        workbook.close()


def build(raw_dir: Path = RAW_DIR, stations_path: Path = STATIONS_PATH,
          out_path: Path = OUT_PATH) -> list[dict]:
    """Read every workbook, write the interim table, return per-sheet summaries."""
    stations = load_station_ids(stations_path)
    rows: list[dict] = []
    summaries: list[dict] = []
    for path in sorted(raw_dir.glob("*.xlsx")):
        for row, summary in read_workbook(path, stations):
            if row is not None:
                rows.append(row)
            else:
                summaries.append(summary)

    # Two sheets for one station in one year would silently merge: refuse instead.
    seen: dict[tuple[str, str], str] = {}
    for row in rows:
        key = (row["station_name"], row["start_utc"])
        origin = f"{row['source_file']}:{row['sheet']}"
        if key in seen and seen[key] != origin:
            raise ValueError(f"{key} appears in both {seen[key]} and {origin}")
        seen[key] = origin

    rows.sort(key=lambda r: (r["station_name"], r["start_utc"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return summaries


def print_summary(summaries: list[dict], out_path: Path) -> None:
    total = sum(s["n_valid"] for s in summaries)
    print(f"{total:,} valid hourly readings from {len(summaries)} sheets -> {out_path}")
    print(f"{'file':<16}{'sheet':<16}{'station_id':<22}{'valid':>7}{'NA':>7}{'nodate':>8}")
    for s in summaries:
        print(f"{s['file']:<16}{s['sheet'].strip():<16}{s['station_id'] or '(UNPOSITIONED)':<22}"
              f"{s['n_valid']:>7}{s.get('missing', 0):>7}{s.get('no_date', 0):>8}")
    unpositioned = sorted({s["station_name"] for s in summaries if not s["station_id"]})
    if unpositioned:
        lost = sum(s["n_valid"] for s in summaries if not s["station_id"])
        print(f"\nNOT IN doenv_stations.csv, so these cannot label any photo "
              f"({lost:,} readings): {', '.join(unpositioned)}")
    print("\nTimestamps read as NPT; start_utc = stamp - 5:45 (log.md D90).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--stations", type=Path, default=STATIONS_PATH)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()
    summaries = build(args.raw_dir, args.stations, args.out)
    print_summary(summaries, args.out)


if __name__ == "__main__":
    main()
