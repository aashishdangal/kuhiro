"""Label our own handheld photos from OpenAQ hourly PM2.5, with an aqicn cross-check.

Input:  data/manifest.csv              (one row per photo)
        data/interim/stations.csv      (from src.label.fetch_aq)
        data/interim/aq_hourly.csv     (hourly means in native ug/m3)
        data/interim/measurements.csv  (from src.label.station_log, cross-check only)
Output: data/processed/labels_own.csv

Why this exists alongside `match_station.py` (log.md D51). That module matches photos to
the aqicn station log: 30-minute instantaneous readings on the US AQI scale, inverted to
ug/m3, whose nearest station to Imadol is 3.79 km away across the valley. OpenAQ has a
station 0.74 km from the site - in the same settlement as the photos - reporting native
ug/m3, so there is no AQI inversion and no rounding uncertainty to carry.

The two sources disagreed by up to 5x on the same photo (4.32 vs 20.1 ug/m3 on
2026-10-30). That disagreement is a result about low-cost sensor uncertainty, not noise to
hide, so every row here also carries the aqicn value and the signed difference.

Three rules make the matching defensible rather than merely close:

* **Same clock hour first, at any allowed distance.** An hourly mean is a statement about
  an hour. A nearer station is preferred only among stations that actually cover the
  photo's own hour; an adjacent hour is used only when no station covers that hour at all.

* **Excluded stations are skipped before distance is considered**, so a monitor sited on a
  brick-kiln cluster cannot become a photo's label by being nearest (configs/
  label_station.yaml, `excluded_stations`).

* **No official station is reachable here, and that is a finding.** Of 28 stations within
  5 km of Imadol, zero are official; the two AirNow monitors are 6.14 km and 8.58 km away
  and both series end before these photos were taken. Tier L is therefore the ceiling for
  this subset permanently, not pending a check (log.md D51).

Usage:
    python -m src.label.match_openaq --config configs/label_station.yaml
    python -m src.label.match_openaq --config configs/label_station.yaml --no-write-back
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.label.match_station import (
    MANIFEST_PATH,
    assign_tier,
    classify_station,
    haversine_km,
    load_config,
    nearest_reading,
    parse_utc,
    readings_by_station,
    station_positions,
    write_back_tiers,
)
from src.label.station_log import INTERIM_PATH as MEASUREMENTS_PATH
from src.label.station_log import load_measurements

STATIONS_PATH = Path("data/interim/stations.csv")
HOURLY_PATH = Path("data/interim/aq_hourly.csv")
OUTPUT_PATH = Path("data/processed/labels_own.csv")
DEFAULT_CONFIG = Path("configs/label_station.yaml")

#: Minutes in an hour, as the gap a same-clock-hour and an adjacent-hour match report.
#: A mean over the photo's own hour is the best this source can do, so it is given gap 0
#: and reaches whatever tier its distance and station type allow. An adjacent hour is
#: given 60, which the tier table admits to C and L but not to A or B.
SAME_HOUR_GAP_MIN = 0.0
ADJACENT_HOUR_GAP_MIN = 60.0

COLUMNS: list[str] = [
    "photo_id",
    "taken_at_utc",
    "site",
    "source",
    "pm25_ugm3",                # the label: an hourly mean, already in ug/m3
    "label_quality",            # A/B/C/L tier, per log.md D23
    "label_source",             # "openaq"
    "match_basis",              # same_clock_hour or adjacent_hour
    "hour_utc",                 # the hour the mean covers
    "offset_min",               # photo time minus the midpoint of that hour, signed
    "station_type",             # official or lowcost; unverified counts as lowcost
    "station_id",
    "station",
    "station_provider",
    "station_distance_km",
    "n_sensors",                # how many sensors the hourly mean averaged
    "humidity_corrected",       # "false": these low-cost sensors are uncorrected
    "stations_considered",      # how many were in range after exclusions
    "stations_excluded",        # how many in-range stations the blocklist removed
    # The independent aqicn estimate, for comparison only. Never the label.
    "aqicn_pm25_ugm3",
    "aqicn_station",
    "aqicn_distance_km",
    "aqicn_time_gap_min",
    "aqicn_minus_openaq",       # signed difference in ug/m3
    "unlabelled_reason",        # empty when the photo was labelled
]


def floor_hour(moment: datetime) -> str:
    """Return the UTC clock hour containing `moment`, as the hourly table spells it."""
    return moment.strftime("%Y-%m-%dT%H:00:00Z")


def shift_hour(hour: str, hours: int) -> str:
    """Return `hour` moved by `hours`, keeping the table's format."""
    return (parse_utc(hour) + timedelta(hours=hours)).strftime("%Y-%m-%dT%H:00:00Z")


def hour_midpoint(hour: str) -> datetime:
    """Return the midpoint of an hourly mean: the instant it is centred on."""
    return parse_utc(hour) + timedelta(minutes=30)


def load_stations(path: Path = STATIONS_PATH) -> dict[str, dict[str, str]]:
    """Return {station_id: station row} for stations with usable coordinates."""
    stations: dict[str, dict[str, str]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                float(row["latitude"]), float(row["longitude"])
            except (ValueError, KeyError):
                continue  # no coordinates means no distance check, so it cannot be used
            stations[row["station_id"]] = row
    return stations


def load_hourly(path: Path = HOURLY_PATH) -> dict[str, dict[str, dict[str, str]]]:
    """Return {station_id: {hour_utc: row}} for every usable hourly mean."""
    series: dict[str, dict[str, dict[str, str]]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not row["pm25"]:
                continue  # an hour with no concentration cannot be a label
            series.setdefault(row["station_id"], {})[row["hour_utc"]] = row
    return series


def excluded_ids_and_names(config: dict) -> tuple[set[str], set[str]]:
    """Return the blocklisted station ids and names from the config.

    Each entry may give `id`, `name`, or both; a bare string is read as an id. Entries are
    matched on either field so a station can be excluded before its id is known.
    """
    ids: set[str] = set()
    names: set[str] = set()
    for entry in config.get("excluded_stations") or []:
        if isinstance(entry, str):
            ids.add(entry.strip())
            continue
        if entry.get("id"):
            ids.add(str(entry["id"]).strip())
        if entry.get("name"):
            names.add(str(entry["name"]).strip())
    return ids, names


def candidate_stations(
    site: dict,
    stations: dict[str, dict[str, str]],
    config: dict,
) -> tuple[list[tuple[float, str]], int]:
    """Return (in-range stations as (distance, id), nearest first; count excluded).

    Exclusions are applied *before* distance ordering, so a blocklisted station can never
    be chosen by being nearest.
    """
    max_km = config["matching"]["max_distance_km"]
    ids, names = excluded_ids_and_names(config)

    candidates: list[tuple[float, str]] = []
    excluded = 0
    for station_id, row in stations.items():
        distance = haversine_km(
            site["latitude"], site["longitude"],
            float(row["latitude"]), float(row["longitude"]),
        )
        if distance > max_km:
            continue
        if station_id in ids or row["name"].strip() in names:
            excluded += 1
            continue
        candidates.append((distance, station_id))
    candidates.sort()
    return candidates, excluded


def find_hourly_match(
    taken_at: datetime,
    candidates: list[tuple[float, str]],
    series: dict[str, dict[str, dict[str, str]]],
    allow_adjacent: bool,
) -> tuple[float, str, str, str] | None:
    """Return (distance, station_id, hour, match_basis) for the best hourly mean.

    Two passes, because closeness in time beats closeness in space here: an hourly mean
    over the photo's own hour is what the label claims to be, while an adjacent hour is a
    different hour's air. So every in-range station is asked for the photo's own hour
    first, nearest first; only if none has it is the adjacent hour considered.
    """
    photo_hour = floor_hour(taken_at)
    for distance, station_id in candidates:
        if photo_hour in series.get(station_id, {}):
            return distance, station_id, photo_hour, "same_clock_hour"

    if not allow_adjacent:
        return None

    for distance, station_id in candidates:
        # Candidates are distance-sorted, so the first station with either neighbouring
        # hour wins. Where it has both, take the hour whose midpoint sits nearer the
        # photo, so the label is the closer of the two in time.
        options = [
            shift_hour(photo_hour, offset)
            for offset in (-1, 1)
            if shift_hour(photo_hour, offset) in series.get(station_id, {})
        ]
        if options:
            hour = min(options, key=lambda h: abs((taken_at - hour_midpoint(h)).total_seconds()))
            return distance, station_id, hour, "adjacent_hour"
    return None


def aqicn_cross_check(
    taken_at: datetime,
    site: dict,
    grouped: dict[str, list[dict]],
    positions: dict[str, tuple[float, float, str]],
    config: dict,
) -> dict[str, str]:
    """Return the independent aqicn estimate for this photo, or empty strings.

    This is never the label. It exists so the disagreement between two low-cost sources
    can be measured and reported (log.md D51).
    """
    blank = {
        "aqicn_pm25_ugm3": "", "aqicn_station": "",
        "aqicn_distance_km": "", "aqicn_time_gap_min": "",
    }
    rules = config["matching"]
    in_range = sorted(
        (haversine_km(site["latitude"], site["longitude"], lat, lon), station_id)
        for station_id, (lat, lon, _name) in positions.items()
        if haversine_km(site["latitude"], site["longitude"], lat, lon)
        <= rules["max_distance_km"]
    )
    for distance, station_id in in_range:
        found = nearest_reading(grouped.get(station_id, []), taken_at)
        if found is None:
            continue
        reading, gap_min = found
        if abs(gap_min) > rules["max_time_gap_min"]:
            continue
        if rules.get("exclude_censored", True) and reading["aqi_censored"] == "true":
            continue
        return {
            "aqicn_pm25_ugm3": reading["pm25_ugm3"],
            "aqicn_station": reading["station"],
            "aqicn_distance_km": f"{distance:.2f}",
            "aqicn_time_gap_min": f"{gap_min:.1f}",
        }
    return blank


def match_photo(
    photo: dict[str, str],
    site: dict,
    stations: dict[str, dict[str, str]],
    series: dict[str, dict[str, dict[str, str]]],
    grouped: dict[str, list[dict]],
    positions: dict[str, tuple[float, float, str]],
    config: dict,
) -> dict[str, str]:
    """Build one output row for one photo."""
    taken_at = parse_utc(photo["taken_at_utc"])
    row = {col: "" for col in COLUMNS}
    row.update({
        "photo_id": photo["id"],
        "taken_at_utc": photo["taken_at_utc"],
        "site": photo["site"],
        "source": photo["source"],
        "label_source": "openaq",
        "humidity_corrected": "false",
    })
    row.update(aqicn_cross_check(taken_at, site, grouped, positions, config))

    candidates, excluded = candidate_stations(site, stations, config)
    row["stations_considered"] = str(len(candidates))
    row["stations_excluded"] = str(excluded)

    if not candidates:
        row["unlabelled_reason"] = (
            f"no station within {config['matching']['max_distance_km']} km of "
            f"{photo['site']} after exclusions"
        )
        return row

    allow_adjacent = config.get("own_photo_labels", {}).get("allow_adjacent_hour", True)
    found = find_hourly_match(taken_at, candidates, series, allow_adjacent)
    if found is None:
        nearest_km = candidates[0][0]
        row["unlabelled_reason"] = (
            f"no hourly mean for the photo's hour at any of {len(candidates)} station(s) "
            f"in range (nearest {nearest_km:.2f} km)"
        )
        return row

    distance, station_id, hour, basis = found
    reading = series[station_id][hour]
    station = stations[station_id]
    station_type = classify_station(
        station_id, station["name"], config.get("official_stations") or []
    )
    # A station the fetcher already identified as official stays official: that came from
    # its provider (AirNow), which is a positive identification, not an assumption.
    if station.get("station_type") == "official":
        station_type = "official"

    gap = SAME_HOUR_GAP_MIN if basis == "same_clock_hour" else ADJACENT_HOUR_GAP_MIN
    tier = assign_tier(distance, gap, station_type, config["tiers"])
    if tier is None:
        row["unlabelled_reason"] = (
            f"nearest usable station {station['name']} at {distance:.2f} km earns no tier"
        )
        return row

    offset_min = (taken_at - hour_midpoint(hour)).total_seconds() / 60.0
    row.update({
        "pm25_ugm3": reading["pm25"],
        "label_quality": tier,
        "match_basis": basis,
        "hour_utc": hour,
        "offset_min": f"{offset_min:.1f}",
        "station_type": station_type,
        "station_id": station_id,
        "station": station["name"],
        "station_provider": station.get("provider", ""),
        "station_distance_km": f"{distance:.2f}",
        "n_sensors": reading.get("n_sensors", ""),
    })
    if row["aqicn_pm25_ugm3"]:
        row["aqicn_minus_openaq"] = (
            f"{float(row['aqicn_pm25_ugm3']) - float(reading['pm25']):+.2f}"
        )
    return row


def match(
    config: dict,
    manifest_path: Path = MANIFEST_PATH,
    stations_path: Path = STATIONS_PATH,
    hourly_path: Path = HOURLY_PATH,
    measurements_path: Path = MEASUREMENTS_PATH,
    out_path: Path = OUTPUT_PATH,
) -> tuple[dict[str, int], list[dict[str, str]]]:
    """Label every own photo in the manifest from OpenAQ. Returns counts and the rows."""
    stations = load_stations(stations_path)
    series = load_hourly(hourly_path)

    grouped: dict[str, list[dict]] = {}
    positions: dict[str, tuple[float, float, str]] = {}
    if measurements_path.exists():
        measurements = load_measurements(measurements_path)
        grouped = readings_by_station(measurements)
        positions = station_positions(measurements)

    with manifest_path.open(newline="", encoding="utf-8") as f:
        photos = [row for row in csv.DictReader(f) if row["dataset"] == "own"]

    counts = {
        "own_photos": len(photos), "labelled": 0, "unlabelled": 0, "unknown_site": 0,
        "same_clock_hour": 0, "adjacent_hour": 0, "cross_checked": 0,
    }
    rows: list[dict[str, str]] = []
    for photo in photos:
        site = config["sites"].get(photo["site"])
        if site is None:
            row = {col: "" for col in COLUMNS}
            row.update({
                "photo_id": photo["id"],
                "taken_at_utc": photo["taken_at_utc"],
                "site": photo["site"],
                "source": photo["source"],
                "label_source": "openaq",
                "humidity_corrected": "false",
                "unlabelled_reason": f"site {photo['site']!r} is not in the config",
            })
            counts["unknown_site"] += 1
        else:
            row = match_photo(photo, site, stations, series, grouped, positions, config)
        counts["labelled" if row["pm25_ugm3"] else "unlabelled"] += 1
        if row["match_basis"]:
            counts[row["match_basis"]] += 1
        if row["aqicn_minus_openaq"]:
            counts["cross_checked"] += 1
        rows.append(row)

    rows.sort(key=lambda r: r["taken_at_utc"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return counts, rows


def disagreement_summary(rows: list[dict[str, str]]) -> str:
    """Describe how far the two independent low-cost sources sit apart."""
    deltas = [abs(float(r["aqicn_minus_openaq"])) for r in rows if r["aqicn_minus_openaq"]]
    if not deltas:
        return "  (no photo had both an OpenAQ and an aqicn estimate)"
    ratios = [
        max(float(r["aqicn_pm25_ugm3"]), float(r["pm25_ugm3"]))
        / max(min(float(r["aqicn_pm25_ugm3"]), float(r["pm25_ugm3"])), 0.01)
        for r in rows
        if r["aqicn_minus_openaq"] and float(r["pm25_ugm3"]) > 0
    ]
    worst = max(ratios) if ratios else float("nan")
    return (
        f"  aqicn vs openaq on {len(deltas)} photo(s): "
        f"mean |diff| {sum(deltas) / len(deltas):.1f} ug/m3, "
        f"max |diff| {max(deltas):.1f}, worst ratio {worst:.1f}x"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--stations", type=Path, default=STATIONS_PATH)
    parser.add_argument("--hourly", type=Path, default=HOURLY_PATH)
    parser.add_argument("--measurements", type=Path, default=MEASUREMENTS_PATH)
    parser.add_argument("--out", type=Path, default=OUTPUT_PATH)
    parser.add_argument(
        "--no-write-back", dest="write_back", action="store_false",
        help="leave data/manifest.csv alone instead of refreshing its label_quality column",
    )
    args = parser.parse_args()

    counts, rows = match(
        load_config(args.config), args.manifest, args.stations, args.hourly,
        args.measurements, args.out,
    )
    print(f"Wrote {args.out}")
    for key, value in counts.items():
        print(f"  {key:16s} {value}")
    print(disagreement_summary(rows))

    if args.write_back:
        written = write_back_tiers(rows, args.manifest)
        print(f"\nRefreshed label_quality in {args.manifest}")
        for key in ("rows", "changed", "cleared", "not_matched"):
            print(f"  {key:16s} {written[key]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
