"""Match our own photos to reference-station PM2.5 readings.

Input:  data/manifest.csv              (one row per photo)
        data/interim/measurements.csv  (from src.label.station_log)
Output: data/processed/labels_station.csv

One output row per *photo*, carrying the label and its full provenance: which
station, how far away, how big the time gap was, which raw snapshot the
reading came from, and which label_quality tier that earns (log.md D23). A
photo that cannot be labelled defensibly gets a row with an empty label and a
reason, so nothing disappears silently.

Only `dataset == "own"` photos are matched here. External training datasets
ship their own labels and are handled separately.

Usage:
    python -m src.label.match_station --config configs/label_station.yaml
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import tempfile
from datetime import datetime
from pathlib import Path

import yaml

from src.ingest.manifest import COLUMNS as MANIFEST_COLUMNS
from src.ingest.manifest import STATION_TIERS
from src.label.station_log import INTERIM_PATH, load_measurements

MANIFEST_PATH = Path("data/manifest.csv")
OUTPUT_PATH = Path("data/processed/labels_station.csv")
DEFAULT_CONFIG = Path("configs/label_station.yaml")

EARTH_RADIUS_KM = 6371.0088

COLUMNS: list[str] = [
    "photo_id",
    "taken_at_utc",
    "site",
    "source",
    "pm25_ugm3",                # the label: inverted station reading
    "pm25_ugm3_halfwidth",      # uncertainty from inverting an integer index
    "pm25_aqi",                 # the station's index, as aqicn reported it
    "label_quality",            # A/B/C/L tier, per log.md D23
    "station_type",             # official or lowcost; unverified stations count as lowcost
    "station_id",
    "station",
    "station_distance_km",
    "time_gap_min",             # signed: positive = reading after the photo
    "reading_time_utc",
    "humidity_corrected",       # "false": we have no co-located sensor to correct
    "breakpoint_table",
    "snapshot",
    "unlabelled_reason",        # empty when the photo was labelled
]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km between two points given in degrees."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = phi2 - phi1
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def parse_utc(stamp: str) -> datetime:
    """Parse an ISO 8601 timestamp ending in Z into an aware datetime."""
    return datetime.fromisoformat(stamp.replace("Z", "+00:00"))


def assign_tier(
    distance_km: float, gap_min: float, station_type: str, tiers: dict
) -> str | None:
    """Return the best label_quality tier this reading earns (log.md D23).

    Tiers are checked best-first. A rule asking for `station_type: official` is
    unavailable to a low-cost sensor, so an unverified station can only ever reach
    tier L however close it is. None means the reading is too far away, too old, or
    from the wrong kind of station to carry any defensible tier.
    """
    for tier in ("A", "B", "C", "L"):
        rule = tiers.get(tier)
        if not rule:
            continue
        if distance_km > rule["max_distance_km"]:
            continue
        if abs(gap_min) > rule["max_time_gap_min"]:
            continue
        if rule.get("station_type") == "official" and station_type != "official":
            continue
        return tier
    return None


def classify_station(station_id: str, name: str, official: list[str]) -> str:
    """Return "official" only for stations we have positively identified as such.

    Everything else is "lowcost". The plan is explicit that an unclear station is
    treated as low-cost (docs/data_collection.md 3), and D19 is why: a sensor whose
    provider we have not checked must not be able to claim a good tier.
    """
    listed = {entry.strip() for entry in (official or [])}
    return "official" if (station_id in listed or name in listed) else "lowcost"


def station_positions(measurements: list[dict[str, str]]) -> dict[str, tuple[float, float, str]]:
    """Return {station_id: (latitude, longitude, name)} from the measurements table."""
    positions: dict[str, tuple[float, float, str]] = {}
    for row in measurements:
        try:
            positions[row["station_id"]] = (
                float(row["latitude"]), float(row["longitude"]), row["station"]
            )
        except (ValueError, KeyError):
            continue  # a station with no usable coordinates cannot be distance-checked
    return positions


def readings_by_station(measurements: list[dict[str, str]]) -> dict[str, list[dict]]:
    """Group usable readings by station, sorted in time.

    A reading with no concentration (an AQI of 0, or none at all) is not usable
    as a label and is left out here.
    """
    grouped: dict[str, list[dict]] = {}
    for row in measurements:
        if not row["pm25_ugm3"]:
            continue
        entry = dict(row)
        entry["_time"] = parse_utc(row["reading_time_utc"])
        grouped.setdefault(row["station_id"], []).append(entry)
    for rows in grouped.values():
        rows.sort(key=lambda r: r["_time"])
    return grouped


def nearest_reading(rows: list[dict], moment: datetime) -> tuple[dict, float] | None:
    """Return the reading closest in time to `moment`, with the signed gap in minutes."""
    if not rows:
        return None
    best = min(rows, key=lambda r: abs((r["_time"] - moment).total_seconds()))
    return best, (best["_time"] - moment).total_seconds() / 60.0


def match_photo(
    photo: dict[str, str],
    grouped: dict[str, list[dict]],
    positions: dict[str, tuple[float, float, str]],
    site: dict,
    config: dict,
) -> dict[str, str]:
    """Build one output row for one photo."""
    rules = config["matching"]
    tiers = config["tiers"]
    taken_at = parse_utc(photo["taken_at_utc"])

    base = {col: "" for col in COLUMNS}
    base.update({
        "photo_id": photo["id"],
        "taken_at_utc": photo["taken_at_utc"],
        "site": photo["site"],
        "source": photo["source"],
        "humidity_corrected": "false",
    })

    # Candidate stations: close enough to be worth considering, nearest first.
    candidates: list[tuple[float, str]] = []
    for station_id, (lat, lon, _name) in positions.items():
        distance = haversine_km(site["latitude"], site["longitude"], lat, lon)
        if distance <= rules["max_distance_km"]:
            candidates.append((distance, station_id))
    candidates.sort()

    if not candidates:
        base["unlabelled_reason"] = f"no station within {rules['max_distance_km']} km of {photo['site']}"
        return base

    for distance, station_id in candidates:
        found = nearest_reading(grouped.get(station_id, []), taken_at)
        if found is None:
            continue
        reading, gap_min = found
        if abs(gap_min) > rules["max_time_gap_min"]:
            continue
        if rules.get("exclude_censored", True) and reading["aqi_censored"] == "true":
            continue
        station_type = classify_station(
            station_id, reading["station"], config.get("official_stations") or []
        )
        tier = assign_tier(distance, gap_min, station_type, tiers)
        if tier is None:
            continue
        base.update({
            "pm25_ugm3": reading["pm25_ugm3"],
            "pm25_ugm3_halfwidth": reading["pm25_ugm3_halfwidth"],
            "pm25_aqi": reading["pm25_aqi"],
            "label_quality": tier,
            "station_type": station_type,
            "station_id": station_id,
            "station": reading["station"],
            "station_distance_km": f"{distance:.2f}",
            "time_gap_min": f"{gap_min:.1f}",
            "reading_time_utc": reading["reading_time_utc"],
            "breakpoint_table": reading["breakpoint_table"],
            "snapshot": reading["snapshot"],
        })
        return base

    nearest_km, _ = candidates[0]
    base["unlabelled_reason"] = (
        f"no usable reading within {rules['max_time_gap_min']} min "
        f"(nearest station {nearest_km:.2f} km away)"
    )
    return base


def write_back_tiers(
    label_rows: list[dict[str, str]],
    manifest_path: Path = MANIFEST_PATH,
) -> dict[str, int]:
    """Copy each photo's earned tier into the manifest's `label_quality` column.

    `label_quality` is the one derived column in the manifest: the tier depends on which
    station readings have arrived, so it is refreshed on every labelling run, while the
    photo's identity (id, path, hash, timestamp) stays exactly as ingested.

    Only the `label_quality` cell of a photo we actually matched is touched. A photo that
    could not be labelled is reset to "unlabelled", so a tier never outlives the reading
    that earned it - if a snapshot is rebuilt and a reading disappears, the manifest stops
    claiming a label. Rows are never added, removed or reordered, and the row count is
    asserted unchanged before anything is written.

    The file is replaced atomically via a temporary file in the same directory, so an
    interrupted run cannot leave a half-written manifest.
    """
    tier_of: dict[str, str] = {}
    for row in label_rows:
        tier = row["label_quality"]
        if tier and tier not in STATION_TIERS:
            raise ValueError(
                f"refusing to write tier {tier!r} for {row['photo_id']} into the manifest: "
                f"only {sorted(STATION_TIERS)} are station tiers"
            )
        tier_of[row["photo_id"]] = tier or "unlabelled"

    with manifest_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != MANIFEST_COLUMNS:
            raise RuntimeError(
                f"manifest header is {reader.fieldnames}, expected {MANIFEST_COLUMNS}; "
                "not rewriting it"
            )
        rows = list(reader)

    counts = {"rows": len(rows), "changed": 0, "cleared": 0, "not_matched": 0}
    for row in rows:
        if row["id"] not in tier_of:
            # A photo the matcher never saw (another dataset, or ingested after this
            # run): leave its cell exactly as it is.
            continue
        tier = tier_of[row["id"]]
        if row["label_quality"] == tier:
            continue
        if tier == "unlabelled":
            counts["cleared"] += 1
        else:
            counts["changed"] += 1
        row["label_quality"] = tier

    counts["not_matched"] = sum(1 for r in rows if r["id"] not in tier_of)
    assert len(rows) == counts["rows"], "row count changed; refusing to write"

    directory = manifest_path.parent
    with tempfile.NamedTemporaryFile(
        "w", newline="", encoding="utf-8", dir=directory, delete=False,
        prefix=manifest_path.name + ".", suffix=".tmp",
    ) as tmp:
        writer = csv.DictWriter(tmp, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
        tmp_path = Path(tmp.name)
    os.replace(tmp_path, manifest_path)
    return counts


def match(
    config: dict,
    manifest_path: Path = MANIFEST_PATH,
    measurements_path: Path = INTERIM_PATH,
    out_path: Path = OUTPUT_PATH,
) -> tuple[dict[str, int], list[dict[str, str]]]:
    """Match every own photo in the manifest.

    Returns the counts for the run summary and the label rows that were written, so the
    caller can pass them to `write_back_tiers` without re-reading the output file.
    """
    measurements = load_measurements(measurements_path)
    grouped = readings_by_station(measurements)
    positions = station_positions(measurements)

    with manifest_path.open(newline="", encoding="utf-8") as f:
        photos = [row for row in csv.DictReader(f) if row["dataset"] == "own"]

    counts = {"own_photos": len(photos), "labelled": 0, "unlabelled": 0, "unknown_site": 0}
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
                "humidity_corrected": "false",
                "unlabelled_reason": f"site {photo['site']!r} is not in the config",
            })
            counts["unknown_site"] += 1
        else:
            row = match_photo(photo, grouped, positions, site, config)
        counts["labelled" if row["pm25_ugm3"] else "unlabelled"] += 1
        rows.append(row)

    rows.sort(key=lambda r: r["taken_at_utc"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return counts, rows


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    """Read the labelling config."""
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--measurements", type=Path, default=INTERIM_PATH)
    parser.add_argument("--out", type=Path, default=OUTPUT_PATH)
    parser.add_argument(
        "--no-write-back", dest="write_back", action="store_false",
        help="leave data/manifest.csv alone instead of refreshing its label_quality column",
    )
    args = parser.parse_args()

    counts, rows = match(
        load_config(args.config), args.manifest, args.measurements, args.out
    )
    print(f"Wrote {args.out}")
    for key, value in counts.items():
        print(f"  {key:14s} {value}")
    if counts["own_photos"] == 0:
        print("  (no own photos in the manifest yet - ingest some with /add-photo-batch)")

    if args.write_back:
        written = write_back_tiers(rows, args.manifest)
        print(f"\nRefreshed label_quality in {args.manifest}")
        print(f"  {'rows':14s} {written['rows']}")
        print(f"  {'tier set':14s} {written['changed']}")
        print(f"  {'tier cleared':14s} {written['cleared']}")
        print(f"  {'left alone':14s} {written['not_matched']} (not this run\'s dataset)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
