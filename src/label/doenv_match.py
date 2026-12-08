"""Match Mapillary photos to DoENV **daily** PM2.5, as a separate weak tier.

Why this exists: the coverage report (log.md D40) found leave-one-city-out
unavailable - 474 of 482 independent labels sit in the Kathmandu valley, and
the next cities have 4, 3 and 1. DoENV is the only PM2.5 source covering the
rest of Nepal before the low-cost network began in 2025 (D45), so it is the
only route back to a held-out city.

**These labels are strictly weaker than the hourly ones and must never be
pooled with them.** Two reasons, both measured rather than assumed:

* **Daily means.** Substituting a day's mean for the actual hour costs ~15.2
  ug/m3 MAE, 16.0 at the 15:00-17:00 hours Mapillary mostly captures, against a
  median valley label of 28.0 (D45). Every row here carries
  `label_resolution=daily` and that noise floor has to be quoted with any
  metric computed from it.
* **Geocoded stations.** DoENV publishes no coordinates, so each station was
  placed by name through OpenStreetMap and is good to a kilometre or two at
  best, worse for the five marked `guess` or `city-only`. `station_geocode_*`
  columns carry that per row so a reader can filter on it.

The radius is therefore a config value rather than the hourly 5 km: matching a
photo to within 5 km of a point that is itself only known to +/-2 km claims a
precision that does not exist. Plan 4's 5 km rule is unchanged for hourly
labels; this is a separate, declared tier, and the default stays 5 km until
that trade is decided (CLAUDE.md: propose, do not change settled rules).
"""

from __future__ import annotations

import argparse
import csv
import collections
from datetime import datetime
from pathlib import Path

import yaml

from src.geo import haversine_km
from src.ingest.coverage import cap_evenly, local_parts, season_for, thin_by_distance, us_aqi
from src.solar import solar_elevation_deg

LABEL_COLUMNS = [
    "image_id", "sequence", "captured_at_utc", "local_date", "local_hour",
    "latitude", "longitude", "sun_elevation_deg", "label_group",
    "pm25", "us_aqi", "aqi_category", "label_resolution", "label_tier",
    "station_id", "station_name", "station_km", "city", "region",
    "station_geocode_precision", "station_geocode_corroborated_km", "season",
]


def load_daily(path: Path) -> dict[tuple[str, str], float]:
    """(station_name, local date) -> daily mean PM2.5."""
    out: dict[tuple[str, str], float] = {}
    with path.open() as handle:
        for row in csv.DictReader(handle):
            out[(row["station_name"], row["date_local"])] = float(row["pm25"])
    return out


def nearest_with_data(latitude: float, longitude: float, local_date: str,
                      stations: list[dict], daily: dict, radius_km: float
                      ) -> tuple[dict, float] | None:
    """Closest DoENV station inside `radius_km` that measured on that date.

    "That measured on that date" matters as much as distance: these stations
    run intermittently, so the nearest one is often silent that day.
    """
    best = None
    for station in stations:
        if not station["latitude"]:
            continue
        if (station["name"], local_date) not in daily:
            continue
        distance = haversine_km(latitude, longitude,
                                float(station["latitude"]), float(station["longitude"]))
        if distance <= radius_km and (best is None or distance < best[1]):
            best = (station, distance)
    return best


def build(config: dict, meta_path: Path, stations_path: Path, daily_path: Path
          ) -> tuple[list[dict], collections.Counter]:
    settings = config["stations"]
    exclusions = config["exclusions"]
    thinning = config["thinning"]
    radius = float(settings.get("doenv_radius_km", settings["radius_km"]))
    min_sun = float(exclusions["min_sun_elevation_deg"])

    stations = [r for r in csv.DictReader(stations_path.open())]
    daily = load_daily(daily_path)
    counts: collections.Counter = collections.Counter()

    rows: list[dict] = []
    with meta_path.open() as handle:
        for photo in csv.DictReader(handle):
            counts["fetched"] += 1
            if str(photo.get("is_pano", "")).lower() == "true":
                continue
            counts["after_panoramas"] += 1
            try:
                latitude, longitude = float(photo["latitude"]), float(photo["longitude"])
                moment = datetime.fromisoformat(photo["captured_at_utc"].replace("Z", "+00:00"))
            except (ValueError, KeyError):
                continue
            elevation = solar_elevation_deg(moment, latitude, longitude)
            if elevation < min_sun:
                continue
            counts["after_daylight"] += 1
            local_date, local_hour = local_parts(moment)
            found = nearest_with_data(latitude, longitude, local_date, stations, daily, radius)
            if found is None:
                continue
            station, distance = found
            counts["after_label"] += 1
            pm25 = daily[(station["name"], local_date)]
            index, category = us_aqi(pm25)
            rows.append({
                "image_id": photo["image_id"], "sequence": photo["sequence"],
                "captured_at_utc": photo["captured_at_utc"],
                "local_date": local_date, "local_hour": str(local_hour),
                "latitude": f"{latitude:.6f}", "longitude": f"{longitude:.6f}",
                "sun_elevation_deg": f"{elevation:.2f}",
                "label_group": f"{photo['sequence']}_{local_date}T{local_hour:02d}",
                "pm25": f"{pm25:.2f}", "us_aqi": str(index), "aqi_category": category,
                "label_resolution": "daily",
                # Not an A/B/C letter: those are defined for hourly labels (D23)
                # and reusing them here would let a daily label be mistaken for
                # a station-hour one in any later group-by.
                "label_tier": "daily",
                "station_id": station["station_id"], "station_name": station["name"],
                "station_km": f"{distance:.2f}",
                "city": station["city"], "region": station["region"],
                "station_geocode_precision": station["geocode_precision"],
                "station_geocode_corroborated_km": station["geocode_corroborated_km"],
                "season": season_for(local_date),
            })

    # Same thinning and cap as the hourly pipeline: a drive-hour is one
    # observation however the label was obtained (plan 7.2).
    by_sequence: dict[str, list[dict]] = collections.defaultdict(list)
    for row in rows:
        by_sequence[row["sequence"]].append(row)
    thinned: list[dict] = []
    for sequence in by_sequence.values():
        sequence.sort(key=lambda r: r["captured_at_utc"])
        thinned.extend(thin_by_distance(sequence, float(thinning["min_spacing_m"])))
    counts["after_spacing"] = len(thinned)

    by_group: dict[str, list[dict]] = collections.defaultdict(list)
    for row in thinned:
        by_group[row["label_group"]].append(row)
    capped: list[dict] = []
    for group in by_group.values():
        capped.extend(cap_evenly(group, int(thinning["max_per_label_group"])))
    counts["after_cap"] = len(capped)
    return capped, counts


def report(rows: list[dict], counts: collections.Counter) -> str:
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for row in rows:
        groups[row["label_group"]].append(row)
    lines = ["=" * 78,
             "DoENV DAILY LABELS - a separate, weaker tier (log.md D45/D46)",
             "=" * 78, "",
             "These are DAILY means. Using a day's mean for a photo's hour costs",
             "~15.2 ug/m3 MAE, 16.0 at the hours Mapillary captures, against a median",
             "valley label of 28.0. Never pool these with the hourly labels.", ""]
    for key in ["fetched", "after_panoramas", "after_daylight", "after_label",
                "after_spacing", "after_cap"]:
        lines.append(f"  {key:<22}{counts[key]:>10}")
    lines += ["", f"  INDEPENDENT LABELS     {len(groups):>10}", ""]

    by_city: dict[str, set] = collections.defaultdict(set)
    for group, members in groups.items():
        by_city[members[0]["city"] or "(unknown)"].add(group)
    lines.append("  independent labels by city:")
    for city, found in sorted(by_city.items(), key=lambda kv: -len(kv[1])):
        lines.append(f"      {city:<20}{len(found):>6}")
    lines += ["", "  by geocode precision of the labelling station:"]
    by_precision: dict[str, set] = collections.defaultdict(set)
    for group, members in groups.items():
        by_precision[members[0]["station_geocode_precision"]].add(group)
    for precision, found in sorted(by_precision.items(), key=lambda kv: -len(kv[1])):
        lines.append(f"      {precision:<20}{len(found):>6}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/collect_nepal.yaml"))
    parser.add_argument("--meta", type=Path, default=Path("data/interim/mapillary_meta.csv"))
    parser.add_argument("--stations", type=Path, default=Path("data/interim/doenv_stations.csv"))
    parser.add_argument("--daily", type=Path, default=Path("data/interim/aq_daily.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/doenv_candidates.csv"))
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    rows, counts = build(config, args.meta, args.stations, args.daily)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=LABEL_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(report(rows, counts))
    print(f"\nWrote {args.out}: {len(rows)} photos")


if __name__ == "__main__":
    main()
