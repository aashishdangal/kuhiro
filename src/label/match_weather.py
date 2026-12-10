"""Join every photo to its hour of weather, from the cached Open-Meteo archive.

What this produces
------------------
`data/processed/weather.csv`, one row per photo, joining by id to
`data/processed/labels.csv`. Linked tables, not one wide CSV (CLAUDE.md): the labeller owns
PM2.5 and this owns weather, and they are joined by photo id when a dataset is built.

The rules it follows
--------------------
* **Nearest hour, never interpolated.** ERA5 is hourly; a photo falls at most 30 minutes
  from one of those hours. The gap is recorded per photo as `weather_time_gap_min` rather
  than smoothed away, the same way the labeller records its time gap.
* **Nothing is invented.** A photo whose cell or hour is not in the cache gets a row with
  an explicit `no_weather_reason` and empty values. Missing stays missing.
* **Provenance on every row** (CLAUDE.md requires it of labels; weather is no different):
  which grid point served it, how far that is from the photo, which model, and the word
  `reanalysis`, so nothing downstream can mistake this for a measurement at the camera.

The four derived columns, and why they exist
--------------------------------------------
`boundary_layer_height` is unavailable for these years (configs/weather.yaml explains the
probe). BLH is what would have captured the winter inversion that traps the valley's air,
so in its absence three cheap surrogates of stagnation and one of the haze confound are
computed from the cell's own surrounding 24 hours:

  dew_point_depression_c   T - Td. Small means air near saturation: the haze-is-not-
                           pollution confound, in one number.
  wind_speed_mean_24h_kmh  a calm day does not flush the bowl.
  temp_range_24h_c         a suppressed diurnal range is the classic signature of a
                           winter inversion sitting on the valley.
  precip_sum_24h_mm        rain scavenges particulates; the hour's own value is usually 0
                           even when it poured that morning.

They are surrogates, not BLH, and the paper says so. The 24-hour window is the cached
hours within 12 hours either side of the photo, which the fetcher's 1-day padding
guarantees; a window that comes back short is reported in `window_hours` rather than
silently averaged over three hours.

Usage:
    python -m src.label.match_weather --config configs/weather.yaml
    python -m src.label.match_weather --config configs/weather.yaml --source own
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from src.label.fetch_weather import CACHE_DIR, COVERAGE_INDEX, cell_of, load_config

DEFAULT_CONFIG = Path("configs/weather.yaml")
OUT_PATH = Path("data/processed/weather.csv")
WINDOW_HOURS = 12  # either side, for the 24-hour derived columns

PROVENANCE_COLUMNS = [
    "photo_id",
    "dataset",
    "taken_at_utc",
    "latitude",
    "longitude",
    "weather_cell_lat",
    "weather_cell_lon",
    "weather_grid_lat",
    "weather_grid_lon",
    "weather_cell_distance_km",
    "weather_elevation_m",
    "weather_time_utc",
    "weather_time_gap_min",
    "weather_source",
    "weather_model",
    "weather_kind",
    "no_weather_reason",
]
DERIVED_COLUMNS = [
    "dew_point_depression_c",
    "wind_speed_mean_24h_kmh",
    "temp_range_24h_c",
    "precip_sum_24h_mm",
    "window_hours",
]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371.0088
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = phi2 - phi1
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def load_cache(cache_dir: Path) -> tuple[dict[tuple[float, float], dict[datetime, dict]], list[str]]:
    """Load every cached range file into {cell: {hour: row}}.

    Later files win on a duplicate hour, which is what makes the append-only cache
    coherent: a re-fetched range supersedes the earlier one without deleting it.
    """
    index = cache_dir / COVERAGE_INDEX
    if not index.exists():
        raise SystemExit(
            f"No weather cache at {index}. Run: python -m src.label.fetch_weather first."
        )
    entries = []
    with index.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                entries.append(json.loads(line))
    entries.sort(key=lambda e: e.get("fetched_at_utc", ""))

    cache: dict[tuple[float, float], dict[datetime, dict]] = defaultdict(dict)
    variables: list[str] = []
    for entry in entries:
        path = Path(entry["path"])
        if not path.exists():
            print(f"  warning: {path} is in the index but missing on disk; skipped")
            continue
        for variable in entry.get("variables", []):
            if variable not in variables:
                variables.append(variable)
        cell = (entry["cell_lat"], entry["cell_lon"])
        with path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                hour = datetime.fromisoformat(row["time_utc"].replace("Z", "+00:00"))
                cache[cell][hour] = row
    return cache, variables


def index_cells(
    cache: dict[tuple[float, float], dict[datetime, dict]],
) -> dict[tuple[float, float], list[datetime]]:
    """Sort each cell's hours once, so lookups can bisect instead of scanning.

    Without this, every photo scanned its cell's whole series twice - once to find the
    nearest hour and once for the 24-hour window. With 230,000 Mapillary frames that is
    hundreds of millions of comparisons and the join took six minutes; bisecting a sorted
    list turns each lookup into a handful.
    """
    return {cell: sorted(series) for cell, series in cache.items()}


def window_stats(
    series: dict[datetime, dict], hours_sorted: list[datetime], centre: datetime
) -> tuple[dict[str, str], int]:
    """The 24-hour stagnation surrogates, from cached hours only."""
    low, high = centre - timedelta(hours=WINDOW_HOURS), centre + timedelta(hours=WINDOW_HOURS)
    winds: list[float] = []
    temps: list[float] = []
    precip: list[float] = []
    hours = 0
    # bisect_left/right give the slice of the sorted hours inside the window.
    for hour in hours_sorted[
        bisect.bisect_left(hours_sorted, low) : bisect.bisect_right(hours_sorted, high)
    ]:
        row = series[hour]
        hours += 1
        for key, bucket in (
            ("wind_speed_10m", winds),
            ("temperature_2m", temps),
            ("precipitation", precip),
        ):
            text = (row.get(key) or "").strip()
            if text:
                bucket.append(float(text))
    stats = {
        "wind_speed_mean_24h_kmh": f"{sum(winds) / len(winds):.2f}" if winds else "",
        "temp_range_24h_c": f"{max(temps) - min(temps):.2f}" if temps else "",
        "precip_sum_24h_mm": f"{sum(precip):.2f}" if precip else "",
    }
    return stats, hours


def nearest_hour(hours_sorted: list[datetime], taken: datetime) -> datetime:
    """The cached hour closest to the photo. One real hour, never an interpolation."""
    position = bisect.bisect_left(hours_sorted, taken)
    options = [h for h in hours_sorted[max(0, position - 1) : position + 1]]
    return min(options, key=lambda hour: abs((hour - taken).total_seconds()))


def match_photo(
    photo: dict,
    cache: dict[tuple[float, float], dict[datetime, dict]],
    hour_index: dict[tuple[float, float], list[datetime]],
    variables: list[str],
    resolution: float,
) -> dict[str, str]:
    """One photo -> one row, or one row saying why there is none."""
    row = {column: "" for column in PROVENANCE_COLUMNS + variables + DERIVED_COLUMNS}
    row.update(
        photo_id=photo["id"],
        dataset=photo["dataset"],
        taken_at_utc=photo["taken_at_utc"].strftime("%Y-%m-%dT%H:%M:%SZ"),
        latitude=f"{photo['latitude']:.6f}",
        longitude=f"{photo['longitude']:.6f}",
        weather_source="open_meteo_archive",
        weather_kind="reanalysis",
    )
    cell = cell_of(photo["latitude"], photo["longitude"], resolution)
    row["weather_cell_lat"], row["weather_cell_lon"] = str(cell[0]), str(cell[1])
    series = cache.get(cell)
    if not series:
        row["no_weather_reason"] = "cell not in cache"
        return row

    taken = photo["taken_at_utc"]
    hours_sorted = hour_index[cell]
    # Nearest hour. Not an interpolation: one real hour is chosen and its gap recorded.
    nearest = nearest_hour(hours_sorted, taken)
    gap_min = abs((nearest - taken).total_seconds()) / 60.0
    if gap_min > 60:
        row["no_weather_reason"] = f"nearest cached hour is {gap_min / 60:.1f} h away"
        return row

    source = series[nearest]
    for variable in variables:
        row[variable] = source.get(variable, "")
    row.update(
        weather_grid_lat=source.get("grid_lat", ""),
        weather_grid_lon=source.get("grid_lon", ""),
        weather_elevation_m=source.get("elevation_m", ""),
        weather_time_utc=nearest.strftime("%Y-%m-%dT%H:%M:%SZ"),
        weather_time_gap_min=f"{gap_min:.1f}",
        weather_model=source.get("model", ""),
    )
    if source.get("grid_lat") and source.get("grid_lon"):
        row["weather_cell_distance_km"] = f"{haversine_km(photo['latitude'], photo['longitude'], float(source['grid_lat']), float(source['grid_lon'])):.2f}"

    temperature = (source.get("temperature_2m") or "").strip()
    dew_point = (source.get("dew_point_2m") or "").strip()
    if temperature and dew_point:
        row["dew_point_depression_c"] = f"{float(temperature) - float(dew_point):.2f}"
    stats, hours = window_stats(series, hours_sorted, nearest)
    row.update(stats)
    row["window_hours"] = str(hours)
    return row


def read_photos(config: dict, sources: list[str] | None) -> list[dict]:
    """Every photo with a usable position and time, from the configured tables."""
    bbox = config.get("nepal_bbox")
    photos: list[dict] = []
    for name, spec in config["point_sources"].items():
        if sources and name not in sources:
            continue
        path = Path(spec["path"])
        if not path.exists():
            print(f"  {name}: {path} not present yet - skipped")
            continue
        kept = total = 0
        with path.open(encoding="utf-8") as f:
            for record in csv.DictReader(f):
                total += 1
                lat_text = (record.get("latitude") or "").strip()
                lon_text = (record.get("longitude") or "").strip()
                stamp = (record.get(spec["time_column"]) or "").strip()
                if not lat_text or not lon_text or not stamp:
                    continue
                try:
                    latitude, longitude = float(lat_text), float(lon_text)
                    taken = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
                except ValueError:
                    continue
                if taken.tzinfo is None:
                    taken = taken.replace(tzinfo=timezone.utc)
                if bbox and not (
                    bbox[0] <= longitude <= bbox[2] and bbox[1] <= latitude <= bbox[3]
                ):
                    continue
                photos.append(
                    {
                        "id": record[spec["id_column"]],
                        "dataset": name,
                        "taken_at_utc": taken.astimezone(timezone.utc),
                        "latitude": latitude,
                        "longitude": longitude,
                    }
                )
                kept += 1
        print(f"  {name}: {kept} of {total} rows have a usable position and time")
    return photos


def run(
    config: dict,
    sources: list[str] | None = None,
    cache_dir: Path = CACHE_DIR,
    out_path: Path = OUT_PATH,
) -> int:
    print("Joining photos to the weather cache")
    cache, variables = load_cache(cache_dir)
    cached_hours = sum(len(series) for series in cache.values())
    print(f"  cache: {len(cache)} cells, {cached_hours} hourly rows, {len(variables)} variables")
    photos = read_photos(config, sources)
    if not photos:
        print("No photos to match.")
        return 1

    resolution = float(config["grid_resolution_deg"])
    hour_index = index_cells(cache)
    rows = [match_photo(photo, cache, hour_index, variables, resolution) for photo in photos]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    columns = PROVENANCE_COLUMNS + variables + DERIVED_COLUMNS
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    # Summary, per dataset, because the two have different stories.
    print(f"\nWrote {out_path} ({len(rows)} rows, {len(columns)} columns).")
    by_dataset: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_dataset[row["dataset"]].append(row)
    for dataset, group in sorted(by_dataset.items()):
        matched = [r for r in group if not r["no_weather_reason"]]
        print(f"\n  {dataset}: {len(matched)}/{len(group)} photos have weather")
        if matched:
            gaps = [float(r["weather_time_gap_min"]) for r in matched]
            distances = [
                float(r["weather_cell_distance_km"]) for r in matched if r["weather_cell_distance_km"]
            ]
            short = [r for r in matched if int(r["window_hours"] or 0) < 20]
            print(f"    time gap to the hour used: max {max(gaps):.1f} min")
            if distances:
                print(
                    f"    distance to the grid point: mean {sum(distances) / len(distances):.2f} km,"
                    f" max {max(distances):.2f} km"
                )
            rh = [float(r["relative_humidity_2m"]) for r in matched if r.get("relative_humidity_2m")]
            if rh:
                high = sum(1 for v in rh if v >= 80)
                print(
                    f"    relative humidity: median {sorted(rh)[len(rh) // 2]:.0f}%,"
                    f" {high} photos at or above 80% (the haze confound)"
                )
            if short:
                print(f"    {len(short)} photos have a short 24 h window (<20 cached hours)")
        reasons: dict[str, int] = defaultdict(int)
        for row in group:
            if row["no_weather_reason"]:
                reasons[row["no_weather_reason"]] += 1
        for reason, count in sorted(reasons.items(), key=lambda kv: -kv[1]):
            print(f"    no weather: {count} - {reason}")
    print("\nReanalysis, not measurement: label it as such wherever it is reported.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    parser.add_argument("--source", action="append", default=None)
    args = parser.parse_args()
    return run(load_config(args.config), args.source, args.cache_dir, args.out)


if __name__ == "__main__":
    sys.exit(main())
