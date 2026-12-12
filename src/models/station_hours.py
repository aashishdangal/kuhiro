"""Build the weather->PM2.5 table from STATION HOURS, with no photo involved (D64).

Why this exists
---------------
A weather-only model learns a mapping from weather to PM2.5. It never looks at an image,
so it does not need one. D62 trained it on the 471 photo-matched label groups, which was
a mistake: the project already holds 584,451 OpenAQ station-hours, 136,488 of them in
winter. Training on the photo-matched subset made the baseline far weaker than a
weather-only model can be, so **the bar the photo model must clear was set too low**, and
D62's "weather fails in winter" finding was partly an artefact of ten winter rows.

What limits it
--------------
The weather cache was fetched for PHOTO locations (0.05 deg cells around Mapillary and
Imadol), not for every station in Nepal. A station outside those cells has no weather and
is skipped rather than served from a distant cell - the same rule photos get. How many
station-hours survive that is reported, never assumed.
"""

from __future__ import annotations

import bisect
import csv
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from src.label.fetch_weather import CACHE_DIR, cell_of
from src.label.match_weather import load_cache, index_cells, window_stats
from src.models.dataset import WEATHER_FEATURES

MAX_CELL_KM = 5.0        # same ceiling photos get; beyond it the weather is another place
MAX_HOUR_GAP_MIN = 60.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    d_lat, d_lon = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = (math.sin(d_lat / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(d_lon / 2) ** 2)
    return 2 * radius * math.asin(math.sqrt(a))


def _float(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def build(stations_path: Path = Path("data/interim/stations.csv"),
          hourly_path: Path = Path("data/interim/aq_hourly.csv"),
          cache_dir: Path = CACHE_DIR,
          excluded_ids: set[str] | None = None,
          resolution: float = 0.05) -> tuple[list[dict], Counter]:
    """One row per (station, hour) that has both a PM2.5 reading and cached weather."""
    excluded_ids = excluded_ids or set()
    cache, _variables = load_cache(cache_dir)
    hours_by_cell = index_cells(cache)
    cells = list(hours_by_cell)

    stations: dict[str, dict] = {}
    with stations_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lat, lon = _float(row.get("latitude")), _float(row.get("longitude"))
            if lat is None or lon is None or row["station_id"] in excluded_ids:
                continue
            # Each station is pinned to its own cell once, not per hour.
            cell = cell_of(lat, lon, resolution)
            if cell not in hours_by_cell:
                cell = min(cells, key=lambda c: haversine_km(lat, lon, c[0], c[1]),
                           default=None)
            if cell is None:
                continue
            km = haversine_km(lat, lon, cell[0], cell[1])
            if km > MAX_CELL_KM:
                continue       # no nearby cached weather: skipped, never served from afar
            stations[row["station_id"]] = {
                "lat": lat, "lon": lon, "cell": cell, "cell_km": km,
                "name": row.get("name", ""), "station_type": row.get("station_type", "lowcost"),
            }

    counts = Counter()
    rows: list[dict] = []
    with hourly_path.open(newline="", encoding="utf-8") as f:
        for record in csv.DictReader(f):
            counts["station_hours"] += 1
            station = stations.get(record["station_id"])
            if station is None:
                counts["no_cached_weather_cell"] += 1
                continue
            pm25 = _float(record.get("pm25"))
            if pm25 is None or pm25 <= 0:
                counts["implausible_or_missing_pm25"] += 1
                continue
            hour = datetime.fromisoformat(record["hour_utc"].replace("Z", "+00:00"))
            if hour.tzinfo is None:
                hour = hour.replace(tzinfo=timezone.utc)

            sorted_hours = hours_by_cell[station["cell"]]
            position = bisect.bisect_left(sorted_hours, hour)
            best = None
            for candidate in sorted_hours[max(0, position - 1):position + 1]:
                gap = abs((candidate - hour).total_seconds()) / 60.0
                if best is None or gap < best[1]:
                    best = (candidate, gap)
            if best is None or best[1] > MAX_HOUR_GAP_MIN:
                counts["no_weather_for_that_hour"] += 1
                continue

            weather = cache[station["cell"]][best[0]]
            values: dict[str, float] = {}
            missing = False
            for name in WEATHER_FEATURES:
                if name in ("wind_speed_mean_24h_kmh", "temp_range_24h_c",
                            "precip_sum_24h_mm", "dew_point_depression_c"):
                    continue
                number = _float(weather.get(name))
                if number is None:
                    missing = True
                    break
                values[name] = number
            if missing:
                counts["incomplete_weather_row"] += 1
                continue

            stats, _hours = window_stats(cache[station["cell"]], sorted_hours, best[0])
            for name in ("wind_speed_mean_24h_kmh", "temp_range_24h_c", "precip_sum_24h_mm"):
                number = _float(stats.get(name))
                if number is None:
                    missing = True
                    break
                values[name] = number
            if missing:
                counts["incomplete_24h_window"] += 1
                continue
            values["dew_point_depression_c"] = (values["temperature_2m"]
                                                - values["dew_point_2m"])

            # Local date and hour, Nepal being UTC+05:45 - the 45 minutes matter.
            local = hour.timestamp() + 5 * 3600 + 45 * 60
            local_dt = datetime.fromtimestamp(local, tz=timezone.utc)
            month, local_hour = local_dt.month, local_dt.hour
            row = {
                "station_id": record["station_id"],
                "local_date": local_dt.strftime("%Y-%m-%d"),
                "month": month, "hour": local_hour,
                "pm25": pm25, "log_pm25": math.log1p(pm25),
                "month_sin": math.sin(2 * math.pi * month / 12),
                "month_cos": math.cos(2 * math.pi * month / 12),
                "hour_sin": math.sin(2 * math.pi * local_hour / 24),
                "hour_cos": math.cos(2 * math.pi * local_hour / 24),
                **values,
            }
            rows.append(row)
            counts["usable"] += 1
    counts["stations_with_weather"] = len(stations)
    return rows, counts


if __name__ == "__main__":
    rows, counts = build()
    print("station-hour table:")
    for key, value in counts.most_common():
        print(f"   {key:28} {value:>9,}")
    if rows:
        winter = sum(1 for r in rows if r["month"] in (12, 1, 2))
        print(f"\n   winter rows                  {winter:>9,}")
        print(f"   distinct days                {len({r['local_date'] for r in rows}):>9,}")
        print(f"   distinct stations            {len({r['station_id'] for r in rows}):>9,}")
