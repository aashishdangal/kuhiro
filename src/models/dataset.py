"""Build the modelling table: one row per independent label group.

Why one row per label group, not per photo
------------------------------------------
Thirty frames from one drive-hour share a single PM2.5 reading. Training on photos would
count that hour thirty times, inflate the sample size, and - because the frames are
near-duplicates - leak between train and test. `label_group` = sequence + hour is the
project's unit of observation (CLAUDE.md), so it is the unit of a row here.

Why tier W is excluded by default
---------------------------------
Tier W is a DAILY mean (D46). Predicting an hourly value from a label that is already a
24-hour average measures something else, and D61 showed tier W holds almost no bad air
(1 group >=100 ug/m3) because averaging destroys the peak. D53 forbids pooling tiers, so
the sub-daily subset is the honest training set and the tier is reported, never averaged
over.
"""

from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

from src.models.feature_policy import check_features

CANDIDATES = Path("data/processed/coverage_candidates.csv")
WEATHER = Path("data/processed/weather.csv")

SUB_DAILY_TIERS = ("A", "B", "C", "L")
TIER_BEST = {"A": 0, "B": 1, "C": 2, "L": 3, "W": 4}

# Weather features only. No photo, no station identity, no PM2.5-derived column: this is
# the baseline the image model has to beat, so it must not see anything the image would.
WEATHER_FEATURES = [
    "relative_humidity_2m", "dew_point_2m", "temperature_2m", "apparent_temperature",
    "precipitation", "surface_pressure", "pressure_msl",
    "cloud_cover", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high",
    "wind_speed_10m", "wind_direction_10m", "wind_gusts_10m",
    "shortwave_radiation", "direct_radiation", "diffuse_radiation",
    "vapour_pressure_deficit", "dew_point_depression_c",
    "wind_speed_mean_24h_kmh", "temp_range_24h_c", "precip_sum_24h_mm",
]
# Time of year and time of day as cyclic pairs, so December sits next to January rather
# than eleven months away. The month x hour mean baseline gets the same information, so
# any gap between the two models is the weather, not the calendar.
TIME_FEATURES = ["month_sin", "month_cos", "hour_sin", "hour_cos"]
FEATURES = WEATHER_FEATURES + TIME_FEATURES
check_features(FEATURES)  # D76: no source, place or day identity as input


def _float(value: str | None) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def load_weather() -> dict[str, dict[str, str]]:
    with WEATHER.open(newline="", encoding="utf-8") as f:
        return {row["photo_id"]: row for row in csv.DictReader(f)}


def build(tiers: tuple[str, ...] = SUB_DAILY_TIERS) -> list[dict]:
    """One row per label group, weather joined, restricted to the given tiers."""
    weather = load_weather()
    with CANDIDATES.open(newline="", encoding="utf-8") as f:
        photos = list(csv.DictReader(f))

    by_group: dict[str, list[dict]] = defaultdict(list)
    for photo in photos:
        by_group[photo["label_group"]].append(photo)

    rows: list[dict] = []
    for group, members in sorted(by_group.items()):
        # The group's tier is the best any of its photos earned: the label you would use.
        best = min(members, key=lambda r: TIER_BEST.get(r["label_tier"], 9))
        if best["label_tier"] not in tiers:
            continue
        pm25 = _float(best["pm25"])
        if pm25 is None or pm25 <= 0:
            continue

        # Weather is per photo and a drive-hour spans a few km, so a group's weather is the
        # mean over its photos that have any. Averaging the INPUTS is fine; averaging the
        # LABEL is the thing tier W already does wrong.
        values: dict[str, list[float]] = defaultdict(list)
        for member in members:
            cell = weather.get(member["image_id"])
            if not cell or cell.get("no_weather_reason"):
                continue
            for name in WEATHER_FEATURES:
                number = _float(cell.get(name, ""))
                if number is not None:
                    values[name].append(number)
        if len(values) < len(WEATHER_FEATURES):
            continue  # an incomplete row is dropped, never imputed

        month, hour = int(best["local_date"][5:7]), int(best["local_hour"])
        row = {
            "label_group": group,
            "local_date": best["local_date"],
            "month": month,
            "hour": hour,
            "pm25": pm25,
            "log_pm25": math.log1p(pm25),
            "tier": best["label_tier"],
            "city": best["city"] or "(unnamed)",
            "season": best["season"],
            "station": best["nearest_station"],
            "station_km": _float(best["nearest_km"]) or 0.0,
            "n_photos": len(members),
            "month_sin": math.sin(2 * math.pi * month / 12),
            "month_cos": math.cos(2 * math.pi * month / 12),
            "hour_sin": math.sin(2 * math.pi * hour / 24),
            "hour_cos": math.cos(2 * math.pi * hour / 24),
        }
        for name in WEATHER_FEATURES:
            row[name] = statistics.fmean(values[name])
        rows.append(row)
    return rows


def humidity_bucket(rh: float) -> str:
    if rh < 60:
        return "<60"
    if rh < 80:
        return "60-80"
    if rh < 90:
        return "80-90"
    return ">90"


def distance_bin(km: float) -> str:
    return "<2km" if km < 2 else ("2-3km" if km < 3 else "3-5km")
