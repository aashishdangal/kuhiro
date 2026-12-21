"""Apply the inclusion rules, thin, match to stations, and report coverage.

Implements docs/data_collection.md section 6, plus the parts of 7.1-7.5 that can be
decided from metadata alone. **This runs before any image is downloaded**, and
its report is what the download decision rests on (plan 12.2 rule 1).

What it can decide now:          What it cannot (needs the image):
  7.1.1 night / twilight           7.1.4 broken / blurry image
  7.1.2 panoramas                  7.1.5 rain behind glass (needs mount tag)
  7.1.3 no usable label            depth_bin, sky_fraction, obstruction
  7.2   thinning                   mount, glass_condition, dashboard_visible

Outputs:
    data/processed/coverage_candidates.csv  surviving photos, with labels
    data/coverage_report.txt                the report to read before downloading

Usage:
    python -m src.ingest.coverage --config configs/collect_nepal.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from src.geo import haversine_km, in_bbox
from src.solar import solar_elevation_deg

META_PATH = Path("data/interim/mapillary_meta.csv")
STATIONS_PATH = Path("data/interim/stations.csv")
HOURLY_PATH = Path("data/interim/aq_hourly.csv")
CANDIDATES_PATH = Path("data/processed/coverage_candidates.csv")
REPORT_PATH = Path("data/coverage_report.txt")
DEFAULT_CONFIG = Path("configs/collect_nepal.yaml")

# Nepal is UTC+05:45 and has never used daylight saving. A fixed offset is
# therefore exact, and avoids depending on the system timezone database.
from src.nepal_time import NEPAL_OFFSET  # noqa: E402  (the one definition)

CANDIDATE_COLUMNS = [
    "image_id", "sequence", "captured_at_utc", "local_date", "local_hour",
    "latitude", "longitude", "geometry_source", "sun_elevation_deg",
    "label_group", "pm25", "us_aqi", "aqi_category", "label_tier",
    # which of the four sources won, and at what time resolution (D60)
    "label_source", "label_resolution",
    "nearest_station", "nearest_station_type", "nearest_km", "hour_gap",
    "n_stations_in_range", "station_spread",
    "city", "region", "in_kathmandu_valley", "season", "make", "model",
]

# US EPA PM2.5 breakpoints. NOTE (log.md D18, D22): Nepal's official method must be
# checked before this is treated as the project's AQI. Used here only so the report
# can show a category breakdown.
EPA_BREAKPOINTS = [
    (0.0, 9.0, 0, 50, "Good"),
    (9.1, 35.4, 51, 100, "Moderate"),
    (35.5, 55.4, 101, 150, "Unhealthy for Sensitive Groups"),
    (55.5, 125.4, 151, 200, "Unhealthy"),
    (125.5, 225.4, 201, 300, "Very Unhealthy"),
    (225.5, 1000.0, 301, 500, "Hazardous"),
]


# --------------------------------------------------------------------------
# Pure helpers
# --------------------------------------------------------------------------

def parse_utc(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp.replace("Z", "+00:00"))


def local_parts(moment: datetime) -> tuple[str, int]:
    """Local calendar date and hour in Nepal time (UTC+05:45).

    The split is by local date (plan 6.5), so a photo at 19:00 UTC belongs to
    the *next* Nepali day. Getting this wrong by 45 minutes is the classic bug.
    """
    local = moment.astimezone(timezone.utc) + NEPAL_OFFSET
    return local.strftime("%Y-%m-%d"), local.hour


def season_for(local_date: str) -> str:
    """Season from the local month (plan 7.3)."""
    month = int(local_date[5:7])
    if month in (12, 1, 2):
        return "winter"
    if month in (3, 4, 5):
        return "pre-monsoon"
    if month in (6, 7, 8, 9):
        return "monsoon"
    return "post-monsoon"


def us_aqi(pm25: float) -> tuple[int, str]:
    """US EPA PM2.5 sub-index and category (plan 7.4). See the note above."""
    value = round(pm25, 1)
    for low, high, aqi_low, aqi_high, category in EPA_BREAKPOINTS:
        if low <= value <= high:
            index = aqi_low + (aqi_high - aqi_low) * (value - low) / (high - low)
            return round(index), category
    return 500, "Hazardous"


def hour_key(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:00:00Z")


def neighbouring_hours(moment: datetime) -> list[tuple[str, int]]:
    """The photo's own clock hour first, then +-1 h (plan 7.5 tiers)."""
    base = moment.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
    return [
        (hour_key(base), 0),
        (hour_key(base - timedelta(hours=1)), -1),
        (hour_key(base + timedelta(hours=1)), 1),
    ]


def tier_for(distance_km: float, hour_gap: int, station_type: str) -> str | None:
    """Label tier from distance, hour gap and station type (plan 7.5, log.md D23)."""
    if station_type == "official":
        if distance_km <= 2.0 and hour_gap == 0:
            return "A"
        if distance_km <= 5.0 and hour_gap == 0:
            return "B"
        if distance_km <= 5.0:
            return "C"
        return None
    return "L" if distance_km <= 5.0 else None


def thin_by_distance(photos: list[dict], min_spacing_m: float) -> list[dict]:
    """Keep one photo per `min_spacing_m` along a sequence (plan 7.2).

    Photos must already be in capture order. A dashcam records every 2-3 m, so
    without this a single drive contributes hundreds of near-identical frames
    that all share one label.
    """
    kept: list[dict] = []
    last: tuple[float, float] | None = None
    for photo in photos:
        here = (float(photo["latitude"]), float(photo["longitude"]))
        if last is None or haversine_km(last[0], last[1], here[0], here[1]) * 1000.0 >= min_spacing_m:
            kept.append(photo)
            last = here
    return kept


def cap_evenly(photos: list[dict], cap: int) -> list[dict]:
    """Keep at most `cap` photos, spread evenly across the list (plan 7.2)."""
    if cap <= 0 or len(photos) <= cap:
        return photos
    step = len(photos) / cap
    return [photos[int(i * step)] for i in range(cap)]


def percentile(values: list[float], fraction: float) -> float:
    """Simple nearest-rank percentile; enough for a coverage report."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[index]


def strategy_for(n_groups: int, train_threshold: int, finetune_threshold: int) -> str:
    """The plan's section 6 decision rule, counted in label groups."""
    if n_groups > train_threshold:
        return ("TRAIN MOSTLY ON MAPILLARY "
                f"({n_groups} independent labels > {train_threshold})")
    if n_groups >= finetune_threshold:
        return ("PRETRAIN ON FOREIGN DATA, FINE-TUNE ON MAPILLARY "
                f"({n_groups} independent labels)")
    return ("USE MAPILLARY AS A TEST SET ONLY, and discuss how to get more Nepali data "
            f"({n_groups} independent labels < {finetune_threshold})")


# --------------------------------------------------------------------------
# Matching
# --------------------------------------------------------------------------

def index_readings(hourly: list[dict[str, str]]) -> dict[tuple[str, str], float]:
    """{(station_id, hour_utc): pm25}."""
    out: dict[tuple[str, str], float] = {}
    for row in hourly:
        try:
            out[(row["station_id"], row["hour_utc"])] = float(row["pm25"])
        except (KeyError, ValueError):
            continue
    return out


def usable_stations(stations: list[dict[str, str]]) -> list[dict]:
    """Stations with coordinates, as floats."""
    out: list[dict] = []
    for station in stations:
        try:
            out.append({
                **station,
                "lat": float(station["latitude"]),
                "lon": float(station["longitude"]),
            })
        except (KeyError, ValueError):
            continue
    return out


def match_photo(photo: dict, stations: list[dict], readings: dict,
                radius_km: float) -> dict[str, str]:
    """Label one photo from the nearest station that has a reading (plan 7.4).

    An official station is preferred over a nearer low-cost one, which is the
    plan's rule: official first, low-cost only if no official has data. The
    nearest low-cost reading is recorded alongside either way, so the two can
    be compared later.
    """
    moment = parse_utc(photo["captured_at_utc"])
    hours = neighbouring_hours(moment)

    in_range: list[tuple[float, dict, int, float]] = []    # (km, station, gap, pm25)
    for station in stations:
        distance = haversine_km(
            float(photo["latitude"]), float(photo["longitude"]), station["lat"], station["lon"])
        if distance > radius_km:
            continue
        for hour, gap in hours:                 # own hour first, so gap 0 wins
            value = readings.get((station["station_id"], hour))
            if value is not None:
                in_range.append((distance, station, gap, value))
                break

    if not in_range:
        return {}

    in_range.sort(key=lambda item: (item[0], abs(item[2])))
    official = [item for item in in_range if item[1].get("station_type") == "official"]
    distance, station, gap, pm25 = (official or in_range)[0]
    tier = tier_for(distance, gap, station.get("station_type", "lowcost"))
    if tier is None:
        return {}

    values = [item[3] for item in in_range]
    spread = (statistics.pstdev(values) / statistics.fmean(values)
              if len(values) > 1 and statistics.fmean(values) else 0.0)
    index, category = us_aqi(pm25)
    return {
        "pm25": f"{pm25:.2f}",
        "us_aqi": str(index),
        "aqi_category": category,
        "label_tier": tier,
        "nearest_station": station.get("name") or station["station_id"],
        "nearest_station_type": station.get("station_type", "lowcost"),
        "nearest_km": f"{distance:.2f}",
        "hour_gap": str(gap),
        "n_stations_in_range": str(len(in_range)),
        "station_spread": f"{spread:.3f}",
    }


def match_photo_all_sources(
    photo: dict, adapters: dict, label_config: dict,
    excluded: tuple[set[str], set[str]] | None = None,
    settings_by_source: dict[str, dict] | None = None,
) -> dict[str, str]:
    """Label one photo from ALL FOUR PM2.5 sources, best offer wins (D60).

    Why this exists, and why it replaced the OpenAQ-only default
    ------------------------------------------------------------
    `match_photo` above reads one source: `data/interim/aq_hourly.csv`, which is OpenAQ.
    So every coverage figure this project has ever quoted - 481 label groups, 4 cities,
    7 winter groups - was OpenAQ-only, while `src/label/match_all.py` has labelled against
    four sources since D52. **The report that authorises the image download was describing
    a smaller dataset than the labeller can actually produce**, which is the wrong
    direction for a gate to be wrong in.

    Measured difference on the real data (D60): 481 -> 494 label groups, tier A 72 -> 89,
    **Pokhara 1 -> 10**, winter 7 -> 10, and the share of groups depending on the one
    station that failed validation drops from 58% to 52%. The gain is almost entirely
    `doenv_realtime`: official, 10-minute, native ug/m3, 2018-12-31 to 2020-05-09.

    It delegates ranking to `match_all.rank_candidates`, so coverage and labelling cannot
    disagree about what a label is worth. It also means coverage now respects
    `excluded_stations`, which it never did before - the brick-kiln monitors (D51) and
    Sundarighat (D58) were silently labelling photos in this report.
    """
    from src.label.match_all import excluded_sets, rank_candidates

    moment = parse_utc(photo["captured_at_utc"])
    latitude, longitude = float(photo["latitude"]), float(photo["longitude"])
    # Both of these are constant across photos, so they are computed once by the caller.
    # Recomputing them per photo cost 144,211 redundant config walks on the real data.
    excluded_ids, excluded_names = excluded or excluded_sets(label_config)
    settings_by_source = settings_by_source or {
        name: (label_config.get("sources") or {}).get(name) or {} for name in adapters
    }

    candidates = []
    for name, adapter in adapters.items():
        settings = settings_by_source[name]
        candidates += adapter.candidates(
            latitude, longitude, moment, settings, excluded_ids, excluded_names,
        )
    ranked, _dropped = rank_candidates(candidates, label_config)
    if not ranked:
        return {}

    best, tier = ranked[0]
    # Spread across every offer in range, the same quantity the old matcher reported:
    # a coefficient of variation, so it is comparable between clean and filthy hours.
    values = [candidate.pm25_ugm3 for candidate, _ in ranked]
    spread = (statistics.pstdev(values) / statistics.fmean(values)
              if len(values) > 1 and statistics.fmean(values) else 0.0)
    index, category = us_aqi(best.pm25_ugm3)
    return {
        "pm25": f"{best.pm25_ugm3:.2f}",
        "us_aqi": str(index),
        "aqi_category": category,
        "label_tier": tier,
        "label_source": best.source,
        "label_resolution": best.resolution,
        "nearest_station": best.station_name or best.station_id,
        "nearest_station_type": best.station_type,
        "nearest_km": f"{best.distance_km:.2f}",
        # Kept for the report's own sections. A daily mean has no hour gap, so it reports
        # an empty string rather than a 0 that would read as a perfect match.
        "hour_gap": "" if best.time_gap_min is None else str(int(round(best.abs_gap_min / 60))),
        "n_stations_in_range": str(len(ranked)),
        "station_spread": f"{spread:.3f}",
    }


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------

def build(config: dict, meta_path: Path, stations_path: Path, hourly_path: Path,
          adapters: dict | None = None, label_config: dict | None = None,
          ) -> tuple[list[dict], Counter]:
    """Run the metadata-only pipeline. Returns (surviving photos, step counts).

    With `adapters` and `label_config` it labels from all four sources via
    `match_photo_all_sources`; without them it keeps the original OpenAQ-only behaviour,
    which `--openaq-only` exposes so the old report can still be reproduced.
    """
    valley = tuple(config["area"]["kathmandu_valley_bbox"])
    radius_km = config["stations"]["radius_km"]
    min_sun = config["exclusions"]["min_sun_elevation_deg"]

    with meta_path.open(newline="", encoding="utf-8") as f:
        photos = list(csv.DictReader(f))
    with stations_path.open(newline="", encoding="utf-8") as f:
        stations = usable_stations(list(csv.DictReader(f)))
    with hourly_path.open(newline="", encoding="utf-8") as f:
        readings = index_readings(list(csv.DictReader(f)))

    counts = Counter({"fetched": len(photos)})

    # 7.1.2 panoramas
    if config["exclusions"]["drop_panoramas"]:
        photos = [p for p in photos if p["is_pano"] != "true"]
    counts["after_panoramas"] = len(photos)

    if adapters is not None and label_config is not None:
        from src.label.match_all import excluded_sets as _excluded_sets
        shared_excluded = _excluded_sets(label_config)
        shared_settings = {
            name: (label_config.get("sources") or {}).get(name) or {} for name in adapters
        }
    else:
        shared_excluded = shared_settings = None

    # City and region come from the station tables, and with four sources the winning
    # station may be a DoENV one that is NOT in stations.csv - Pulchowk, GBS Pokhara,
    # Ratnapark. Looking it up in stations.csv alone left `city` blank for exactly those,
    # which would have emptied the per-city table that leave-one-city-out depends on.
    places: dict[str, dict] = {}
    for table in (stations_path, Path("data/interim/doenv_stations.csv")):
        if not table.exists():
            continue
        with table.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                for key in (row.get("name"), row.get("station_id")):
                    if key:
                        places.setdefault(key, row)

    # 7.1.1 night and twilight

    survivors = []
    for photo in photos:
        elevation = solar_elevation_deg(
            parse_utc(photo["captured_at_utc"]),
            float(photo["latitude"]), float(photo["longitude"]))
        if elevation >= min_sun:
            photo["sun_elevation_deg"] = f"{elevation:.1f}"
            survivors.append(photo)
    photos = survivors
    counts["after_daylight"] = len(photos)

    # 7.1.3 no usable label
    labelled = []
    for photo in photos:
        if adapters is not None and label_config is not None:
            label = match_photo_all_sources(
                photo, adapters, label_config, shared_excluded, shared_settings,
            )
        else:
            label = match_photo(photo, stations, readings, radius_km)
        if not label:
            continue
        local_date, local_hour = local_parts(parse_utc(photo["captured_at_utc"]))
        photo.update(label)
        photo.update({
            "local_date": local_date,
            "local_hour": str(local_hour),
            "season": season_for(local_date),
            "label_group": f"{photo['sequence']}_{hour_key(parse_utc(photo['captured_at_utc']))}",
            "in_kathmandu_valley": str(in_bbox(
                float(photo["latitude"]), float(photo["longitude"]), valley)).lower(),
        })
        matched = places.get(photo["nearest_station"], {})
        photo["city"] = matched.get("city", "")
        photo["region"] = matched.get("region", "")
        labelled.append(photo)
        if adapters is not None and len(labelled) % 5000 == 0:
            print(f"    ... {len(labelled):,} labelled of {len(photos):,} daylight photos")
    photos = labelled
    counts["after_label"] = len(photos)

    # 7.2 thinning: spacing along the sequence, then a cap per label group
    by_sequence: dict[str, list[dict]] = defaultdict(list)
    for photo in photos:
        by_sequence[photo["sequence"]].append(photo)
    thinned: list[dict] = []
    for sequence, group in by_sequence.items():
        group.sort(key=lambda p: p["captured_at_utc"])
        thinned.extend(thin_by_distance(group, config["thinning"]["min_spacing_m"]))
    counts["after_spacing"] = len(thinned)

    by_group: dict[str, list[dict]] = defaultdict(list)
    for photo in thinned:
        by_group[photo["label_group"]].append(photo)
    final: list[dict] = []
    for label_group, group in by_group.items():
        group.sort(key=lambda p: p["captured_at_utc"])
        final.extend(cap_evenly(group, config["thinning"]["max_per_label_group"]))
    final.sort(key=lambda p: p["captured_at_utc"])
    counts["after_group_cap"] = len(final)
    return final, counts


# --------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------

def _groups(photos: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for photo in photos:
        out[photo["label_group"]].append(photo)
    return out


def _table(title: str, rows: list[tuple[str, ...]], headers: tuple[str, ...]) -> list[str]:
    widths = [max(len(str(r[i])) for r in [headers, *rows]) for i in range(len(headers))]
    line = "  ".join("-" * w for w in widths)
    out = [title, line, "  ".join(str(h).ljust(w) for h, w in zip(headers, widths)), line]
    out += ["  ".join(str(c).ljust(w) for c, w in zip(row, widths)) for row in rows]
    return out + [line, ""]


def group_pm25(members: list[dict]) -> tuple[float, float]:
    """The one PM2.5 value for an independent label, and its internal spread.

    A `label_group` is one sequence in one hour, and plan 6.6 treats it as a
    single observation. But the nearest station is chosen **per photo**, so a
    moving sequence can cross between two stations' catchments inside that
    hour and the group ends up holding two or three different values. 19 of
    481 groups do (log.md D43).

    Taking `members[0]` - whichever frame happened to sort first - made the
    headline bias count depend on an arbitrary choice: 23 by first photo, 22
    by last, 24 by group mean. The median is used instead because it is
    well defined, order-independent, and unmoved by one odd frame. The spread
    is returned alongside so the ambiguity is reported rather than hidden.
    """
    values = sorted(float(m["pm25"]) for m in members)
    return statistics.median(values), values[-1] - values[0]


def report(photos: list[dict], counts: Counter, config: dict,
           stations: list[dict]) -> str:
    """Build the coverage report (plan 6)."""
    settings = config["report"]
    lines: list[str] = []
    add = lines.append

    add("=" * 78)
    add("MAPILLARY + STATION PM2.5 COVERAGE REPORT")
    add(f"generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC")
    add("plan: docs/data_collection.md 6   decisions: log.md D22, D23")
    add("=" * 78)
    add("")
    add("NO IMAGES HAVE BEEN DOWNLOADED. Read this first (plan 12.2 rule 1).")
    add("")

    # ---- filter funnel
    add("1. PHOTOS AFTER EACH FILTER")
    add("-" * 78)
    order = [
        ("fetched", "metadata fetched"),
        ("after_panoramas", "minus 360 panoramas (7.1.2)"),
        ("after_daylight", f"minus sun below {config['exclusions']['min_sun_elevation_deg']} deg (7.1.1)"),
        ("after_label", "minus no station label (7.1.3)"),
        ("after_spacing", f"minus closer than {config['thinning']['min_spacing_m']} m in sequence (7.2)"),
        ("after_group_cap", f"minus over {config['thinning']['max_per_label_group']} per label group (7.2)"),
    ]
    previous = None
    for key, label in order:
        value = counts.get(key, 0)
        change = "" if previous is None else f"  ({value - previous:+d})"
        add(f"  {label:<58} {value:>8}{change}")
        previous = value
    add("")

    groups = _groups(photos)
    n_groups = len(groups)
    days = {p["local_date"] for p in photos}
    sequences = {p["sequence"] for p in photos if p["sequence"]}

    add("2. INDEPENDENT LABELS  (label_group = sequence + hour)")
    add("-" * 78)
    add("  This, not the photo count, is the sample size (plan 6.6).")
    add(f"  photos surviving          {len(photos):>8}")
    add(f"  INDEPENDENT LABELS        {n_groups:>8}")
    add(f"  distinct local dates      {len(days):>8}")
    add(f"  distinct sequences        {len(sequences):>8}")
    if n_groups:
        add(f"  photos per label (mean)   {len(photos) / n_groups:>8.1f}")
    add("")

    # ---- per city and region
    def breakdown(field: str) -> list[tuple[str, ...]]:
        by: dict[str, set[str]] = defaultdict(set)
        photos_by: Counter = Counter()
        for photo in photos:
            by[photo.get(field) or "(unknown)"].add(photo["label_group"])
            photos_by[photo.get(field) or "(unknown)"] += 1
        return [(name, str(len(ids)), str(photos_by[name]))
                for name, ids in sorted(by.items(), key=lambda kv: -len(kv[1]))]

    lines.extend(_table("3. INDEPENDENT LABELS BY CITY", breakdown("city"),
                        ("city", "labels", "photos")))
    lines.extend(_table("4. INDEPENDENT LABELS BY REGION", breakdown("region"),
                        ("region", "labels", "photos")))

    valley_groups = {p["label_group"] for p in photos if p["in_kathmandu_valley"] == "true"}
    add("5. KATHMANDU VALLEY SUBSET")
    add("-" * 78)
    add(f"  independent labels in the valley   {len(valley_groups):>8}"
        f"   ({100 * len(valley_groups) / n_groups:.0f}% of all)" if n_groups else "  none")
    add("")

    # ---- season balance
    lines.extend(_table("6. LABELS BY SEASON  (winter high-PM and monsoon low-PM both needed)",
                        breakdown("season"), ("season", "labels", "photos")))
    by_month: dict[str, set[str]] = defaultdict(set)
    for photo in photos:
        by_month[photo["local_date"][:7]].add(photo["label_group"])
    lines.extend(_table("7. LABELS BY MONTH",
                        [(m, str(len(g))) for m, g in sorted(by_month.items())],
                        ("month", "labels")))
    by_year: dict[str, set[str]] = defaultdict(set)
    for photo in photos:
        by_year[photo["local_date"][:4]].add(photo["label_group"])
    lines.extend(_table("8. LABELS BY YEAR",
                        [(y, str(len(g))) for y, g in sorted(by_year.items())],
                        ("year", "labels")))

    # ---- tiers
    #
    # ONE TIER PER LABEL GROUP. Photos in one sequence-hour are matched individually, so a
    # group can contain two tiers - the car moved, a different station became nearest. The
    # first four-source run counted group-tier pairs and reported 933 tiers for 874 groups,
    # inflating the sample size by 59. A group is one observation sharing one label
    # (CLAUDE.md), so it is counted once, at the BEST tier any of its photos earned, which
    # is the label you would actually use.
    TIER_BEST = {"A": 0, "B": 1, "C": 2, "L": 3, "W": 4}
    best_tier: dict[str, str] = {}
    for photo in photos:
        group, tier = photo["label_group"], photo["label_tier"]
        current = best_tier.get(group)
        if current is None or TIER_BEST.get(tier, 9) < TIER_BEST.get(current, 9):
            best_tier[group] = tier
    by_tier: dict[str, set[str]] = defaultdict(set)
    for group, tier in best_tier.items():
        by_tier[tier].add(group)
    # Tier order, A best. W (a DAILY mean, D46) must appear: with four sources it is the
    # largest single tier, and the first four-source run hid 380 of 874 labels by listing
    # only A-L. Any unexpected letter is appended rather than dropped, so a new tier can
    # never go missing from the report that gates the download.
    tier_order = [t for t in ("A", "B", "C", "L", "W") if t in by_tier]
    tier_order += [t for t in sorted(by_tier) if t not in tier_order]
    lines.extend(_table("9. LABELS BY QUALITY TIER  (log.md D23, D46)",
                        [(t, str(len(by_tier[t]))) for t in tier_order],
                        ("tier", "labels")))
    sub_daily = sum(len(by_tier[t]) for t in ("A", "B", "C", "L") if t in by_tier)
    daily = sum(len(groups) for tier, groups in by_tier.items() if tier not in ("A", "B", "C", "L"))
    if daily:
        add(f"  Of {sub_daily + daily} labels, {sub_daily} are sub-daily (A-L) and "
            f"{daily} are DAILY means (tier W).")
        add("  Report these separately, never pooled (log.md D53): a daily mean standing in")
        add("  for one hour costs ~15.2 ug/m3, and mostly as bias rather than noise.")
        add("")
    if set(by_tier) <= {"L"} and by_tier:
        add("  WARNING: every label is tier L, so no station was recognised as official.")
        add("  Check `official_providers` in the config against the provider names in")
        add("  data/interim/stations.csv before training on these labels.")
        add("")

    # ---- distances
    distances = [float(p["nearest_km"]) for p in photos]
    add("10. STATION DISTANCE")
    add("-" * 78)
    if distances:
        add(f"  median                 {statistics.median(distances):>8.2f} km")
        add(f"  90th percentile        {percentile(distances, 0.90):>8.2f} km")
        within2 = sum(1 for d in distances if d <= 2.0)
        add(f"  photos within 2 km     {within2:>8}  ({100 * within2 / len(distances):.0f}%)")
    add("")

    # ---- PM2.5 distribution: the clear-day bias check
    add("11. PM2.5 DISTRIBUTION BY REGION  (ug/m3)")
    add("-" * 78)
    add("  THE RISK THIS REPORT EXISTS FOR: people map on pleasant days, so the")
    add("  labels can be truncated at the top of the scale while the stations saw")
    add("  far worse. Compare these against the station history in section 13.")
    add("")
    by_region_values: dict[str, list[float]] = defaultdict(list)
    for label_group, members in groups.items():
        photo = members[0]                    # region is the same for the group
        value, _ = group_pm25(members)
        by_region_values[photo.get("region") or "(unknown)"].append(value)
    rows = []
    for region, values in sorted(by_region_values.items(), key=lambda kv: -len(kv[1])):
        rows.append((
            region, str(len(values)),
            f"{min(values):.1f}", f"{percentile(values, 0.25):.1f}",
            f"{statistics.median(values):.1f}", f"{percentile(values, 0.75):.1f}",
            f"{percentile(values, 0.95):.1f}", f"{max(values):.1f}",
        ))
    lines.extend(_table("", rows,
                        ("region", "labels", "min", "p25", "median", "p75", "p95", "max")))

    all_values = [group_pm25(members)[0] for members in groups.values()]
    spreads = [group_pm25(members)[1] for members in groups.values()]
    split = [sp for sp in spreads if sp > 0]
    if split:
        add("")
        add(f"  {len(split)} of {len(spreads)} labels hold more than one station value,")
        add(f"  because the nearest station is chosen per photo and a sequence can")
        add(f"  cross catchments inside the hour. Median spread {statistics.median(split):.1f},")
        add(f"  worst {max(split):.1f} ug/m3. The label is the median of the group (D43).")
    high = settings["high_pm25_ugm3"]
    n_high = sum(1 for v in all_values if v >= high)
    add("12. CLEAR-DAY BIAS CHECK")
    add("-" * 78)
    add(f"  threshold set in the config BEFORE seeing the data: at least "
        f"{settings['min_high_pm25_groups']} labels at or above {high:.0f} ug/m3")
    add(f"  labels at or above {high:.0f} ug/m3      {n_high:>8}")
    if all_values:
        add(f"  share of labels above it         {100 * n_high / len(all_values):>7.1f}%")
    if n_high < settings["min_high_pm25_groups"]:
        add("")
        add("  >>> FAILED. The dataset cannot support a regression claim across the")
        add("      full range. Options, in order (log.md D31): weight the sampler")
        add("      toward high-PM groups; report metrics only over the range that is")
        add("      covered and say so; get fixed-webcam data, which captures bad days")
        add("      too; or reframe as classification. Do not quietly train and report")
        add("      a headline MAE.")
    else:
        add("  >>> PASSED.")
    add("")

    # ---- station history for comparison
    add("13. STATION HISTORY, FOR COMPARISON")
    add("-" * 78)
    add("  Hours of data per station, independent of whether any photo matched it.")
    add("  A station with a long history but few photo labels is a camera problem,")
    add("  not a station problem.")
    add("")
    rows = [(s["name"][:38], s["station_type"], s.get("region", ""), s.get("n_hours", "0"),
             s.get("first_hour_utc", "")[:10], s.get("last_hour_utc", "")[:10])
            for s in sorted(stations, key=lambda s: -int(s.get("n_hours") or 0))[:25]]
    lines.extend(_table("", rows,
                        ("station", "type", "region", "hours", "from", "to")))

    # ---- mount tagging queue
    add("14. SEQUENCES NEEDING MOUNT TAGGING  (plan 7.3)")
    add("-" * 78)
    add(f"  {len(sequences)} sequences need one hand-tagged frame each (windscreen /")
    add("  outside / handheld). This is manual work and it gates the glass-free")
    add("  subset, which is the paper's only honest answer to 'ordinary photo'.")
    add("")

    # ---- the decision
    add("=" * 78)
    add("15. DATA STRATEGY  (plan 6, counted in independent labels)")
    add("=" * 78)
    add(f"  {strategy_for(n_groups, settings['train_threshold'], settings['finetune_threshold'])}")
    add("")
    add("  Before downloading anything, check:")
    add("    - section 12 passed, or you have chosen one of its options")
    add("    - winter AND monsoon both appear in section 6")
    add("    - section 9 is not all tier L")
    add("    - the cities in section 3 are enough for leave-one-city-out")
    add("=" * 78)
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--meta", type=Path, default=META_PATH)
    parser.add_argument("--stations", type=Path, default=STATIONS_PATH)
    parser.add_argument("--hourly", type=Path, default=HOURLY_PATH)
    parser.add_argument("--candidates-out", type=Path, default=CANDIDATES_PATH)
    parser.add_argument("--report-out", type=Path, default=REPORT_PATH)
    parser.add_argument(
        "--label-config", type=Path, default=Path("configs/label_all.yaml"),
        help="the labelling config whose sources and tiers this report should reflect",
    )
    parser.add_argument(
        "--openaq-only", action="store_true",
        help="the pre-D60 behaviour: label from data/interim/aq_hourly.csv alone",
    )
    args = parser.parse_args()

    for path in (args.meta, args.stations, args.hourly):
        if not path.exists():
            raise SystemExit(
                f"{path} not found. Run src.label.fetch_aq and src.ingest.fetch_mapillary first.")

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    # All four PM2.5 sources by default (D60). The report gates the image download, so it
    # must describe the labels the labeller can actually produce, not a subset of them.
    adapters = label_config = None
    if not args.openaq_only:
        from src.label.match_all import load_config as load_label_config
        from src.label.sources import build_sources

        label_config = load_label_config(args.label_config)
        adapters = build_sources(label_config, {
            "stations": args.stations,
            "hourly": args.hourly,
            "measurements": Path("data/interim/measurements.csv"),
            "doenv_stations": Path("data/interim/doenv_stations.csv"),
            "daily": Path("data/interim/aq_daily.csv"),
            "doenv_realtime": Path("data/raw/aqms/opendatanepal_realtime"),
            "doenv_hourly": Path("data/interim/aq_doenv_hourly.csv"),   # D94
        })
        print(f"Labelling from {len(adapters)} source(s): {', '.join(sorted(adapters))}")
    else:
        print("--openaq-only: labelling from data/interim/aq_hourly.csv alone (pre-D60)")

    photos, counts = build(config, args.meta, args.stations, args.hourly, adapters, label_config)

    args.candidates_out.parent.mkdir(parents=True, exist_ok=True)
    with args.candidates_out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CANDIDATE_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for photo in photos:
            writer.writerow({c: photo.get(c, "") for c in CANDIDATE_COLUMNS})

    with args.stations.open(newline="", encoding="utf-8") as f:
        stations = list(csv.DictReader(f))
    text = report(photos, counts, config, stations)
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(text + "\n", encoding="utf-8")

    # The step counts, saved next to the candidates. With four sources a full run takes
    # about 20 minutes, so anything else that needs these numbers reads them from here
    # instead of matching again - and therefore cannot disagree with this report.
    counts_path = args.candidates_out.with_name("coverage_counts.json")
    counts_path.write_text(
        json.dumps({"counts": dict(counts),
                    "sources": sorted(adapters) if adapters else ["openaq_hourly"],
                    "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")},
                   indent=2) + "\n", encoding="utf-8")

    print(text)
    print(f"\nWrote {args.candidates_out}, {args.report_out} and {counts_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
