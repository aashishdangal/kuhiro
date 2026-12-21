"""Label any photo from any source, choosing the best available reading.

One pipeline for every dataset - handheld iPhone photos, Mapillary frames, webcams later -
over every PM2.5 source we hold. For each photo it asks every enabled source what they have
near that place and that instant, ranks the offers, takes the best, and **records the ones
it rejected** so the choice can be audited.

Input:  data/manifest.csv                      every photo, any dataset
        data/interim/own_photo_meta.csv        per-photo EXIF GPS for `own`
        data/interim/mapillary_meta.csv        per-photo GPS for `mapillary`
        plus the four source tables (see src/label/sources.py)
Output: data/processed/labels.csv              one row per photo, label + provenance
        data/processed/label_sources.csv       every candidate considered, per photo

## How "best" is decided (log.md D52)

Ranked on this tuple, smallest first. The order is a claim about what actually drives label
error, and each step is there for a measured reason:

1. **Tier** (A > B > C > L). The tier already encodes station type, distance band and time
   band, and it is the project's existing vocabulary (D23). An official reference monitor
   beats a low-cost sensor because D19 measured one low-cost station reading ~27 ug/m3 above
   a modelled reference with zero correlation.
2. **Sub-daily before daily.** A daily mean cannot represent an instant: D45 measured
   ~15.2 ug/m3 MAE for that substitution, 16.0 at the afternoon hours photos cluster in.
   No station quality compensates, so daily loses to any sub-daily reading of equal tier.
   Instantaneous and hourly are deliberately treated as **equivalent** here - both sit
   inside the photo's own hour, and preferring one over the other is not supported by
   anything we have measured.
3. **Distance.** PM2.5 decorrelates over kilometres in a valley with local sources. This is
   what moved our own photos from a sensor 3.79 km away to one 0.74 km away (D51).
4. **Time gap**, then
5. **Native units before a converted AQI index.** The aqicn inversion returns a band, not a
   measurement, and its breakpoint table is unverified (D18).

Steps 3-5 only ever break ties *within* a tier and temporal class, so they can never
promote a low-cost sensor over an official one.

**The risk this creates, which must not be forgotten.** Letting each photo take its best
available source makes label quality vary systematically by place and date - a valley photo
today gets an hourly mean from 0.74 km, a Pokhara frame from 2019 gets a 10-minute official
reading, a rural photo from 2022 gets a daily mean from a geocoded point. That is label
noise correlated with city and with time, which are exactly our split variables, so a
leave-one-city-out score could move because the *labels* got noisier rather than because
the model generalised. Mitigations, all enforced here: every row carries its source, tier,
resolution and distance; `label_resolution` keeps daily separable; and the run summary
reports the breakdown so metrics can be quoted per tier instead of pooled.

Usage:
    python -m src.label.match_all --config configs/label_all.yaml
    python -m src.label.match_all --config configs/label_all.yaml --dataset own
    python -m src.label.match_all --config configs/label_all.yaml --no-write-back
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from src.ingest.manifest import MANIFEST_PATH, STATION_TIERS
from src.label.match_station import assign_tier, write_back_tiers
from src.label.sources import (
    DAILY,
    NEPAL_OFFSET,
    SUB_DAILY,
    Candidate,
    build_sources,
    floor_hour,
    nepal_local_date,
    parse_utc,
)

DEFAULT_CONFIG = Path("configs/label_all.yaml")
LABELS_PATH = Path("data/processed/labels.csv")
CANDIDATES_PATH = Path("data/processed/label_sources.csv")

OWN_META_PATH = Path("data/interim/own_photo_meta.csv")
MAPILLARY_META_PATH = Path("data/interim/mapillary_meta.csv")
#: Per-photo position for `commons` (D69): EXIF GPS for every photo that can enter the
#: manifest, because only the probable/verified grades can, and both require EXIF GPS.
COMMONS_META_PATH = Path("data/interim/web_photos/commons_meta.csv")

#: Rank of each tier letter, best first. A photo with no tier is not labelled at all.
TIER_RANK = {"A": 0, "B": 1, "C": 2, "L": 3}

#: Rank of each temporal class. See the module docstring, step 2.
TEMPORAL_RANK = {SUB_DAILY: 0, DAILY: 1}

LABEL_COLUMNS: list[str] = [
    "photo_id",
    "dataset",
    "taken_at_utc",
    "site",
    "source",                   # the camera/source of the photo, not of the label
    "sequence",
    "label_group",              # sequence + clock hour: the real unit of observation
    "latitude",
    "longitude",
    "position_source",          # exif_gps | photo_metadata | site_config
    "site_registered",          # "false" when the site is not in the config: label is fine
                                # (GPS drove it) but the place still needs naming for the paper
    "in_kathmandu_valley",
    "pm25_ugm3",                # the chosen label
    "pm25_ugm3_cal",            # the same, low-cost readings corrected to official monitors (D112);
                                # equal to pm25_ugm3 for official sources. pm25_ugm3 is never altered.
    "calibration",              # lowcost_to_official | none (official) | unavailable
    "label_quality",            # A/B/C/L, or the daily letter (see config)
    "label_resolution",         # instant | hourly | daily - never pool across this
    "label_source",             # which source won
    "station_id",
    "station",
    "station_type",
    "station_provider",
    "station_distance_km",
    "distance_bin",             # distance is a covariate, not a filter (D53)
    "within_2km",               # the tight-radius robustness subset
    "time_gap_min",
    "reading_time_utc",
    "match_basis",
    "native_units",
    "humidity_corrected",
    "n_candidates",             # how many offers were considered
    "n_sources_offering",       # how many distinct sources had something
    "runner_up_source",         # the best offer we did NOT take
    "runner_up_pm25_ugm3",
    "station_spread_ugm3",      # max - min across EVERY candidate station: this is spatial
                                # variability plus source disagreement together, and it is
                                # large (mean 15+ ug/m3 here). Not a source-comparison number.
    "source_spread_ugm3",       # max - min across the BEST candidate of each source: the
                                # disagreement between sources at comparable distance
    "dropped_implausible",      # candidates rejected by the plausibility floor
    "median_pm25_in_range",     # median of every candidate for this photo
    "label_deviation_ugm3",     # chosen label minus that median, signed
    "label_outlier_flag",       # "true" when the chosen label is far from its neighbours.
                                # FLAG ONLY - never dropped: a genuine local spike and a
                                # faulty sensor are indistinguishable from one reading (D53)
    "unlabelled_reason",
]

CANDIDATE_COLUMNS: list[str] = [
    "photo_id", "chosen", "rank", "label_source", "pm25_ugm3", "label_quality",
    "resolution", "station_id", "station", "station_type", "station_distance_km",
    "time_gap_min", "reading_time_utc", "match_basis", "native_units",
    "deviation_from_median_ugm3", "outlier_flag", "notes",
]


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    """Read the unified labelling config, merging the file named by `extends`.

    `extends` keeps sites, tiers and exclusions in one place
    (configs/label_station.yaml) instead of duplicating them here, where they would drift.
    Keys in this file win over the ones it extends.
    """
    with path.open(encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    parent_name = config.pop("extends", None)
    if parent_name:
        parent_path = Path(parent_name)
        if not parent_path.is_absolute():
            parent_path = path.parent.parent / parent_path
        with parent_path.open(encoding="utf-8") as f:
            parent = yaml.safe_load(f) or {}
        parent.update(config)
        config = parent
    return config


def excluded_sets(config: dict) -> tuple[set[str], set[str]]:
    """Return the blocklisted station ids and names (log.md D51)."""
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


#: Parsed `excluded_windows`, keyed by the id of the config list, because coverage ranks
#: ~144k photos and re-parsing the dates for each one is pure waste. The list itself is
#: stored beside its parse and checked with `is`: holding the reference stops it being
#: freed, so its id can never be reused by a different list with different windows.
_WINDOW_CACHE: dict[int, tuple[list, list[tuple[str, datetime, datetime | None]]]] = {}


def excluded_windows(config: dict) -> list[tuple[str, datetime, datetime | None]]:
    """Return (station_id, start_utc, end_utc or None) for each dated exclusion (D95).

    A station that is sound for years can still fail for weeks - Shankhapark drifting to
    0.3x of a monitor 0.9 km away before going silent, Phora Durbar stuck on 92.0 for 452
    hours. Whole-station exclusion would throw away the good years; this removes only the
    window. Bounds are UTC, start inclusive, end exclusive; no end means "to the end of
    the record". Matched on station_id only: names are not unique across sources.
    """
    entries = config.get("excluded_windows") or []
    key = id(entries)
    cached = _WINDOW_CACHE.get(key)
    if cached is None or cached[0] is not entries:
        parsed = []
        for entry in entries:
            end = entry.get("end_utc")
            parsed.append((str(entry["id"]).strip(), parse_utc(str(entry["start_utc"])),
                           parse_utc(str(end)) if end else None))
        _WINDOW_CACHE[key] = (entries, parsed)
    return _WINDOW_CACHE[key][1]


def reading_interval(candidate: Candidate) -> tuple[datetime, datetime]:
    """The span of time a reading describes, in UTC.

    An instant is a point; an hourly mean covers the hour starting at its timestamp; a
    daily mean covers the Nepal-local day, which starts at 18:15 UTC the evening before.
    """
    if candidate.resolution == "daily":
        start = datetime.fromisoformat(candidate.reading_time_utc).replace(
            tzinfo=timezone.utc) - NEPAL_OFFSET
        return start, start + timedelta(days=1)
    start = parse_utc(candidate.reading_time_utc)
    if candidate.resolution == "hourly":
        return start, start + timedelta(hours=1)
    return start, start


def in_excluded_window(candidate: Candidate, config: dict) -> bool:
    """Does any part of this reading fall inside a dated exclusion for its station?"""
    windows = excluded_windows(config)
    if not windows:
        return False
    start, end = reading_interval(candidate)
    for station_id, w_start, w_end in windows:
        if candidate.station_id != station_id:
            continue
        before_end = w_end is None or start < w_end
        after_start = end > w_start if end > start else start >= w_start
        if before_end and after_start:
            return True
    return False


# --- where was the photo taken? ---------------------------------------------------


def load_positions(path: Path, id_column: str) -> dict[str, tuple[float, float]]:
    """Read {photo_id: (lat, lon)} from a metadata side-car, skipping rows with no GPS."""
    positions: dict[str, tuple[float, float]] = {}
    if not path.exists():
        return positions
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                positions[row[id_column]] = (float(row["latitude"]), float(row["longitude"]))
            except (ValueError, KeyError, TypeError):
                continue
    return positions


def resolve_position(
    photo: dict[str, str],
    own_gps: dict[str, tuple[float, float]],
    mapillary_gps: dict[str, tuple[float, float]],
    config: dict,
    extra_gps: dict[str, tuple[float, float]] | None = None,
) -> tuple[float | None, float | None, str, str]:
    """Return (lat, lon, position_source, problem) for one photo.

    Per-photo GPS is preferred over the site centroid wherever it exists, because it is
    better evidence: our own photos around the valley are metres-accurate from EXIF, while a
    site centroid is a guess that gets worse the further the photo was taken from it. The
    site config remains the fallback, and which was used is recorded on every row so a
    reader can filter on it.
    """
    dataset = photo["dataset"]
    if dataset == "own":
        found = own_gps.get(photo["id"])
        if found:
            return found[0], found[1], "exif_gps", ""
    elif dataset == "mapillary":
        found = mapillary_gps.get(photo["id"]) or mapillary_gps.get(
            photo["id"].removeprefix("mapillary_")
        )
        if found:
            return found[0], found[1], "photo_metadata", ""
    elif extra_gps and photo["id"] in extra_gps:
        # Datasets that carry their own per-photo position (web archives, D68). The caller
        # records separately whether that position came from EXIF GPS or a typed-in page.
        found = extra_gps[photo["id"]]
        return found[0], found[1], "photo_metadata", ""

    site = (config.get("sites") or {}).get(photo["site"])
    if site:
        return site["latitude"], site["longitude"], "site_config", ""
    return None, None, "", (
        f"no GPS for this photo and site {photo['site']!r} is not in the config"
    )


def in_valley(latitude: float, longitude: float, bbox: list[float]) -> bool:
    """Is this point inside the Kathmandu Valley bbox? (CLAUDE.md: a reported subset.)"""
    west, south, east, north = bbox
    return west <= longitude <= east and south <= latitude <= north


def label_group_of(photo: dict[str, str], taken_at: datetime) -> str:
    """Return `sequence` + clock hour: the real unit of observation (CLAUDE.md).

    Thirty frames from one drive-hour are one observation, not thirty. Counts are reported
    over these groups, and a group must never straddle a split.
    """
    sequence = (photo.get("sequence") or "").strip() or photo["id"]
    return f"{sequence}@{floor_hour(taken_at)}"


# --- choosing between offers ------------------------------------------------------


def distance_bin(distance_km: float, bins: list[float]) -> str:
    """Return a human-readable distance band, so results can be split by it."""
    low = 0.0
    for edge in bins:
        if distance_km <= edge:
            return f"<={edge:g}km" if low == 0.0 else f"{low:g}-{edge:g}km"
        low = edge
    return f">{low:g}km"


def flag_outlier(value: float, values: list[float], config: dict) -> tuple[str, str, str]:
    """Return (median, signed deviation, flag) for one reading against its neighbours.

    Flagging only. A faulty sensor and a genuine local spike - a kiln, a fire, a traffic
    jam - look identical in a single reading, and dropping the second kind would bias the
    dataset towards ordinary air, which is the opposite of what this project needs (D53).
    """
    rules = config.get("outlier_flag") or {}
    if len(values) < rules.get("min_candidates", 3):
        return "", "", ""
    ordered = sorted(values)
    middle = len(ordered) // 2
    median = (ordered[middle] if len(ordered) % 2
              else (ordered[middle - 1] + ordered[middle]) / 2)
    deviation = value - median
    ratio = rules.get("ratio", 2.0)
    # The ratio test only applies above a concentration floor. Near clean air a factor of
    # two is a few ug/m3 and harmless, so without this guard the rule fires constantly on
    # good days and the flag stops meaning anything.
    ratio_applies = median >= rules.get("ratio_min_ugm3", 25.0)
    flagged = abs(deviation) > rules.get("abs_ugm3", 25.0) or (
        ratio_applies and (value > median * ratio or value < median / ratio)
    )
    return f"{median:.2f}", f"{deviation:+.2f}", str(flagged).lower()


def plausible(candidate: Candidate, config: dict) -> bool:
    """Is this reading physically possible?

    A PM2.5 of exactly 0 is a sensor or API fault, not clean air - `src/label/station_log.py`
    already rejects it on the aqicn side, and the OpenAQ hourly table carries 4,404 such
    means. Without this guard a zero from a nearby station would win on distance and become
    the label (found while building D52).
    """
    limits = config.get("plausibility") or {}
    low = limits.get("min_pm25_ugm3", 0.1)
    high = limits.get("max_pm25_ugm3", 1000.0)
    return low <= candidate.pm25_ugm3 <= high


def tier_for(candidate: Candidate, config: dict) -> str | None:
    """Return the tier letter this candidate earns, or None if it earns none.

    A daily mean is given its own letter rather than being squeezed into A-L: D46 declared
    it a separate, weaker tier, and the whole point is that it stays separable.
    """
    if candidate.temporal_class == DAILY:
        return config.get("daily_tier_letter", "W")
    gap = candidate.abs_gap_min
    if candidate.match_basis == "same_clock_hour":
        gap = 0.0  # an hourly mean over the photo's own hour is this source's best case
    return assign_tier(candidate.distance_km, gap, candidate.station_type, config["tiers"])


def sort_key(candidate: Candidate, tier: str, config: dict) -> tuple:
    """The ranking tuple. See the module docstring for why it is in this order."""
    return (
        TIER_RANK.get(tier, len(TIER_RANK) + 1),
        TEMPORAL_RANK.get(candidate.temporal_class, 9),
        round(candidate.distance_km, 3),
        round(candidate.abs_gap_min, 1),
        0 if candidate.native_units else 1,
        candidate.source,  # final tie-break, so a run is reproducible
    )


def rank_candidates(
    candidates: list[Candidate], config: dict
) -> tuple[list[tuple[Candidate, str]], int]:
    """Return (candidate, tier) best first, plus how many were implausible.

    Three filters, in this order: a reading must not come from a dated exclusion window
    (treated like an excluded station: never offered, not counted as implausible), it must
    be physically possible, and it must earn a tier. All reject rather than adjust - a
    faulty value is dropped, never corrected into something that looks like a measurement.
    """
    scored: list[tuple[tuple, Candidate, str]] = []
    dropped = 0
    for candidate in candidates:
        if in_excluded_window(candidate, config):
            continue
        if not plausible(candidate, config):
            dropped += 1
            continue
        tier = tier_for(candidate, config)
        if tier is None:
            continue
        scored.append((sort_key(candidate, tier, config), candidate, tier))
    scored.sort(key=lambda item: item[0])
    return [(candidate, tier) for _key, candidate, tier in scored], dropped


# --- the run ----------------------------------------------------------------------


def label_photo(
    photo: dict[str, str],
    adapters: dict[str, object],
    config: dict,
    own_gps: dict[str, tuple[float, float]],
    mapillary_gps: dict[str, tuple[float, float]],
    extra_gps: dict[str, tuple[float, float]] | None = None,
) -> tuple[dict[str, str], list[dict[str, str]]]:
    """Label one photo. Returns its label row and one row per candidate considered."""
    row = {col: "" for col in LABEL_COLUMNS}
    taken_at = parse_utc(photo["taken_at_utc"])
    row.update({
        "photo_id": photo["id"],
        "dataset": photo["dataset"],
        "taken_at_utc": photo["taken_at_utc"],
        "site": photo["site"],
        "source": photo["source"],
        "sequence": photo.get("sequence", ""),
        "label_group": label_group_of(photo, taken_at),
        "humidity_corrected": "false",
        "n_candidates": "0",
        "n_sources_offering": "0",
    })

    latitude, longitude, position_source, problem = resolve_position(
        photo, own_gps, mapillary_gps, config, extra_gps
    )
    row["position_source"] = position_source
    row["site_registered"] = str(
        photo["site"] in (config.get("sites") or {})
    ).lower()
    if latitude is None or longitude is None:
        row["unlabelled_reason"] = problem
        return row, []

    row["latitude"] = f"{latitude:.6f}"
    row["longitude"] = f"{longitude:.6f}"
    row["in_kathmandu_valley"] = str(
        in_valley(latitude, longitude, config["kathmandu_valley_bbox"])
    ).lower()

    excluded_ids, excluded_names = excluded_sets(config)
    offers: list[Candidate] = []
    for name, adapter in adapters.items():
        settings = (config.get("sources") or {}).get(name, {})
        offers += adapter.candidates(
            latitude, longitude, taken_at, settings, excluded_ids, excluded_names
        )

    ranked, dropped = rank_candidates(offers, config)
    row["dropped_implausible"] = str(dropped)
    row["n_candidates"] = str(len(ranked))
    row["n_sources_offering"] = str(len({c.source for c, _ in ranked}))

    all_values = [c.pm25_ugm3 for c, _ in ranked]
    candidate_rows: list[dict[str, str]] = []
    for position, (candidate, tier) in enumerate(ranked, start=1):
        _median, deviation, flag = flag_outlier(candidate.pm25_ugm3, all_values, config)
        candidate_rows.append({
            "photo_id": photo["id"],
            "chosen": "true" if position == 1 else "false",
            "rank": str(position),
            "label_source": candidate.source,
            "pm25_ugm3": f"{candidate.pm25_ugm3:.2f}",
            "label_quality": tier,
            "resolution": candidate.resolution,
            "station_id": candidate.station_id,
            "station": candidate.station_name,
            "station_type": candidate.station_type,
            "station_distance_km": f"{candidate.distance_km:.2f}",
            "time_gap_min": ("" if candidate.time_gap_min is None
                             else f"{candidate.time_gap_min:.1f}"),
            "reading_time_utc": candidate.reading_time_utc,
            "match_basis": candidate.match_basis,
            "native_units": str(candidate.native_units).lower(),
            "deviation_from_median_ugm3": deviation,
            "outlier_flag": flag,
            "notes": "; ".join(f"{k}={v}" for k, v in candidate.notes.items() if v),
        })

    if not ranked:
        row["unlabelled_reason"] = (
            f"{len(offers)} reading(s) found but none earned a tier"
            if offers else "no source had a reading near this place and time"
        )
        return row, candidate_rows

    best, tier = ranked[0]
    values = [candidate.pm25_ugm3 for candidate, _ in ranked]
    # One offer per source - its own best - so this compares sources rather than stations.
    best_per_source: dict[str, float] = {}
    for candidate, _ in ranked:
        best_per_source.setdefault(candidate.source, candidate.pm25_ugm3)
    row.update({
        "pm25_ugm3": f"{best.pm25_ugm3:.2f}",
        "label_quality": tier,
        "label_resolution": best.resolution,
        "label_source": best.source,
        "station_id": best.station_id,
        "station": best.station_name,
        "station_type": best.station_type,
        "station_provider": best.provider,
        "station_distance_km": f"{best.distance_km:.2f}",
        "distance_bin": distance_bin(best.distance_km, config.get("distance_bins")
                                     or [1.0, 2.0, 3.0, 5.0]),
        "within_2km": str(
            best.distance_km <= config.get("robustness_radius_km", 2.0)
        ).lower(),
        "time_gap_min": "" if best.time_gap_min is None else f"{best.time_gap_min:.1f}",
        "reading_time_utc": best.reading_time_utc,
        "match_basis": best.match_basis,
        "native_units": str(best.native_units).lower(),
        "station_spread_ugm3": f"{max(values) - min(values):.2f}",
        "source_spread_ugm3": (
            f"{max(best_per_source.values()) - min(best_per_source.values()):.2f}"
            if len(best_per_source) > 1 else ""
        ),
    })
    median, deviation, flag = flag_outlier(best.pm25_ugm3, all_values, config)
    row.update({
        "median_pm25_in_range": median,
        "label_deviation_ugm3": deviation,
        "label_outlier_flag": flag,
    })
    runner_up = next(
        ((c, t) for c, t in ranked[1:] if c.source != best.source), None
    )
    if runner_up:
        row["runner_up_source"] = runner_up[0].source
        row["runner_up_pm25_ugm3"] = f"{runner_up[0].pm25_ugm3:.2f}"
    return row, candidate_rows


def run(
    config: dict,
    manifest_path: Path = MANIFEST_PATH,
    labels_path: Path = LABELS_PATH,
    candidates_path: Path = CANDIDATES_PATH,
    paths: dict[str, Path] | None = None,
    datasets: list[str] | None = None,
    own_meta_path: Path = OWN_META_PATH,
    mapillary_meta_path: Path = MAPILLARY_META_PATH,
    commons_meta_path: Path = COMMONS_META_PATH,
) -> tuple[dict, list[dict[str, str]]]:
    """Label every selected photo in the manifest. Returns a summary and the label rows."""
    paths = paths or {
        "stations": Path("data/interim/stations.csv"),
        "hourly": Path("data/interim/aq_hourly.csv"),
        "measurements": Path("data/interim/measurements.csv"),
        "doenv_stations": Path("data/interim/doenv_stations.csv"),
        "daily": Path("data/interim/aq_daily.csv"),
        "doenv_realtime": Path("data/raw/aqms/opendatanepal_realtime"),
        "doenv_hourly": Path("data/interim/aq_doenv_hourly.csv"),   # D90
    }
    adapters = build_sources(config, paths)
    own_gps = load_positions(own_meta_path, "id")
    mapillary_gps = load_positions(mapillary_meta_path, "image_id")
    commons_gps = load_positions(commons_meta_path, "photo_id")

    # Pretraining sets ship their own labels and are never matched here (CLAUDE.md D22).
    self_labelled = set(config.get("datasets_to_label")
                        or ["own", "mapillary", "webcam", "station_camera"])
    with manifest_path.open(newline="", encoding="utf-8") as f:
        photos = [
            row for row in csv.DictReader(f)
            if row["dataset"] in self_labelled
            and (datasets is None or row["dataset"] in datasets)
        ]

    label_rows: list[dict[str, str]] = []
    candidate_rows: list[dict[str, str]] = []
    for photo in photos:
        row, candidates = label_photo(photo, adapters, config, own_gps, mapillary_gps,
                                      commons_gps)
        label_rows.append(row)
        candidate_rows += candidates

    add_calibrated(label_rows, config.get("lowcost_calibration"))
    label_rows.sort(key=lambda r: (r["taken_at_utc"], r["photo_id"]))
    for path, columns, rows in (
        (labels_path, LABEL_COLUMNS, label_rows),
        (candidates_path, CANDIDATE_COLUMNS, candidate_rows),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    return summarise(label_rows, adapters), label_rows


def summarise(rows: list[dict[str, str]], adapters: dict[str, object]) -> dict:
    """Build the run summary, counting independent label groups as well as photos."""
    labelled = [r for r in rows if r["pm25_ugm3"]]
    groups = {r["label_group"] for r in labelled}
    return {
        "sources_loaded": sorted(adapters),
        "photos": len(rows),
        "labelled": len(labelled),
        "unlabelled": len(rows) - len(labelled),
        "label_groups": len(groups),
        "by_source": collections.Counter(r["label_source"] for r in labelled),
        "by_tier": collections.Counter(r["label_quality"] for r in labelled),
        "by_resolution": collections.Counter(r["label_resolution"] for r in labelled),
        "by_position": collections.Counter(r["position_source"] for r in labelled),
        "by_dataset": collections.Counter(r["dataset"] for r in labelled),
        "valley": sum(1 for r in labelled if r["in_kathmandu_valley"] == "true"),
        "multi_source": sum(1 for r in labelled if int(r["n_sources_offering"] or 0) > 1),
        "reasons": collections.Counter(
            r["unlabelled_reason"] for r in rows if not r["pm25_ugm3"]
        ),
        "station_spreads": [float(r["station_spread_ugm3"]) for r in labelled
                            if r["station_spread_ugm3"]],
        "source_spreads": [float(r["source_spread_ugm3"]) for r in labelled
                           if r["source_spread_ugm3"]],
        "dropped_implausible": sum(int(r["dropped_implausible"] or 0) for r in rows),
        "by_distance_bin": collections.Counter(r["distance_bin"] for r in labelled),
        "within_2km": sum(1 for r in labelled if r["within_2km"] == "true"),
        "within_2km_groups": len({r["label_group"] for r in labelled
                                  if r["within_2km"] == "true"}),
        "outliers": sum(1 for r in labelled if r["label_outlier_flag"] == "true"),
        "unregistered_sites": sorted({
            r["site"] for r in rows if r["site_registered"] == "false"
        }),
        "groups_by_tier": {
            tier: len({r["label_group"] for r in labelled if r["label_quality"] == tier})
            for tier in sorted({r["label_quality"] for r in labelled})
        },
    }


def print_summary(summary: dict) -> None:
    """Print the summary, leading with what a reviewer would ask for."""
    print(f"  sources loaded   {', '.join(summary['sources_loaded']) or '(none)'}")
    print(f"  photos           {summary['photos']}")
    print(f"  labelled         {summary['labelled']}")
    print(f"  unlabelled       {summary['unlabelled']}")
    print(f"  label groups     {summary['label_groups']}   <- the real sample size")
    print(f"  in valley        {summary['valley']}")
    print(f"  multi-source     {summary['multi_source']} photo(s) had more than one "
          f"source offering")
    for title, key in (
        ("by label source", "by_source"), ("by tier", "by_tier"),
        ("by resolution", "by_resolution"), ("by position", "by_position"),
        ("by dataset", "by_dataset"), ("by distance", "by_distance_bin"),
    ):
        if summary[key]:
            inner = ", ".join(f"{name}={count}"
                              for name, count in sorted(summary[key].items()))
            print(f"  {title:16s} {inner}")
    if summary["groups_by_tier"]:
        inner = ", ".join(f"{tier}={count}"
                          for tier, count in summary["groups_by_tier"].items())
        print(f"  groups by tier   {inner}   <- quote metrics PER TIER, never pooled")
    print(f"  within 2 km      {summary['within_2km']} photo(s), "
          f"{summary['within_2km_groups']} group(s)   <- tight-radius robustness subset")
    if summary["outliers"]:
        print(f"  flagged          {summary['outliers']} label(s) far from their "
              f"neighbours (flagged, NOT dropped)")
    if summary["unregistered_sites"]:
        print(f"  NAME THESE SITES {', '.join(summary['unregistered_sites'])}")
        print("                   (labelled fine from GPS, but a site needs a real name "
              "before it can be reported)")
    if summary["dropped_implausible"]:
        print(f"  dropped          {summary['dropped_implausible']} implausible reading(s) "
              f"(e.g. a PM2.5 of exactly 0)")
    for title, key, note in (
        ("station spread", "station_spreads", "across all stations in range: SPATIAL"),
        ("source spread", "source_spreads", "between sources: label uncertainty"),
    ):
        values = summary[key]
        if values:
            print(f"  {title:16s} mean {sum(values) / len(values):5.1f} ug/m3, "
                  f"max {max(values):5.1f}   <- {note}")
    for reason, count in summary["reasons"].most_common():
        print(f"    unlabelled: {count} x {reason}")


def add_calibrated(rows: list[dict[str, str]], path: str | None) -> None:
    """Fill pm25_ugm3_cal / calibration (D112). The chosen label itself is left untouched."""
    fit = json.loads(Path(path).read_text(encoding="utf-8")) if path and Path(path).exists() else None
    for row in rows:
        value = row.get("pm25_ugm3", "")
        if value == "":
            row["pm25_ugm3_cal"], row["calibration"] = "", ""
        elif row.get("station_type") != "lowcost":
            row["pm25_ugm3_cal"], row["calibration"] = value, "none"
        elif fit is None:
            row["pm25_ugm3_cal"], row["calibration"] = "", "unavailable"
        else:
            row["pm25_ugm3_cal"] = f"{fit['k'] * float(value) ** fit['b']:.2f}"
            row["calibration"] = "lowcost_to_official"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--labels-out", type=Path, default=LABELS_PATH)
    parser.add_argument("--candidates-out", type=Path, default=CANDIDATES_PATH)
    parser.add_argument("--dataset", action="append", default=None,
                        help="limit to one dataset; repeatable")
    parser.add_argument(
        "--no-write-back", dest="write_back", action="store_false",
        help="leave data/manifest.csv alone instead of refreshing its label_quality column",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    summary, rows = run(
        config, args.manifest, args.labels_out, args.candidates_out,
        datasets=args.dataset,
    )
    print(f"Wrote {args.labels_out} and {args.candidates_out}")
    print_summary(summary)

    if args.write_back:
        # Only letters the manifest schema accepts go back into it. A daily label keeps
        # its own letter in labels.csv but must not claim a station tier in the manifest.
        writable = [
            dict(row, label_quality=row["label_quality"]
                 if row["label_quality"] in STATION_TIERS else "")
            for row in rows
        ]
        written = write_back_tiers(writable, args.manifest)
        print(f"\nRefreshed label_quality in {args.manifest}")
        for key in ("rows", "changed", "cleared", "not_matched"):
            print(f"  {key:16s} {written[key]}")
        daily = sum(1 for r in rows if r["label_quality"] not in STATION_TIERS
                    and r["pm25_ugm3"])
        if daily:
            print(f"  {daily} photo(s) hold only a daily label: kept in labels.csv, "
                  f"left 'unlabelled' in the manifest")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
