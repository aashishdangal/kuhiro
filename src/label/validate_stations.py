"""Validate every PM2.5 station that could label a photo. Report, never auto-exclude.

The problem this closes
-----------------------
Open question 3 in CLAUDE.md: "nothing yet validates the ~92 stations that will label
Mapillary photos across Nepal." The labeller picks the nearest station that covers the
hour, so a faulty monitor's error goes straight into the ground truth of every photo near
it, and no amount of distance weighting or outlier flagging repairs it. Two stations have
already been caught one at a time - Kalikasthan reading ~27 ug/m3 above a modelled
reference with zero correlation (D19), Simara failing against its own daily means (D49).
This applies the same kinds of evidence to all of them at once.

Three independent kinds of evidence, because no single one is sufficient
-----------------------------------------------------------------------
A. **Internal defects.** Faults visible in the series alone: exact zeros, flatlines,
   implausible values, repeated artefact codes, duplicate timestamps. These are the
   strongest findings because they need no reference to argue with - a sensor stuck on
   92.0 for 452 consecutive hours is broken whatever its neighbours say.

B. **Neighbour agreement.** Correlation and bias against the median of other stations
   within a few km. This is what caught Kalikasthan. Its blind spot is a whole cluster
   drifting together, which is why C exists.

C. **An external reference**: CAMS global modelled PM2.5 (hourly, gap-free, native
   ug/m3), per station coordinate - D19's method for every station. CAMS is a ~40 km
   model and cannot resolve the Kathmandu bowl, so it only ever raises `suspect`, never
   `fail`. What it catches is a station, or a cluster, that does not track the regional
   signal at all.

Plus coordinate sanity: duplicates within 50 m (D49 found one station shipping another
city's coordinates) and positions outside Nepal.

It does not exclude anything
----------------------------
Output is `data/processed/station_validation.csv` plus a readable report. Adding a station
to `excluded_stations` in configs/label_station.yaml is a log.md decision taken with the
user (CLAUDE.md), because the alternative - a script that silently deletes stations - would
bias the dataset towards the ordinary in exactly the way D53 refused for single readings.
A faulty sensor and a genuine local extreme can look identical, and only a human looking at
the station's own page can tell a kerbside kiln monitor from a broken one.

Usage:
    python -m src.label.validate_stations --config configs/validate_stations.yaml
    python -m src.label.validate_stations --config configs/validate_stations.yaml --fetch-cams
    python -m src.label.validate_stations --config configs/validate_stations.yaml --no-cams
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path("configs/validate_stations.yaml")
STATIONS_PATH = Path("data/interim/stations.csv")
HOURLY_PATH = Path("data/interim/aq_hourly.csv")
OUT_PATH = Path("data/processed/station_validation.csv")
REPORT_PATH = Path("data/station_validation_report.txt")
CAMS_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

COLUMNS = [
    "station_id",
    "name",
    "station_type",
    "provider",
    "city",
    "region",
    "latitude",
    "longitude",
    "verdict",
    "reasons",
    "n_hours",
    "first_hour_utc",
    "last_hour_utc",
    "duty_cycle",
    "pm25_median",
    "pm25_p99",
    "pm25_max",
    "zero_fraction",
    "flat_run_max_hours",
    "flat_run_max_value",
    "flat_fraction",
    "implausible_count",
    "repeated_value",
    "repeated_value_count",
    "repeated_value_ratio",
    "duplicate_hours",
    "n_neighbours",
    "neighbour_overlap_hours",
    "neighbour_spearman",
    "neighbour_bias_ugm3",
    "cams_overlap_hours",
    "cams_spearman",
    "cams_bias_ugm3",
    "cams_mae_ugm3",
    "coord_duplicate_of",
    "coord_colocation",
    "coord_outside_nepal",
]


# --------------------------------------------------------------------------------- maths


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371.0088
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi, d_lambda = phi2 - phi1, math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def spearman(xs: list[float], ys: list[float]) -> float | None:
    """Rank correlation. Ranks, not values, so one wild outlier cannot dominate."""
    if len(xs) < 3:
        return None

    def ranks(values: list[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        result = [0.0] * len(values)
        index = 0
        while index < len(order):
            stop = index
            while stop + 1 < len(order) and values[order[stop + 1]] == values[order[index]]:
                stop += 1
            # average rank for ties: integer-rounded PM2.5 has many of them
            shared = (index + stop) / 2
            for position in range(index, stop + 1):
                result[order[position]] = shared
            index = stop + 1
        return result

    rx, ry = ranks(xs), ranks(ys)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    numerator = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    denominator = math.sqrt(
        sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)
    )
    return numerator / denominator if denominator else None


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))
    return ordered[position]


# ------------------------------------------------------------------------------- loading


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_stations(path: Path = STATIONS_PATH) -> dict[str, dict]:
    with path.open(encoding="utf-8") as f:
        return {row["station_id"]: row for row in csv.DictReader(f)}


def load_series(path: Path = HOURLY_PATH) -> tuple[dict[str, dict[str, float]], dict[str, int]]:
    """Each station's hour -> value, plus how many duplicate hours it had.

    A duplicate hour is itself a defect worth counting: it means two rows claimed the same
    hour for the same station, so one of them is wrong and the interim build hid it.
    """
    series: dict[str, dict[str, float]] = defaultdict(dict)
    duplicates: dict[str, int] = defaultdict(int)
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            station = row["station_id"]
            hour = row["hour_utc"]
            try:
                value = float(row["pm25"])
            except ValueError:
                continue
            if hour in series[station]:
                duplicates[station] += 1
            series[station][hour] = value
    return series, duplicates


# ----------------------------------------------------------------- A. internal defects


def flat_runs(
    values: list[float], min_value: float, min_run: int
) -> tuple[int, float, int]:
    """Longest run of one repeated value above min_value, and hours in runs >= min_run.

    Two thresholds, both needed, both learned the hard way:

    * `min_value`, because below it a repeat proves nothing - integer-rounded clean air
      genuinely sits at 4.0 for six hours in the monsoon.
    * `min_run`, because counting runs of 2 made Phora Durbar look 15.4% flatlined when
      the real figure for runs of 6 or more is 1.0%. Two consecutive equal hours is
      ordinary in any integer-rounded series; nineteen days is a broken instrument.
    """
    longest, longest_value, in_runs = 0, 0.0, 0
    run = 1
    for index in range(1, len(values) + 1):
        if index < len(values) and values[index] == values[index - 1]:
            run += 1
            continue
        if values[index - 1] > min_value:
            if run > longest:
                longest, longest_value = run, values[index - 1]
            if run >= min_run:
                in_runs += run
        run = 1
    return longest, longest_value, in_runs


def repeated_value_anomaly(
    values: list[float], rules: dict
) -> tuple[float | None, int, float]:
    """The most over-represented exact value above the floor, and by what factor.

    This must be RELATIVE, not an absolute count, and the first version of it was wrong.
    In a 47,101-hour integer-rounded series every value near the median occurs ~150 times,
    so an absolute threshold of 30 flagged 101.0 at nine healthy stations and said nothing.
    D49's real signature was different in kind: 1310.7 and its exact multiples, values
    whose NEIGHBOURS never occur at all. So compare each value's count with the median
    count of the values within +/- `repeat_window` of it, and report the ratio.
    """
    floor = rules["repeat_value_above"]
    window = rules["repeat_value_window"]
    counts: dict[float, int] = defaultdict(int)
    for value in values:
        counts[value] += 1
    best: tuple[float | None, int, float] = (None, 0, 0.0)
    for value, count in counts.items():
        if value <= floor or count < rules["repeat_value_count_suspect"]:
            continue
        neighbours = [
            counts.get(value + offset, 0)
            for offset in range(-window, window + 1)
            if offset != 0
        ]
        typical = statistics.median(neighbours) if neighbours else 0
        # A neighbourhood of zeros is the signature: use 0.5 as the floor so the ratio
        # stays finite and a genuinely isolated value scores very high.
        ratio = count / max(typical, 0.5)
        if ratio > best[2]:
            best = (value, count, ratio)
    return best


def check_internal(values_by_hour: dict[str, float], config: dict) -> tuple[dict, list[str], str]:
    """Faults visible in one station's own series. Returns metrics, reasons, worst verdict."""
    rules = config["internal"]
    hours = sorted(values_by_hour)
    values = [values_by_hour[hour] for hour in hours]
    metrics: dict[str, object] = {"n_hours": len(values)}
    reasons: list[str] = []
    verdict = "pass"

    if not values:
        return metrics, ["no readings at all"], "insufficient_data"

    metrics["first_hour_utc"] = hours[0]
    metrics["last_hour_utc"] = hours[-1]
    span = (
        datetime.fromisoformat(hours[-1].replace("Z", "+00:00"))
        - datetime.fromisoformat(hours[0].replace("Z", "+00:00"))
    ).total_seconds() / 3600 + 1
    metrics["duty_cycle"] = round(len(values) / span, 4) if span > 0 else ""
    metrics["pm25_median"] = round(statistics.median(values), 2)
    metrics["pm25_p99"] = round(percentile(values, 0.99), 2)
    metrics["pm25_max"] = round(max(values), 2)

    zero_fraction = sum(1 for v in values if v == 0.0) / len(values)
    metrics["zero_fraction"] = round(zero_fraction, 4)
    if zero_fraction >= rules["zero_fraction_fail"]:
        reasons.append(f"reports exactly 0.0 in {zero_fraction:.1%} of hours (a fault, not clean air)")
        verdict = "fail"
    elif zero_fraction >= rules["zero_fraction_suspect"]:
        reasons.append(f"reports exactly 0.0 in {zero_fraction:.1%} of hours")
        verdict = "suspect"

    longest, longest_value, in_runs = flat_runs(
        values, rules["flat_min_value"], rules["flat_run_hours"]
    )
    metrics["flat_run_max_hours"] = longest
    metrics["flat_run_max_value"] = longest_value if longest else ""
    metrics["flat_fraction"] = round(in_runs / len(values), 4)
    if longest >= rules["flat_run_fail"]:
        reasons.append(
            f"stuck on exactly {longest_value} for {longest} consecutive hours "
            f"({longest / 24:.1f} days)"
        )
        verdict = "fail"
    elif longest >= rules["flat_run_suspect"]:
        reasons.append(f"flatlined on {longest_value} for {longest} consecutive hours")
        verdict = "suspect" if verdict == "pass" else verdict
    if in_runs / len(values) >= rules["flat_fraction_suspect"] and longest >= rules["flat_run_hours"]:
        reasons.append(f"{in_runs / len(values):.1%} of hours sit in a flat run")
        verdict = "suspect" if verdict == "pass" else verdict

    implausible = sum(1 for v in values if v > rules["implausible_above"])
    metrics["implausible_count"] = implausible
    if implausible >= rules["implausible_count_suspect"]:
        reasons.append(f"{implausible} reading(s) above {rules['implausible_above']:.0f} ug/m3")
        verdict = "suspect" if verdict == "pass" else verdict

    value, count, ratio = repeated_value_anomaly(values, rules)
    if value is not None:
        metrics["repeated_value"] = value
        metrics["repeated_value_count"] = count
        metrics["repeated_value_ratio"] = round(ratio, 1)
        if (
            count >= rules["repeat_value_count_suspect"]
            and ratio >= rules["repeat_value_ratio_suspect"]
        ):
            reasons.append(
                f"the exact value {value} appears {count} times, {ratio:.0f}x more often than "
                f"its neighbouring values (artefact code signature, D49)"
            )
            verdict = "suspect" if verdict == "pass" else verdict

    if len(values) < rules["min_hours_to_judge"]:
        reasons.append(f"only {len(values)} hours: too little to judge or to label much")
        if verdict == "pass":
            verdict = "insufficient_data"
    return metrics, reasons, verdict


# -------------------------------------------------------------- B. neighbour agreement


def check_neighbours(
    station_id: str,
    stations: dict[str, dict],
    series: dict[str, dict[str, float]],
    config: dict,
) -> tuple[dict, list[str], str]:
    """Correlation and bias against the MEDIAN of nearby stations.

    The median, not a single neighbour, so one faulty neighbour cannot condemn a good
    station - and so a station is compared with the local consensus, which is the closest
    thing to truth available without an official reference instrument.
    """
    rules = config["neighbour"]
    metrics: dict[str, object] = {}
    reasons: list[str] = []
    own = series.get(station_id, {})
    here = stations[station_id]
    if not here["latitude"] or not own:
        return {"n_neighbours": 0}, [], "pass"

    position = (float(here["latitude"]), float(here["longitude"]))
    neighbours = []
    for other_id, other in stations.items():
        if other_id == station_id or not other["latitude"]:
            continue
        if haversine_km(*position, float(other["latitude"]), float(other["longitude"])) > rules["radius_km"]:
            continue
        overlap = set(own) & set(series.get(other_id, {}))
        if len(overlap) >= rules["min_overlap_hours"]:
            neighbours.append(other_id)
    metrics["n_neighbours"] = len(neighbours)
    if len(neighbours) < rules["min_neighbours"]:
        return metrics, [], "pass"  # silence, not a pass mark: nothing to compare with

    mine: list[float] = []
    theirs: list[float] = []
    for hour, value in own.items():
        others = [series[n][hour] for n in neighbours if hour in series[n]]
        if len(others) >= rules["min_neighbours"]:
            mine.append(value)
            theirs.append(statistics.median(others))
    metrics["neighbour_overlap_hours"] = len(mine)
    if len(mine) < rules["min_overlap_hours"]:
        return metrics, [], "pass"

    rho = spearman(mine, theirs)
    bias = statistics.fmean(m - t for m, t in zip(mine, theirs))
    metrics["neighbour_spearman"] = round(rho, 3) if rho is not None else ""
    metrics["neighbour_bias_ugm3"] = round(bias, 2)

    verdict = "pass"
    if rho is not None and rho <= rules["spearman_fail"]:
        reasons.append(
            f"does not track {len(neighbours)} stations within {rules['radius_km']:.0f} km "
            f"(rho = {rho:+.2f} over {len(mine)} hours)"
        )
        verdict = "fail"
    elif rho is not None and rho <= rules["spearman_suspect"]:
        reasons.append(f"weak agreement with neighbours (rho = {rho:+.2f}, n = {len(mine)})")
        verdict = "suspect"
    # A bias alone never condemns: a kerbside monitor really is dirtier than a rooftop.
    if abs(bias) >= rules["bias_fail"]:
        reasons.append(f"reads {bias:+.1f} ug/m3 against the local median")
        if verdict == "fail":
            pass
        else:
            verdict = "suspect"
    elif abs(bias) >= rules["bias_suspect"]:
        reasons.append(f"reads {bias:+.1f} ug/m3 against the local median")
        verdict = "suspect" if verdict == "pass" else verdict
    return metrics, reasons, verdict


# ----------------------------------------------------------------- C. external reference


def cams_cache_path(cache_dir: Path, station_id: str) -> Path:
    return cache_dir / f"station_{station_id}.csv"


def fetch_cams(
    station: dict, first_hour: str, last_hour: str, config: dict, cache_dir: Path
) -> Path | None:
    """Fetch CAMS modelled PM2.5 for one station's own period. Cached, never overwritten."""
    out_path = cams_cache_path(cache_dir, station["station_id"])
    if out_path.exists():
        return out_path
    rules = config["cams"]
    request = rules.get("request", {})
    params = {
        "latitude": float(station["latitude"]),
        "longitude": float(station["longitude"]),
        "hourly": "pm2_5",
        "start_date": first_hour[:10],
        "end_date": last_hour[:10],
        "timezone": "GMT",
        "domains": "cams_global",  # the European domain does not cover Nepal
    }
    url = f"{CAMS_URL}?{urllib.parse.urlencode(params)}"
    for attempt in range(1, request.get("max_retries", 4) + 1):
        try:
            with urllib.request.urlopen(url, timeout=request.get("timeout_seconds", 120)) as response:
                body = json.load(response)
            break
        except urllib.error.HTTPError as error:
            detail = ""
            try:
                detail = json.load(error).get("reason", "")
            except Exception:
                pass
            if error.code == 400:
                print(f"    {station['station_id']}: CAMS rejected the request - {detail}")
                return None
            if attempt == request.get("max_retries", 4):
                print(f"    {station['station_id']}: CAMS HTTP {error.code} - {detail}")
                return None
            time.sleep(request.get("backoff_seconds", 10) * attempt)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
            if attempt == request.get("max_retries", 4):
                print(f"    {station['station_id']}: CAMS {error}")
                return None
            time.sleep(request.get("backoff_seconds", 10) * attempt)
    else:
        return None

    hourly = body.get("hourly", {})
    if "time" not in hourly:
        return None
    cache_dir.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["hour_utc", "pm25_ugm3_cams", "model", "fetched_at_utc"])
        fetched = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        for index, stamp in enumerate(hourly["time"]):
            value = hourly["pm2_5"][index]
            writer.writerow(
                [f"{stamp}:00Z", "" if value is None else value, "cams_global", fetched]
            )
    return out_path


def check_cams(
    station_id: str, own: dict[str, float], config: dict, cache_dir: Path
) -> tuple[dict, list[str], str]:
    """Compare a station with CAMS. Can only ever raise `suspect` - it is a 40 km model."""
    rules = config["cams"]
    path = cams_cache_path(cache_dir, station_id)
    if not path.exists():
        return {}, [], "pass"
    modelled: dict[str, float] = {}
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["pm25_ugm3_cams"].strip():
                modelled[row["hour_utc"]] = float(row["pm25_ugm3_cams"])
    mine = [own[hour] for hour in own if hour in modelled]
    theirs = [modelled[hour] for hour in own if hour in modelled]
    metrics: dict[str, object] = {"cams_overlap_hours": len(mine)}
    if len(mine) < rules["min_overlap_hours"]:
        return metrics, [], "pass"
    rho = spearman(mine, theirs)
    bias = statistics.fmean(m - t for m, t in zip(mine, theirs))
    mae = statistics.fmean(abs(m - t) for m, t in zip(mine, theirs))
    metrics["cams_spearman"] = round(rho, 3) if rho is not None else ""
    metrics["cams_bias_ugm3"] = round(bias, 2)
    metrics["cams_mae_ugm3"] = round(mae, 2)
    reasons: list[str] = []
    verdict = "pass"
    if rho is not None and rho <= rules["spearman_suspect"]:
        reasons.append(f"does not track the regional CAMS signal (rho = {rho:+.2f}, n = {len(mine)})")
        verdict = "suspect"
    # Bias against CAMS is RECORDED BUT NEVER FLAGGED, and that is a correction made after
    # seeing the first run condemn the whole terai. Every station it flagged on bias was a
    # terai city - Birgunj +64.7, Siddharthanagar +54.2, Janakpur +48.7, Dhangadhi +47.9 -
    # with GOOD CAMS correlation (rho 0.63-0.82) and neighbour agreement of 0.92-0.95.
    # They agree with each other and track the signal; what they disagree with is a 40 km
    # global model smoothing the Indo-Gangetic Plain, which is CAMS's limitation, not
    # theirs. Flagging it would have put a question mark over exactly the non-valley cities
    # that leave-one-city-out depends on. See cams_bias_ugm3 in the CSV to judge for
    # yourself.
    return metrics, reasons, verdict


def check_colocation(
    station_id: str,
    twins: list[str],
    stations: dict[str, dict],
    series: dict[str, dict[str, float]],
    config: dict,
) -> tuple[str, list[str], str]:
    """Decide whether two monitors at one point are one site or a coordinate error.

    THE NAMES CANNOT SETTLE THIS AND THE DATA CAN. The first version compared normalised
    names, which got both of the real cases wrong in opposite directions:

    * `Bagdol` and `Kathmandu Institute of Applied Sciences` read as different places, so
      it raised a collision - but over 5,432 overlapping hours they agree at Spearman
      **+0.9938**, higher than any genuine neighbour pair in the network (median +0.958).
      Two units on one roof: the institute hosts the monitor and Bagdol is the
      neighbourhood. No error.
    * `FHI-OU-05: Nayagaun Secondary School` and `FHI-OU-06: Semlar Health Post` both
      begin "FHI-OU-0", and over 2,645 hours they agree at only **+0.9292** - WORSE than
      typical stations kilometres apart - while claiming the identical point. One of them
      is misplaced.

    So: two sensors genuinely sharing a roof see the same air and must correlate nearly
    perfectly. If they do not, the shared coordinate is wrong. Names are kept only as a
    fallback when there is too little overlap to test.
    """
    rules = config.get("colocation", {})
    threshold = rules.get("same_site_spearman", 0.97)
    minimum = rules.get("min_overlap_hours", 100)
    own = series.get(station_id, {})
    mine = normalise_name(stations[station_id]["name"])
    worst: tuple[float | None, str, int] = (None, "", 0)

    for twin in twins:
        other = series.get(twin, {})
        shared = sorted(set(own) & set(other))
        if len(shared) < minimum:
            continue
        rho = spearman([own[h] for h in shared], [other[h] for h in shared])
        if rho is None:
            continue
        if worst[0] is None or rho < worst[0]:
            worst = (rho, twin, len(shared))

    if worst[0] is not None:
        rho, twin, n = worst
        if rho >= threshold:
            return (
                "same_site_two_instruments",
                [],
                "pass",
            )
        return (
            "coordinate_error",
            [
                f"shares a coordinate with {stations[twin]['name']} ({twin}) but agrees "
                f"with it at only rho = {rho:+.3f} over {n} hours - two sensors on one "
                f"roof cannot disagree this much, so one position is wrong, and distance "
                f"decides which station labels a photo"
            ],
            "suspect",
        )

    # Too little overlap to test: fall back on the names, and say that is what happened.
    if any(normalise_name(stations[t]["name"]) != mine for t in twins):
        return (
            "untested_different_names",
            [
                "shares a coordinate with a differently named place, and the two series "
                "overlap too little to test whether they see the same air"
            ],
            "suspect",
        )
    return ("untested_same_name", [], "pass")


# ---------------------------------------------------------------- coordinate sanity


def normalise_name(name: str) -> str:
    """A station's PLACE, with instrument codes stripped, for comparing co-located rows.

    Two rows at one point are either one site with two instruments (harmless) or the D49
    error, where a station carries another place's coordinates and therefore labels the
    wrong photos. Telling them apart means ignoring the unit code and comparing the place.

    The first version of this split on "-" and took the first word, which collapsed
    "FHI-OU-05: Nayagaun Secondary School" and "FHI-OU-06: Semlar Health Post" to "fhi" -
    hiding a real collision between two different places. So instead: drop anything in
    brackets, keep what follows a colon (the codes come before it), and compare the rest.

        "Tarakeswor (SC-14)-GD Labs"              -> "tarakeswor gd labs"
        "Tarakeswor (SC-15)- GD Labs"             -> "tarakeswor gd labs"   same site
        "FHI-OU-05: Nayagaun Secondary School"    -> "nayagaun secondary school"
        "FHI-OU-06: Semlar Health Post"           -> "semlar health post"   DIFFERENT
    """
    text = re.sub(r"\([^)]*\)", " ", name)
    if ":" in text:
        text = text.split(":", 1)[1]
    text = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return " ".join(text.split())


def check_coordinates(stations: dict[str, dict], config: dict) -> dict[str, dict]:
    """Duplicate positions and positions outside Nepal.

    D49 found `Bhaisipati, Kathmandu` shipping Nepalgunj's exact coordinates, and D20
    showed a few hundred metres decides which station labels a photo. Two monitors at the
    same point means at least one is in the wrong place.
    """
    rules = config["coordinates"]
    tolerance_km = rules["duplicate_tolerance_m"] / 1000.0
    bbox = rules["nepal_bbox"]
    found: dict[str, dict] = {station_id: {} for station_id in stations}
    located = [
        (station_id, float(s["latitude"]), float(s["longitude"]))
        for station_id, s in stations.items()
        if s["latitude"] and s["longitude"]
    ]
    for station_id, latitude, longitude in located:
        if not (bbox[0] <= longitude <= bbox[2] and bbox[1] <= latitude <= bbox[3]):
            found[station_id]["coord_outside_nepal"] = "yes"
        twins = [
            other
            for other, other_lat, other_lon in located
            if other != station_id
            and haversine_km(latitude, longitude, other_lat, other_lon) <= tolerance_km
        ]
        if twins:
            found[station_id]["coord_duplicate_of"] = ";".join(
                f"{stations[t]['name']} ({t})" for t in twins
            )
            found[station_id]["coord_twin_ids"] = ";".join(twins)
    return found


# ------------------------------------------------------------------------------- the run


WORST = {"pass": 0, "insufficient_data": 1, "suspect": 2, "fail": 3}


def run(
    config: dict,
    stations_path: Path = STATIONS_PATH,
    hourly_path: Path = HOURLY_PATH,
    out_path: Path = OUT_PATH,
    report_path: Path = REPORT_PATH,
    use_cams: bool = True,
    fetch: bool = False,
) -> int:
    stations = load_stations(stations_path)
    series, duplicates = load_series(hourly_path)
    print(f"Validating {len(stations)} stations against {sum(len(s) for s in series.values())} hourly readings")
    coordinates = check_coordinates(stations, config)
    cache_dir = Path(config["cams"]["cache_dir"])

    if fetch and config["cams"]["enabled"]:
        pending = [
            s
            for station_id, s in stations.items()
            if s["latitude"]
            and series.get(station_id)
            and not cams_cache_path(cache_dir, station_id).exists()
        ]
        print(f"Fetching CAMS for {len(pending)} station(s)")
        for index, station in enumerate(pending, start=1):
            hours = sorted(series[station["station_id"]])
            path = fetch_cams(station, hours[0], hours[-1], config, cache_dir)
            print(f"  [{index}/{len(pending)}] {station['name'][:36]:38} {'ok' if path else 'FAILED'}")
            time.sleep(config["cams"].get("request", {}).get("pause_seconds", 1.5))

    rows: list[dict] = []
    for station_id, station in stations.items():
        own = series.get(station_id, {})
        row = {column: "" for column in COLUMNS}
        row.update(
            station_id=station_id,
            name=station["name"],
            station_type=station["station_type"],
            provider=station["provider"],
            city=station["city"],
            region=station["region"],
            latitude=station["latitude"],
            longitude=station["longitude"],
            duplicate_hours=duplicates.get(station_id, 0),
        )
        reasons: list[str] = []
        verdict = "pass"

        metrics, found, this = check_internal(own, config)
        row.update(metrics)
        reasons += found
        verdict = max(verdict, this, key=lambda v: WORST[v])

        metrics, found, this = check_neighbours(station_id, stations, series, config)
        row.update(metrics)
        reasons += found
        verdict = max(verdict, this, key=lambda v: WORST[v])

        if use_cams and config["cams"]["enabled"] and own:
            metrics, found, this = check_cams(station_id, own, config, cache_dir)
            row.update(metrics)
            reasons += found
            verdict = max(verdict, this, key=lambda v: WORST[v])

        found_coords = dict(coordinates.get(station_id, {}))
        twin_ids = [t for t in found_coords.pop("coord_twin_ids", "").split(";") if t]
        row.update(found_coords)
        if twin_ids:
            classification, found, this = check_colocation(
                station_id, twin_ids, stations, series, config
            )
            row["coord_colocation"] = classification
            reasons += found
            verdict = max(verdict, this, key=lambda v: WORST[v])
        if row.get("coord_outside_nepal"):
            reasons.append("coordinates are outside Nepal")
            verdict = "fail"
        if duplicates.get(station_id):
            reasons.append(f"{duplicates[station_id]} duplicate hour(s) in the source data")

        row["verdict"] = verdict
        row["reasons"] = "; ".join(reasons)
        rows.append(row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    report = build_report(rows, config)
    report_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nWrote {out_path} and {report_path}")
    return 0


def build_report(rows: list[dict], config: dict) -> str:
    lines: list[str] = []
    add = lines.append
    add("=" * 86)
    add("STATION VALIDATION REPORT")
    add(f"generated {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}")
    add("=" * 86)
    add("")
    add("A REPORT, NOT AN EXCLUSION LIST. Adding a station to excluded_stations in")
    add("configs/label_station.yaml is a log.md decision taken with the user (CLAUDE.md).")
    add("")

    by_verdict: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_verdict[row["verdict"]].append(row)
    add("-" * 86)
    add("VERDICTS")
    add("-" * 86)
    for verdict in ("fail", "suspect", "insufficient_data", "pass"):
        group = by_verdict.get(verdict, [])
        hours = sum(int(r["n_hours"] or 0) for r in group)
        add(f"  {verdict:18} {len(group):>3} stations, {hours:>7} hourly readings")
    add("")

    for verdict, title in (
        ("fail", "FAILED - a defect no distance weighting can repair"),
        ("suspect", "SUSPECT - needs a human look at the station's own page"),
    ):
        group = sorted(by_verdict.get(verdict, []), key=lambda r: -int(r["n_hours"] or 0))
        if not group:
            continue
        add("-" * 86)
        add(f"{title} ({len(group)})")
        add("-" * 86)
        for row in group:
            add(f"  {row['name']} [{row['station_id']}]")
            add(
                f"    {row['station_type']}, {row['provider']}, {row['city']}/{row['region']}, "
                f"{row['n_hours']} hours, median {row['pm25_median']} ug/m3"
            )
            for reason in row["reasons"].split("; "):
                if reason:
                    add(f"    - {reason}")
            add("")

    add("-" * 86)
    add("THE THREE CHECKS, AND WHAT EACH CAN PROVE")
    add("-" * 86)
    add("  A internal   faults in the series alone (zeros, flatlines, artefact codes).")
    add("               Strongest: needs no reference to argue with.")
    add("  B neighbour  agreement with the median of stations within "
        f"{config['neighbour']['radius_km']:.0f} km.")
    add("               Caught Kalikasthan (D19). Blind to a whole cluster drifting.")
    add("  C CAMS       a ~40 km global model: cannot resolve the valley, so it only ever")
    add("               raises `suspect`. Catches a station ignoring the regional signal.")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--stations", type=Path, default=STATIONS_PATH)
    parser.add_argument("--hourly", type=Path, default=HOURLY_PATH)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    parser.add_argument("--fetch-cams", action="store_true", help="populate the CAMS cache first")
    parser.add_argument("--no-cams", action="store_true", help="skip the CAMS comparison")
    args = parser.parse_args()
    return run(
        load_config(args.config),
        args.stations,
        args.hourly,
        args.out,
        args.report,
        use_cams=not args.no_cams,
        fetch=args.fetch_cams,
    )


if __name__ == "__main__":
    sys.exit(main())
