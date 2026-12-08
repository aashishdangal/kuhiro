"""Fetch PM2.5 station data for Nepal: OpenAQ v3 hourly means + manual CSVs.

Implements docs/data_collection.md section 3.

Outputs (both in data/interim/, because they are cleaned, not raw):
    data/interim/stations.csv   one row per station, with station_type
    data/interim/aq_hourly.csv  one row per (station, hour), PM2.5 in ug/m3

Raw API pages are NOT kept for every request (plan 12.9). What is kept is the
station list as received, in data/raw/aqms/openaq/, so the station metadata we
classified from can be audited later.

The API key comes from the OPENAQ_API_KEY environment variable. It is never
written to any output file.

Usage:
    export OPENAQ_API_KEY=...
    python -m src.label.fetch_aq --config configs/collect_nepal.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

import yaml

from src.geo import in_bbox

STATIONS_PATH = Path("data/interim/stations.csv")
HOURLY_PATH = Path("data/interim/aq_hourly.csv")
RAW_SNAPSHOT_DIR = Path("data/raw/aqms/openaq")
#: One file per sensor, written the moment that sensor finishes. data/raw/ is
#: append-only, and a completed sensor never changes, so this is a safe checkpoint:
#: a crash costs the sensor in flight, not the whole run. Mirrors the Mapillary
#: cell cache. Delete nothing here to re-fetch - pass --refresh instead.
HOURS_CACHE_DIR = Path("data/raw/aqms/openaq/hours")
DEFAULT_CONFIG = Path("configs/collect_nepal.yaml")

STATION_COLUMNS = [
    "station_id", "name", "latitude", "longitude", "station_type",
    "provider", "city", "municipality", "region", "source",
    "first_hour_utc", "last_hour_utc", "n_hours",
]
HOURLY_COLUMNS = ["station_id", "hour_utc", "pm25", "n_sensors", "source"]

# Rough north-south bands. The valley box is handled separately by the caller.
TERAI_MAX_LAT = 27.0        # below this, the southern plains
HILLS_MAX_LAT = 29.0        # between: the hills; above: high mountains


# --------------------------------------------------------------------------
# Pure helpers (tested without any network)
# --------------------------------------------------------------------------

def classify_provider(provider: str, official_providers: list[str]) -> str:
    """Return "official" or "lowcost" for a provider name (plan 3, log.md D23).

    The default is "lowcost": a provider we do not recognise cannot earn a good
    tier. Being wrong in that direction costs us tier letters, not correctness.
    """
    text = (provider or "").strip().lower()
    if not text:
        return "lowcost"
    return "official" if any(key in text for key in official_providers) else "lowcost"


def region_for(latitude: float, valley_bbox: tuple[float, float, float, float],
               longitude: float) -> str:
    """Coarse region from latitude alone. FALLBACK ONLY - prefer classify_place.

    Nepal runs diagonally, so the terai spans 26.4 to 28.7 deg N and a latitude
    band misclassifies Birgunj (27.0, plains) as hills and Dhangadhi (28.7,
    plains) as hills. Used only when a station's name matches no known place.
    """
    if in_bbox(latitude, longitude, valley_bbox):
        return "valley"
    if latitude < TERAI_MAX_LAT:
        return "terai"
    if latitude < HILLS_MAX_LAT:
        return "hills"
    return "mountain"


def place_for_station(name: str, latitude: float | None, longitude: float | None,
                      valley_bbox: tuple[float, float, float, float],
                      places: dict) -> tuple[str, str, str]:
    """Return (city, region, municipality) for a station.

    `city` is the grouping key for leave-one-city-out, and **the whole Kathmandu
    Valley is ONE city group**, not three. Kathmandu, Lalitpur and Bhaktapur are a
    contiguous urban area in a single air basin: holding out Lalitpur while
    training on Kathmandu 5 km away would be near-duplicate air dressed up as a
    generalisation test. The municipality is kept separately for reporting
    within-valley variation, where it is informative rather than misleading.

    Outside the valley the city comes from keywords in the station name, because
    OpenAQ leaves `locality` empty for almost every Nepali station.
    """
    municipality, _ = classify_place(name, places)
    if (latitude is not None and longitude is not None
            and in_bbox(latitude, longitude, valley_bbox)):
        return "kathmandu_valley", "valley", municipality
    city, region = municipality, ""
    if city:
        region = (places.get(city) or {}).get("region", "")
    return city, region, municipality


def classify_place(name: str, places: dict) -> tuple[str, str]:
    """Return (city, region) for a station, from keywords in its name.

    OpenAQ leaves `locality` empty for almost every Nepali station, and city is
    the grouping key for leave-one-city-out, so it is recovered from the name.
    Keywords are matched longest-first so that "kathmandu university" (Dhulikhel)
    wins over the bare "kathmandu".
    """
    text = (name or "").lower()
    candidates: list[tuple[int, str, str]] = []
    for city, entry in (places or {}).items():
        for keyword in entry.get("keywords", []):
            if keyword.lower() in text:
                candidates.append((len(keyword), city, entry.get("region", "")))
    if not candidates:
        return "", ""
    _, city, region = max(candidates)
    return city, region


def floor_to_hour(stamp: str) -> str:
    """Round an ISO timestamp down to the hour, in UTC (plan 3 cleaning).

    Accepts a trailing Z or an explicit offset. A value with no timezone is
    rejected rather than guessed: guessing is how the UTC+05:45 bug gets in.
    """
    text = stamp.strip().replace("Z", "+00:00")
    moment = datetime.fromisoformat(text)
    if moment.tzinfo is None:
        raise ValueError(f"timestamp has no timezone: {stamp!r}")
    moment = moment.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
    return moment.strftime("%Y-%m-%dT%H:00:00Z")


#: Error codes that the US AirNow feed reports in the PM2.5 field as if they
#: were measurements. A plausibility range cannot catch these on its own,
#: because 985 sits inside any range wide enough to keep a real smoke episode:
#: Kathmandu genuinely reaches 300-400 ug/m3 in winter, so the ceiling has to
#: stay high. They are identified as codes rather than readings because the
#: value is *exactly* 985 every time it appears, it appears at two stations
#: 3.55 km apart in scattered months across nine years, and the surrounding
#: hours do not support it - one case runs 48, 985, 44 in consecutive hourly
#: means, which no real aerosol can do. Evidence and counts: log.md D42.
SENTINEL_PM25 = frozenset({-999.0, 985.0})


def usable_pm25(value: Any, min_pm25: float, max_pm25: float,
                sentinels: frozenset[float] = SENTINEL_PM25) -> float | None:
    """Return the value as a float if it is a plausible PM2.5 reading, else None."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:                      # NaN compares unequal to itself
        return None
    if number in sentinels:
        return None
    if number < min_pm25 or number > max_pm25:
        return None
    return number


def average_station_hours(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Collapse to one value per (station, hour), averaging several sensors.

    A station with two PM2.5 sensors reports twice an hour; the plan says keep
    one value and average (3). `n_sensors` records how many went into it, so a
    single-sensor hour can be told apart from an averaged one later.
    """
    buckets: dict[tuple[str, str], list[float]] = {}
    sources: dict[tuple[str, str], str] = {}
    for row in rows:
        key = (row["station_id"], row["hour_utc"])
        buckets.setdefault(key, []).append(float(row["pm25"]))
        sources[key] = row.get("source", "")
    out: list[dict[str, str]] = []
    for (station_id, hour), values in sorted(buckets.items()):
        out.append({
            "station_id": station_id,
            "hour_utc": hour,
            "pm25": f"{sum(values) / len(values):.2f}",
            "n_sensors": str(len(values)),
            "source": sources[(station_id, hour)],
        })
    return out


def drop_isolated_spikes(rows: list[dict[str, str]], floor: float, ratio: float,
                         gap_hours: int = 6) -> tuple[list[dict[str, str]], list[dict]]:
    """Remove single hours that jump far above both neighbours and fall straight back.

    An hourly mean PM2.5 cannot rise tenfold and return within an hour: aerosol
    mass in a boundary layer has nowhere to go that fast. A real episode is
    *sustained*, so its neighbouring hours are high too and the ratio below stays
    small. That asymmetry is the whole rule - it keeps peaks and drops glitches.

    Two guards matter as much as the ratio:

    * `floor` ignores near-zero noise. A station reading 0.0, 1.7, 0.0 has a
      ratio of 169 and means nothing; without a floor it would dominate.
    * both neighbours must exist within `gap_hours`. An hour at the edge of a
      data gap is never judged, because one neighbour cannot establish what is
      normal. That errs toward keeping data.

    `gap_hours` is 6 rather than 3 because the station feeds are full of short
    gaps, and a bad hour sitting in one escapes a narrow window: Embassy read
    27, (gap), 550, (gap), 18 on 2017-09-25 and survived a 3 h window, then
    labelled 63 photos as the dirtiest air in the dataset. Widening to 6 h
    catches four such hours and then *saturates* - 8 h and 12 h find nothing
    more - which is why 6 is not an arbitrary dial. Consecutive high hours are
    safe at any window, because each one's neighbour is the other.

    Even where such a spike is a real hyper-local plume rather than a fault, it
    is still the wrong label for a photo of regional haze, so dropping it is
    defensible on both readings. Evidence, and why these are read as a morning
    calibration artefact: log.md D43.

    Returns (kept rows, dropped records) so the caller can report what went.
    """
    by_station: dict[str, dict[str, float]] = defaultdict(dict)
    for row in rows:
        by_station[row["station_id"]][row["hour_utc"]] = float(row["pm25"])

    def neighbour(series: dict[str, float], hour: str, back: bool) -> float | None:
        moment = datetime.strptime(hour, "%Y-%m-%dT%H:00:00Z").replace(tzinfo=timezone.utc)
        for step in range(1, gap_hours + 1):
            delta = timedelta(hours=-step if back else step)
            key = (moment + delta).strftime("%Y-%m-%dT%H:00:00Z")
            if key in series:
                return series[key]
        return None

    dropped: list[dict] = []
    spikes: set[tuple[str, str]] = set()
    for station_id, series in by_station.items():
        for hour, value in series.items():
            if value < floor:
                continue
            before = neighbour(series, hour, True)
            after = neighbour(series, hour, False)
            if before is None or after is None:
                continue
            baseline = max(before, after)
            if baseline > 0 and value >= ratio * baseline:
                spikes.add((station_id, hour))
                dropped.append({"station_id": station_id, "hour_utc": hour,
                                "pm25": value, "before": before, "after": after})

    kept = [r for r in rows if (r["station_id"], r["hour_utc"]) not in spikes]
    return kept, sorted(dropped, key=lambda d: -d["pm25"])


def summarise_coverage(hourly: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    """Per-station first hour, last hour and count, for the station table.

    The plan warns that stations outside Kathmandu have gaps and short
    histories, and asks for hours of data per station (3).
    """
    seen: dict[str, list[str]] = {}
    for row in hourly:
        seen.setdefault(row["station_id"], []).append(row["hour_utc"])
    return {
        station_id: {
            "first_hour_utc": min(hours),
            "last_hour_utc": max(hours),
            "n_hours": str(len(hours)),
        }
        for station_id, hours in seen.items()
    }


def month_starts(start: datetime, end: datetime) -> Iterator[tuple[datetime, datetime]]:
    """Yield (from, to) pairs one month long, to keep each request small."""
    cursor = start.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    while cursor < end:
        nxt = (cursor + timedelta(days=32)).replace(day=1)
        yield max(cursor, start), min(nxt, end)
        cursor = nxt


# --------------------------------------------------------------------------
# Manual CSVs
# --------------------------------------------------------------------------

def read_extra_csvs(directory: Path, min_pm25: float, max_pm25: float
                    ) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Read hand-downloaded station CSVs (plan 3).

    Expected columns: station_id, lat, lon, hour_utc, pm25, and optionally
    station_type. Returns (station rows, hourly rows). Missing directory is not
    an error: manual data is optional.
    """
    stations: dict[str, dict[str, str]] = {}
    hourly: list[dict[str, str]] = []
    if not directory.exists():
        return [], []
    for path in sorted(directory.glob("*.csv")):
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                station_id = (row.get("station_id") or "").strip()
                value = usable_pm25(row.get("pm25"), min_pm25, max_pm25)
                if not station_id or value is None:
                    continue
                stations.setdefault(station_id, {
                    "station_id": station_id,
                    "name": (row.get("name") or station_id).strip(),
                    "latitude": (row.get("lat") or "").strip(),
                    "longitude": (row.get("lon") or "").strip(),
                    "station_type": (row.get("station_type") or "lowcost").strip(),
                    "provider": f"manual:{path.name}",
                    "city": (row.get("city") or "").strip(),
                    "region": "",
                    "source": "manual_csv",
                })
                hourly.append({
                    "station_id": station_id,
                    "hour_utc": floor_to_hour(row["hour_utc"]),
                    "pm25": f"{value:.2f}",
                    "source": "manual_csv",
                })
    return list(stations.values()), hourly


# --------------------------------------------------------------------------
# OpenAQ
# --------------------------------------------------------------------------

class RateLimiter:
    """Sleep just enough to stay under a requests-per-minute budget."""

    def __init__(self, per_minute: int, sleep: Callable[[float], None] = time.sleep) -> None:
        self.interval = 60.0 / max(per_minute, 1)
        self._sleep = sleep
        self._last = 0.0

    def wait(self) -> None:
        now = time.monotonic()
        gap = self.interval - (now - self._last)
        if gap > 0:
            self._sleep(gap)
        self._last = time.monotonic()


def _get_json(url: str, params: dict, headers: dict, limiter: RateLimiter,
              attempts: int = 5) -> dict:
    """GET with rate limiting and retries on 429 or a transient failure."""
    import requests                      # imported here so tests need no network stack

    for attempt in range(attempts):
        limiter.wait()
        try:
            response = requests.get(url, params=params, headers=headers, timeout=60)
        except requests.exceptions.RequestException as error:
            # A dropped Wi-Fi link, a router reboot or an ISP blip raises here. This
            # used to escape and kill a multi-hour run outright, which on an
            # unattended overnight fetch meant losing everything.
            wait = 2 ** attempt
            print(f"    network error ({type(error).__name__}), retrying in {wait}s")
            time.sleep(wait)
            continue
        if response.status_code == 429:
            wait = float(response.headers.get("Retry-After", 2 ** attempt))
            print(f"    rate limited, waiting {wait:.0f}s")
            time.sleep(wait)
            continue
        if response.status_code >= 500:
            time.sleep(2 ** attempt)
            continue
        response.raise_for_status()
        return response.json()
    raise RuntimeError(f"giving up on {url} after {attempts} attempts")


def find_country_id(countries: list[dict], code: str) -> int | None:
    """Find OpenAQ's internal country id from an ISO 3166-1 alpha-2 code.

    OpenAQ's numeric ids are not published, and they are not stable enough to
    hardcode confidently, so the code ("NP") is the thing we keep in the config
    and the id is looked up.
    """
    wanted = (code or "").strip().upper()
    for country in countries:
        if str(country.get("code", "")).strip().upper() == wanted:
            return int(country["id"])
    return None


def resolve_country_id(config: dict, limiter: RateLimiter) -> int:
    """Return the configured country id, looking it up from the code if needed."""
    settings = config["stations"]
    pinned = settings.get("openaq_country_id")
    if pinned:
        return int(pinned)
    code = settings.get("openaq_country_code", "NP")
    payload = _get_json(f"{settings['openaq_base']}/countries",
                        {"limit": 1000}, {"X-API-Key": _api_key()}, limiter)
    countries = payload.get("results", [])
    country_id = find_country_id(countries, code)
    if country_id is None:
        raise SystemExit(
            f"OpenAQ has no country with code {code!r} ({len(countries)} countries "
            "listed). Check the code, or pin openaq_country_id in the config."
        )
    print(f"  resolved country {code} -> openaq_country_id {country_id} "
          f"(pin it in the config to skip this lookup)")
    return country_id


def fetch_locations(config: dict, limiter: RateLimiter) -> list[dict]:
    """All Nepali locations with a PM2.5 sensor, paginated (plan 3)."""
    settings = config["stations"]
    headers = {"X-API-Key": _api_key()}
    country_id = resolve_country_id(config, limiter)
    results: list[dict] = []
    page = 1
    while True:
        payload = _get_json(
            f"{settings['openaq_base']}/locations",
            {"countries_id": country_id, "limit": 1000, "page": page},
            headers, limiter,
        )
        batch = payload.get("results", [])
        results.extend(batch)
        if len(batch) < 1000:
            break
        page += 1
    RAW_SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%M%SZ")
    snapshot = RAW_SNAPSHOT_DIR / f"locations_{stamp}.json"
    snapshot.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"  {len(results)} locations; station metadata snapshot -> {snapshot}")
    return results


def pm25_sensors(locations: list[dict]) -> list[dict[str, Any]]:
    """Pull out the PM2.5 sensors, with their station's position and provider."""
    out: list[dict[str, Any]] = []
    for location in locations:
        coords = location.get("coordinates") or {}
        provider = (location.get("provider") or {}).get("name", "")
        for sensor in location.get("sensors", []):
            name = ((sensor.get("parameter") or {}).get("name") or "").lower()
            if name != "pm25":
                continue
            out.append({
                "sensor_id": sensor.get("id"),
                "station_id": str(location.get("id")),
                "name": location.get("name") or "",
                "latitude": coords.get("latitude"),
                "longitude": coords.get("longitude"),
                "provider": provider,
                "city": location.get("locality") or "",
            })
    return out


def fetch_sensor_hours(sensor_id: int, start: datetime, end: datetime,
                       config: dict, limiter: RateLimiter) -> list[dict]:
    """Hourly means for one sensor over a window, paginated (plan 3)."""
    settings = config["stations"]
    headers = {"X-API-Key": _api_key()}
    rows: list[dict] = []
    for window_start, window_end in month_starts(start, end):
        page = 1
        while True:
            payload = _get_json(
                f"{settings['openaq_base']}/sensors/{sensor_id}/hours",
                {
                    "datetime_from": window_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "datetime_to": window_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "limit": 1000,
                    "page": page,
                },
                headers, limiter,
            )
            batch = payload.get("results", [])
            rows.extend(batch)
            if len(batch) < 1000:
                break
            page += 1
    return rows


def _api_key() -> str:
    key = os.environ.get("OPENAQ_API_KEY", "").strip()
    if not key:
        raise SystemExit(
            "OPENAQ_API_KEY is not set. Put it in .env and export it; it is never "
            "written to a file by this script."
        )
    return key


def _reading_hour(row: dict) -> str | None:
    """Pull the UTC hour out of an OpenAQ hours row, whatever shape it has."""
    period = row.get("period") or {}
    for block in (period.get("datetimeFrom"), row.get("datetime")):
        if isinstance(block, dict):
            for key in ("utc", "datetime"):
                if block.get(key):
                    return floor_to_hour(block[key])
        elif isinstance(block, str) and block:
            return floor_to_hour(block)
    return None


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

def write_csv(path: Path, columns: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in columns})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--stations-out", type=Path, default=STATIONS_PATH)
    parser.add_argument("--hourly-out", type=Path, default=HOURLY_PATH)
    parser.add_argument("--skip-openaq", action="store_true",
                        help="use only the manual CSVs (no network, no API key)")
    parser.add_argument("--locations-only", action="store_true",
                        help="list the stations and stop, without fetching any history. "
                             "Takes seconds instead of an hour; run this first.")
    parser.add_argument("--refresh", action="store_true",
                        help="re-fetch sensors even if a checkpoint exists")
    parser.add_argument("--only-station", action="append", default=[],
                        help="fetch history for this station_id only (repeatable)")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    settings = config["stations"]
    valley = tuple(config["area"]["kathmandu_valley_bbox"])
    min_pm25, max_pm25 = settings["min_pm25"], settings["max_pm25"]
    start = datetime.fromisoformat(config["dates"]["start"]).replace(tzinfo=timezone.utc)
    end_text = config["dates"]["end"]
    end = (datetime.fromisoformat(end_text).replace(tzinfo=timezone.utc)
           if end_text else datetime.now(timezone.utc))

    stations: list[dict[str, str]] = []
    hourly: list[dict[str, str]] = []

    if not args.skip_openaq:
        limiter = RateLimiter(settings["requests_per_minute"])
        print("Fetching OpenAQ locations...")
        sensors = pm25_sensors(fetch_locations(config, limiter))
        print(f"  {len(sensors)} PM2.5 sensors")
        by_station: dict[str, dict[str, Any]] = {}
        for sensor in sensors:
            by_station.setdefault(sensor["station_id"], sensor)
        wanted = set(args.only_station)
        if wanted:
            sensors = [s for s in sensors if s["station_id"] in wanted]
            print(f"  limited to {len(sensors)} sensors at {len(wanted)} station(s)")
        if args.locations_only:
            print("  --locations-only: stopping before any history is fetched")
            sensors_to_fetch: list[dict[str, Any]] = []
        else:
            sensors_to_fetch = sensors
            months = max(1, round((end - start).days / 30.4))
            print(f"  fetching ~{months} months for each of {len(sensors_to_fetch)} sensors "
                  f"at {settings['requests_per_minute']}/min: expect roughly "
                  f"{max(1, months * len(sensors_to_fetch) * 60 // (settings['requests_per_minute'] * 60))} min")
        HOURS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cached = 0
        for n, sensor in enumerate(sensors_to_fetch, start=1):
            checkpoint = HOURS_CACHE_DIR / f"sensor_{sensor['sensor_id']}.jsonl"
            if checkpoint.exists() and not args.refresh:
                rows = [json.loads(line) for line in
                        checkpoint.read_text(encoding="utf-8").splitlines() if line.strip()]
                hourly.extend(rows)
                cached += 1
                continue
            print(f"  [{n}/{len(sensors_to_fetch)}] sensor {sensor['sensor_id']} "
                  f"({sensor['name'][:40]})")
            before = len(hourly)
            for row in fetch_sensor_hours(sensor["sensor_id"], start, end, config, limiter):
                hour = _reading_hour(row)
                value = usable_pm25(row.get("value"), min_pm25, max_pm25)
                if hour is None or value is None:
                    continue
                hourly.append({
                    "station_id": sensor["station_id"],
                    "hour_utc": hour,
                    "pm25": f"{value:.2f}",
                    "source": "openaq",
                })
            # Written only once the sensor has finished, so a half-fetched sensor is
            # never mistaken for a complete one on the next run.
            checkpoint.write_text(
                "".join(json.dumps(row) + "\n" for row in hourly[before:]),
                encoding="utf-8")
        if cached:
            print(f"  {cached} sensor(s) already cached in {HOURS_CACHE_DIR}, skipped")
        places = settings.get("places") or {}
        for station_id, sensor in by_station.items():
            latitude, longitude = sensor["latitude"], sensor["longitude"]
            city, region, municipality = place_for_station(
                sensor["name"], latitude, longitude, valley, places)
            if not city and sensor["city"]:
                city = sensor["city"]          # trust OpenAQ's locality when it has one
            if not region and latitude is not None and longitude is not None:
                region = region_for(latitude, valley, longitude)
            stations.append({
                "station_id": station_id,
                "name": sensor["name"],
                "latitude": "" if latitude is None else f"{latitude:.6f}",
                "longitude": "" if longitude is None else f"{longitude:.6f}",
                "station_type": classify_provider(sensor["provider"],
                                                  settings["official_providers"]),
                "provider": sensor["provider"],
                "city": city,
                "municipality": municipality,
                "region": region,
                "source": "openaq",
            })

    extra_stations, extra_hourly = read_extra_csvs(
        Path(settings["extra_aq_dir"]), min_pm25, max_pm25)
    if extra_stations:
        print(f"Manual CSVs: {len(extra_stations)} stations, {len(extra_hourly)} readings")
    for station in extra_stations:
        try:
            station["region"] = region_for(
                float(station["latitude"]), valley, float(station["longitude"]))
        except ValueError:
            station["region"] = ""
    stations += extra_stations
    hourly += extra_hourly

    hourly = average_station_hours(hourly)
    hourly, spikes = drop_isolated_spikes(
        hourly, settings["spike_floor_pm25"], settings["spike_ratio"],
        settings["spike_gap_hours"])
    if spikes:
        print(f"\nDropped {len(spikes)} isolated spikes (log.md D43). Largest:")
        for record in spikes[:5]:
            print(f"    {record['before']:.0f} -> {record['pm25']:.0f} -> "
                  f"{record['after']:.0f}   station {record['station_id']} "
                  f"{record['hour_utc']}")
    coverage = summarise_coverage(hourly)
    for station in stations:
        station.update(coverage.get(station["station_id"],
                                    {"first_hour_utc": "", "last_hour_utc": "", "n_hours": "0"}))

    write_csv(args.stations_out, STATION_COLUMNS, stations)
    write_csv(args.hourly_out, HOURLY_COLUMNS, hourly)

    official = sum(1 for s in stations if s["station_type"] == "official")
    print(f"\nWrote {args.stations_out}: {len(stations)} stations "
          f"({official} official, {len(stations) - official} lowcost)")
    print(f"Wrote {args.hourly_out}: {len(hourly)} station-hours")
    if args.locations_only:
        print("  (no history fetched: --locations-only. Re-run without it when the "
              "station list looks right.)")
    if not official:
        print("  WARNING: no official station recognised. Every label will be tier L "
              "(log.md D23). Check the provider names in the station table.")
    unplaced = [s["name"] for s in stations if not s["city"]]
    if unplaced:
        print(f"  WARNING: {len(unplaced)} stations have no city, so they cannot join a "
              f"leave-one-city-out split. Add keywords to `places` in the config:")
        for name in unplaced[:10]:
            print(f"    {name[:60]}")
    cities = sorted({s["city"] for s in stations if s["city"]})
    print(f"  {len(cities)} city groups for leave-one-city-out: {', '.join(cities)}")
    for station in sorted(stations, key=lambda s: -int(s["n_hours"]))[:10]:
        print(f"    {station['n_hours']:>7} h  {station['station_type']:<8} "
              f"{station['region']:<8} {station['name'][:45]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
