"""Every PM2.5 label source behind one interface, so any photo can be matched to all of them.

A photo is a place and an instant. Each source can offer a reading near that place and that
instant, and they differ in every way that matters: station quality, distance, temporal
resolution, units, and which years they cover. This module makes them comparable by turning
each into a list of `Candidate`s; `src/label/match_all.py` then picks between them.

The five sources, and what each is actually worth (log.md D52; doenv_hourly D94):

| source | resolution | units | stations | covers |
|---|---|---|---|---|
| `openaq_hourly` | hourly mean | native ug/m3 | official + low-cost, published coords | 2017 -> now |
| `aqicn_log` | 30-min instantaneous | **inverted from a US AQI integer** | low-cost only | 2026-10-29 -> now |
| `doenv_realtime` | **~10-minute** | native ug/m3 | **official DoENV**, published coords | 2018-12-31 -> 2020-05-09 |
| `doenv_hourly` | hourly mean (NPT hour) | native ug/m3 | **official DoENV**, sent on request (D90) | 2021 -> 2025 |
| `doenv_daily` | **daily mean** | native ug/m3 | official DoENV, many geocoded +/-1-2 km | 2017 -> 2024 |

Two sources are deliberately *not* equivalent to the others:

* `aqicn_log` reports a US AQI integer, which is inverted back to ug/m3. The inversion is
  lossy (it carries a rounding half-width) and which breakpoint table aqicn uses is still
  unverified (D18). It is the weakest source on units, and it is the only one with no
  official station at all.
* `doenv_daily` substitutes a day's mean for an hour, which D45 measured at ~15.2 ug/m3
  MAE (16.0 at the afternoon hours photos cluster in) against a median valley label of
  28.0. It is a declared weaker tier that must never be pooled with sub-daily labels.

Each adapter answers one question - "what readings do you have near this point and this
instant?" - and answers it honestly, including the fields that let a reader distrust it:
station type, distance, time gap, geocode precision, and whether the units were converted.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.geo import haversine_km

NEPAL_OFFSET = timedelta(hours=5, minutes=45)

#: Temporal class, used by the chooser. "sub_daily" covers instantaneous and hourly alike:
#: both sit inside the photo's own hour, and the measured difference between them is small
#: next to the ~15 ug/m3 cost of substituting a daily mean (D45).
SUB_DAILY = "sub_daily"
DAILY = "daily"


@dataclass
class Candidate:
    """One source's offer of a label for one photo, with everything needed to judge it."""

    source: str                  # which adapter produced this
    pm25_ugm3: float
    resolution: str              # instant | hourly | daily
    temporal_class: str          # SUB_DAILY or DAILY
    station_id: str
    station_name: str
    station_type: str            # official | lowcost
    provider: str
    distance_km: float
    reading_time_utc: str        # the reading's own timestamp, or the local date if daily
    time_gap_min: float | None   # signed, photo -> reading; None for a daily mean
    native_units: bool           # False when the value was converted from an AQI index
    match_basis: str             # same_clock_hour, adjacent_hour, nearest_reading, same_day
    notes: dict[str, str] = field(default_factory=dict)

    @property
    def abs_gap_min(self) -> float:
        """Absolute time gap, with a daily mean treated as the worst case in its class."""
        return abs(self.time_gap_min) if self.time_gap_min is not None else 12 * 60.0


def parse_utc(stamp: str) -> datetime:
    """Parse an ISO 8601 timestamp ending in Z into an aware UTC datetime."""
    return datetime.fromisoformat(stamp.replace("Z", "+00:00"))


def nepal_local_date(moment: datetime) -> str:
    """Return the Nepal-local calendar date of a UTC instant.

    Nepal is UTC+05:45. A photo at 19:00 UTC is already the next day locally, and a daily
    mean is published against the local date, so this conversion decides which day's mean
    a photo belongs to. The 45 minutes is the classic bug in this project.
    """
    return (moment + NEPAL_OFFSET).strftime("%Y-%m-%d")


def floor_hour(moment: datetime) -> str:
    """Return the UTC clock hour containing `moment`, as the hourly tables spell it."""
    return moment.strftime("%Y-%m-%dT%H:00:00Z")


def shift_hour(hour: str, hours: int) -> str:
    """Return `hour` moved by `hours`, keeping the table's format."""
    return (parse_utc(hour) + timedelta(hours=hours)).strftime("%Y-%m-%dT%H:00:00Z")


def hour_midpoint(hour: str) -> datetime:
    """Return the midpoint of an hourly mean: the instant it is centred on."""
    return parse_utc(hour) + timedelta(minutes=30)


# --- station tables ---------------------------------------------------------------


@dataclass
class Station:
    """A monitoring station, however it was positioned."""

    station_id: str
    name: str
    latitude: float
    longitude: float
    station_type: str
    provider: str
    notes: dict[str, str] = field(default_factory=dict)


def load_station_table(path: Path, id_column: str = "station_id") -> dict[str, Station]:
    """Read any of our station CSVs into {station_id: Station}.

    A station with no usable coordinates is skipped: without a position there is no
    distance, and without a distance no tier can be defended.
    """
    stations: dict[str, Station] = {}
    if not path.exists():
        return stations
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                latitude = float(row["latitude"])
                longitude = float(row["longitude"])
            except (ValueError, KeyError, TypeError):
                continue
            notes = {
                key: row[key]
                for key in ("coord_source", "geocode_precision", "time_resolution",
                            "geocode_corroborated_km")
                if key in row and row[key]
            }
            stations[row[id_column]] = Station(
                station_id=row[id_column],
                name=(row.get("name") or "").strip(),
                latitude=latitude,
                longitude=longitude,
                station_type=(row.get("station_type") or "lowcost").strip() or "lowcost",
                provider=(row.get("provider") or "").strip(),
                notes=notes,
            )
    return stations


def in_range(
    stations: dict[str, Station],
    latitude: float,
    longitude: float,
    max_km: float,
    excluded_ids: set[str],
    excluded_names: set[str],
) -> list[tuple[float, Station]]:
    """Return (distance, station) for eligible stations within `max_km`, nearest first.

    Exclusions are applied *before* ordering, so a blocklisted station can never be chosen
    by being nearest (log.md D51).
    """
    found: list[tuple[float, Station]] = []
    for station in stations.values():
        if station.station_id in excluded_ids or station.name in excluded_names:
            continue
        distance = haversine_km(latitude, longitude, station.latitude, station.longitude)
        if distance <= max_km:
            found.append((distance, station))
    found.sort(key=lambda pair: pair[0])
    return found


# --- the adapters -----------------------------------------------------------------


class OpenAQHourly:
    """Hourly means in native ug/m3, from `src.label.fetch_aq`.

    The broadest source we have: 92 stations, official and low-cost, published
    coordinates, and the only one covering both the Mapillary years and today.
    """

    name = "openaq_hourly"

    def __init__(self, stations_path: Path, hourly_path: Path) -> None:
        self.stations = load_station_table(stations_path)
        self.series: dict[str, dict[str, dict[str, str]]] = {}
        if hourly_path.exists():
            with hourly_path.open(newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if not row["pm25"]:
                        continue
                    self.series.setdefault(row["station_id"], {})[row["hour_utc"]] = row

    def candidates(
        self, latitude: float, longitude: float, taken_at: datetime, settings: dict,
        excluded_ids: set[str], excluded_names: set[str],
    ) -> list[Candidate]:
        photo_hour = floor_hour(taken_at)
        hours = [(photo_hour, "same_clock_hour")]
        if settings.get("allow_adjacent_hour", True):
            hours += [(shift_hour(photo_hour, -1), "adjacent_hour"),
                      (shift_hour(photo_hour, 1), "adjacent_hour")]

        out: list[Candidate] = []
        for distance, station in in_range(
            self.stations, latitude, longitude, settings["max_distance_km"],
            excluded_ids, excluded_names,
        ):
            series = self.series.get(station.station_id, {})
            for hour, basis in hours:
                row = series.get(hour)
                if row is None:
                    continue
                gap = (hour_midpoint(hour) - taken_at).total_seconds() / 60.0
                out.append(Candidate(
                    source=self.name, pm25_ugm3=float(row["pm25"]), resolution="hourly",
                    temporal_class=SUB_DAILY, station_id=station.station_id,
                    station_name=station.name, station_type=station.station_type,
                    provider=station.provider, distance_km=distance,
                    reading_time_utc=hour, time_gap_min=gap, native_units=True,
                    match_basis=basis,
                    notes={"n_sensors": row.get("n_sensors", "")},
                ))
                break  # one offer per station: the photo's own hour if it has it
        return out


class AqicnLog:
    """30-minute instantaneous readings from the `aqi-logger` repo, inverted from US AQI.

    The weakest source on units: the value reaching us is an integer index, so inverting it
    returns a band rather than a measurement, and which EPA table aqicn used is unverified
    (D18). Every station in it is low-cost. Kept because it is independent of OpenAQ, which
    is what makes it useful as a cross-check (D51).
    """

    name = "aqicn_log"

    def __init__(self, measurements_path: Path) -> None:
        self.stations: dict[str, Station] = {}
        self.readings: dict[str, list[tuple[datetime, dict[str, str]]]] = {}
        if not measurements_path.exists():
            return
        with measurements_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if not row["pm25_ugm3"]:
                    continue
                try:
                    latitude, longitude = float(row["latitude"]), float(row["longitude"])
                except ValueError:
                    continue
                self.stations.setdefault(row["station_id"], Station(
                    station_id=row["station_id"], name=row["station"],
                    latitude=latitude, longitude=longitude,
                    station_type="lowcost", provider=row.get("source", "aqicn"),
                ))
                self.readings.setdefault(row["station_id"], []).append(
                    (parse_utc(row["reading_time_utc"]), row)
                )
        for rows in self.readings.values():
            rows.sort(key=lambda pair: pair[0])

    def candidates(
        self, latitude: float, longitude: float, taken_at: datetime, settings: dict,
        excluded_ids: set[str], excluded_names: set[str],
    ) -> list[Candidate]:
        out: list[Candidate] = []
        for distance, station in in_range(
            self.stations, latitude, longitude, settings["max_distance_km"],
            excluded_ids, excluded_names,
        ):
            rows = self.readings.get(station.station_id, [])
            if not rows:
                continue
            moment, row = min(rows, key=lambda pair: abs((pair[0] - taken_at).total_seconds()))
            gap = (moment - taken_at).total_seconds() / 60.0
            if abs(gap) > settings["max_time_gap_min"]:
                continue
            if settings.get("exclude_censored", True) and row.get("aqi_censored") == "true":
                continue
            out.append(Candidate(
                source=self.name, pm25_ugm3=float(row["pm25_ugm3"]), resolution="instant",
                temporal_class=SUB_DAILY, station_id=station.station_id,
                station_name=station.name, station_type="lowcost",
                provider=station.provider, distance_km=distance,
                reading_time_utc=row["reading_time_utc"], time_gap_min=gap,
                native_units=False, match_basis="nearest_reading",
                notes={"pm25_ugm3_halfwidth": row.get("pm25_ugm3_halfwidth", ""),
                       "breakpoint_table": row.get("breakpoint_table", ""),
                       "pm25_aqi": row.get("pm25_aqi", "")},
            ))
        return out


class DoenvRealtime:
    """~10-minute official DoENV readings, scraped by Open Data Nepal (log.md D49).

    The best-quality source we hold, and the narrowest: official stations, published
    coordinates, native ug/m3, finer than hourly - but only **2018-12-31 to 2020-05-09**.
    Useless for photos taken now; the right label for Mapillary frames from that window,
    which is where our non-valley coverage lives.

    Nothing consumed this before (D49 left it unbuilt). Station names in the CSVs are
    abbreviated ("DHM, Pkr"), so they are mapped onto the station table through the config's
    `station_aliases`.
    """

    name = "doenv_realtime"

    def __init__(
        self, directory: Path, stations: dict[str, Station], aliases: dict[str, str],
    ) -> None:
        self.stations: dict[str, Station] = {}
        self.readings: dict[str, list[tuple[datetime, float]]] = {}
        if not directory.exists():
            return

        by_name = {station.name: station for station in stations.values()}
        for path in sorted(directory.glob("*.csv")):
            if path.name == "ckan_package_show.json":
                continue
            with path.open(newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    # The published header carries a trailing space on this column.
                    pollutant = (row.get("particulate_matter ")
                                 or row.get("particulate_matter") or "").strip()
                    if pollutant != "PM2.5" or not (row.get("value") or "").strip():
                        continue
                    raw_name = (row.get("station") or "").strip()
                    resolved = aliases.get(raw_name, raw_name)
                    station = by_name.get(resolved)
                    if station is None:
                        continue  # cannot be positioned, so it cannot label anything
                    key = station.station_id
                    self.stations[key] = station
                    try:
                        self.readings.setdefault(key, []).append(
                            (parse_utc(row["datetime"]), float(row["value"]))
                        )
                    except (ValueError, KeyError):
                        continue
        for rows in self.readings.values():
            rows.sort(key=lambda pair: pair[0])

    def candidates(
        self, latitude: float, longitude: float, taken_at: datetime, settings: dict,
        excluded_ids: set[str], excluded_names: set[str],
    ) -> list[Candidate]:
        out: list[Candidate] = []
        for distance, station in in_range(
            self.stations, latitude, longitude, settings["max_distance_km"],
            excluded_ids, excluded_names,
        ):
            rows = self.readings.get(station.station_id, [])
            if not rows:
                continue
            moment, value = min(
                rows, key=lambda pair: abs((pair[0] - taken_at).total_seconds())
            )
            gap = (moment - taken_at).total_seconds() / 60.0
            if abs(gap) > settings["max_time_gap_min"]:
                continue
            out.append(Candidate(
                source=self.name, pm25_ugm3=value, resolution="instant",
                temporal_class=SUB_DAILY, station_id=station.station_id,
                station_name=station.name, station_type=station.station_type,
                provider=station.provider or "Department of Environment Nepal",
                distance_km=distance,
                reading_time_utc=moment.strftime("%Y-%m-%dT%H:%M:%SZ"),
                time_gap_min=gap, native_units=True, match_basis="nearest_reading",
                notes={k: v for k, v in station.notes.items()},
            ))
        return out


class DoenvHourly:
    """Hourly official DoENV means, 2021-2025, sent by DoENV on request (log.md D90).

    Built by `src.label.doenv_hourly` into `data/interim/aq_doenv_hourly.csv`. Same
    stations and coordinates as `doenv_daily`, but hourly, so where it has data it removes
    the ~15 ug/m3 cost of a daily mean (D45) at the same official tier.

    **The averaging hour is an NPT hour**, so it starts at :15 past a UTC hour (NPT 08:00 =
    02:15 UTC). The reading whose NPT hour contains the photo is matched as
    `same_clock_hour`: it is this source's best case, exactly as for an OpenAQ hourly mean,
    and `match_all.tier_for` scores it with zero gap. Neighbouring hours are a fallback,
    used only when the station has no value for the photo's own hour.

    Stations whose coordinates are only a town or district guess can be skipped through
    `skip_geocode_precision`: a tier-A claim of "official within 2 km" means nothing if
    the station's own position is uncertain by more than that.
    """

    name = "doenv_hourly"

    def __init__(self, hourly_path: Path, stations: dict[str, Station]) -> None:
        self.stations: dict[str, Station] = {}
        self.series: dict[str, dict[datetime, float]] = {}
        if not hourly_path.exists():
            return
        with hourly_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                station = stations.get(row.get("station_id") or "")
                if station is None or not (row.get("pm25") or "").strip():
                    continue  # unpositioned (e.g. Mustang): it cannot label anything
                try:
                    start = parse_utc(row["start_utc"])
                    value = float(row["pm25"])
                except (KeyError, ValueError):
                    continue
                self.stations[station.station_id] = station
                self.series.setdefault(station.station_id, {})[start] = value

    @staticmethod
    def containing_start(taken_at: datetime) -> datetime:
        """UTC start of the NPT hour that contains `taken_at`."""
        local = taken_at + NEPAL_OFFSET
        return local.replace(minute=0, second=0, microsecond=0) - NEPAL_OFFSET

    def candidates(
        self, latitude: float, longitude: float, taken_at: datetime, settings: dict,
        excluded_ids: set[str], excluded_names: set[str],
    ) -> list[Candidate]:
        own = self.containing_start(taken_at)
        starts = [(own, "same_clock_hour")]
        if settings.get("allow_adjacent_hour", True):
            starts += [(own - timedelta(hours=1), "adjacent_hour"),
                       (own + timedelta(hours=1), "adjacent_hour")]
        skip = set(settings.get("skip_geocode_precision") or [])

        out: list[Candidate] = []
        for distance, station in in_range(
            self.stations, latitude, longitude, settings["max_distance_km"],
            excluded_ids, excluded_names,
        ):
            if station.notes.get("geocode_precision") in skip:
                continue
            series = self.series.get(station.station_id, {})
            for start, basis in starts:
                value = series.get(start)
                if value is None:
                    continue
                midpoint = start + timedelta(minutes=30)
                out.append(Candidate(
                    source=self.name, pm25_ugm3=value, resolution="hourly",
                    temporal_class=SUB_DAILY, station_id=station.station_id,
                    station_name=station.name, station_type=station.station_type,
                    provider=station.provider or "Department of Environment Nepal",
                    distance_km=distance,
                    reading_time_utc=start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    time_gap_min=(midpoint - taken_at).total_seconds() / 60.0,
                    native_units=True, match_basis=basis,
                    notes={**station.notes, "averaging": "NPT hour from reading_time_utc"},
                ))
                break  # one offer per station: the photo's own hour if it has it
        return out


class DoenvDaily:
    """Daily DoENV means - a declared weaker tier that must never be pooled (D45/D46).

    Kept because for much of Nepal before 2025 it is the only PM2.5 that exists, and a
    held-out city needs it. Carries its own radius, because matching to within 5 km of a
    station that is itself geocoded to +/-2 km claims a precision that does not exist.
    """

    name = "doenv_daily"

    def __init__(self, stations_path: Path, daily_path: Path) -> None:
        self.stations = load_station_table(stations_path)
        self.by_name = {station.name: station for station in self.stations.values()}
        self.series: dict[str, dict[str, float]] = {}
        if not daily_path.exists():
            return
        with daily_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                station = self.by_name.get((row.get("station_name") or "").strip())
                if station is None or not (row.get("pm25") or "").strip():
                    continue
                try:
                    self.series.setdefault(station.station_id, {})[row["date_local"]] = (
                        float(row["pm25"])
                    )
                except ValueError:
                    continue

    def candidates(
        self, latitude: float, longitude: float, taken_at: datetime, settings: dict,
        excluded_ids: set[str], excluded_names: set[str],
    ) -> list[Candidate]:
        local_date = nepal_local_date(taken_at)
        out: list[Candidate] = []
        for distance, station in in_range(
            self.stations, latitude, longitude, settings["max_distance_km"],
            excluded_ids, excluded_names,
        ):
            value = self.series.get(station.station_id, {}).get(local_date)
            if value is None:
                continue
            out.append(Candidate(
                source=self.name, pm25_ugm3=value, resolution="daily",
                temporal_class=DAILY, station_id=station.station_id,
                station_name=station.name, station_type=station.station_type,
                provider=station.provider, distance_km=distance,
                reading_time_utc=local_date, time_gap_min=None, native_units=True,
                match_basis="same_day", notes=dict(station.notes),
            ))
        return out


def build_sources(config: dict, paths: dict[str, Path]) -> dict[str, object]:
    """Construct every adapter the config enables, keyed by source name."""
    enabled = {
        name: settings for name, settings in (config.get("sources") or {}).items()
        if settings.get("enabled", True)
    }
    built: dict[str, object] = {}
    if "openaq_hourly" in enabled:
        built["openaq_hourly"] = OpenAQHourly(paths["stations"], paths["hourly"])
    if "aqicn_log" in enabled:
        built["aqicn_log"] = AqicnLog(paths["measurements"])
    if {"doenv_daily", "doenv_realtime", "doenv_hourly"} & set(enabled):
        daily = DoenvDaily(paths["doenv_stations"], paths["daily"])
        if "doenv_daily" in enabled:
            built["doenv_daily"] = daily
        if "doenv_hourly" in enabled and "doenv_hourly" in paths:
            built["doenv_hourly"] = DoenvHourly(paths["doenv_hourly"], daily.stations)
        if "doenv_realtime" in enabled:
            aliases = enabled["doenv_realtime"].get("station_aliases") or {}
            built["doenv_realtime"] = DoenvRealtime(
                paths["doenv_realtime"], daily.stations, aliases
            )
    return built
