import csv
from pathlib import Path

import pytest

from src.ingest.manifest import COLUMNS as MANIFEST_COLUMNS
from src.label.match_openaq import (
    COLUMNS,
    excluded_ids_and_names,
    floor_hour,
    hour_midpoint,
    match,
)
from src.label.match_station import parse_utc

# Imadol, as configs/label_station.yaml has it. The fixture stations below sit at known
# distances from it so the preference rules can be tested by name rather than by geometry.
SITE = {"latitude": 27.66167, "longitude": 85.34028}

CONFIG = {
    "sites": {"imadol": SITE},
    "matching": {"max_time_gap_min": 60, "max_distance_km": 5.0, "exclude_censored": True},
    "official_stations": [],
    "excluded_stations": [],
    "own_photo_labels": {"primary": "openaq", "cross_check": "aqicn",
                         "allow_adjacent_hour": True},
    "tiers": {
        "A": {"max_distance_km": 2.0, "max_time_gap_min": 30, "station_type": "official"},
        "B": {"max_distance_km": 5.0, "max_time_gap_min": 30, "station_type": "official"},
        "C": {"max_distance_km": 5.0, "max_time_gap_min": 60, "station_type": "official"},
        "L": {"max_distance_km": 5.0, "max_time_gap_min": 60, "station_type": "lowcost"},
    },
}

# (id, name, lat, lon, type, provider). NEAR is ~0.7 km from the site, MID ~1.8 km,
# KILN ~1.7 km, FAR ~3.9 km, and OFFICIAL sits close enough to reach tier A if allowed.
STATIONS = [
    ("1", "Near", 27.661062, 85.347716, "lowcost", "AirGradient"),
    ("2", "Mid", 27.66, 85.32, "lowcost", "AirGradient"),
    ("3", "Kiln", 27.660096, 85.322651, "lowcost", "AirGradient"),
    ("4", "Far", 27.63, 85.36, "lowcost", "AirGradient"),
    ("5", "Official", 27.6625, 85.3425, "official", "AirNow"),
]


def write_stations(path: Path, stations=STATIONS) -> Path:
    columns = ["station_id", "name", "latitude", "longitude", "station_type", "provider",
               "city", "municipality", "region", "source", "first_hour_utc",
               "last_hour_utc", "n_hours"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for sid, name, lat, lon, kind, provider in stations:
            row = {c: "" for c in columns}
            row.update({"station_id": sid, "name": name, "latitude": lat, "longitude": lon,
                        "station_type": kind, "provider": provider, "source": "openaq"})
            writer.writerow(row)
    return path


def write_hourly(path: Path, readings: list[tuple[str, str, str]]) -> Path:
    """readings: (station_id, hour_utc, pm25)."""
    columns = ["station_id", "hour_utc", "pm25", "n_sensors", "source"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for sid, hour, pm25 in readings:
            writer.writerow({"station_id": sid, "hour_utc": hour, "pm25": pm25,
                             "n_sensors": "1", "source": "openaq"})
    return path


def write_manifest(path: Path, photos: list[dict[str, str]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for i, photo in enumerate(photos):
            row = {
                "id": f"own_{i:012d}", "path": f"data/interim/photos/own/p{i}.jpg",
                "taken_at_utc": "2026-12-01T05:30:00Z", "tz_assumed": "false",
                "site": "imadol", "source": "iphone", "view_type": "skyline",
                "camera": "iPhone 15 Pro Max", "sha256": f"{i:064d}", "sequence": "",
                "dataset": "own", "label_quality": "unlabelled",
            }
            row.update(photo)
            writer.writerow(row)
    return path


def run(tmp_path, photos, readings, config=None, stations=STATIONS):
    manifest = write_manifest(tmp_path / "manifest.csv", photos)
    station_file = write_stations(tmp_path / "stations.csv", stations)
    hourly = write_hourly(tmp_path / "hourly.csv", readings)
    out = tmp_path / "labels_own.csv"
    counts, rows = match(
        config or CONFIG, manifest, station_file, hourly,
        tmp_path / "missing_measurements.csv", out,
    )
    on_disk = list(csv.DictReader(out.open(encoding="utf-8")))
    return counts, rows, on_disk, manifest


# --- the hour arithmetic ----------------------------------------------------------


def test_floor_hour_keeps_the_photos_own_hour():
    assert floor_hour(parse_utc("2026-12-06T02:43:55Z")) == "2026-12-06T02:00:00Z"


def test_hour_midpoint_is_the_half_hour():
    assert hour_midpoint("2026-12-06T02:00:00Z") == parse_utc("2026-12-06T02:30:00Z")


def test_offset_is_signed_from_the_hour_midpoint(tmp_path):
    # 02:43:55 is 13.9 minutes after the midpoint of the 02:00 hour.
    _, _, rows, _ = run(
        tmp_path, [{"taken_at_utc": "2026-12-06T02:43:55Z"}],
        [("1", "2026-12-06T02:00:00Z", "115.0")],
    )
    assert rows[0]["offset_min"] == "13.9"
    assert rows[0]["hour_utc"] == "2026-12-06T02:00:00Z"


# --- which station and which hour get chosen --------------------------------------


def test_nearest_station_wins_for_the_same_hour(tmp_path):
    _, _, rows, _ = run(
        tmp_path, [{"taken_at_utc": "2026-12-06T02:10:00Z"}],
        [("1", "2026-12-06T02:00:00Z", "40.0"), ("2", "2026-12-06T02:00:00Z", "90.0")],
    )
    assert rows[0]["station"] == "Near"
    assert rows[0]["pm25_ugm3"] == "40.0"
    assert rows[0]["match_basis"] == "same_clock_hour"


def test_the_photos_own_hour_beats_a_nearer_stations_adjacent_hour(tmp_path):
    # The nearest station only has the hour before; a station four times further has the
    # photo's actual hour. An hourly mean is a claim about an hour, so the right hour wins.
    _, _, rows, _ = run(
        tmp_path, [{"taken_at_utc": "2026-12-06T02:10:00Z"}],
        [("1", "2026-12-06T01:00:00Z", "40.0"), ("4", "2026-12-06T02:00:00Z", "90.0")],
    )
    assert rows[0]["station"] == "Far"
    assert rows[0]["match_basis"] == "same_clock_hour"


def test_adjacent_hour_is_used_only_when_no_station_has_the_right_one(tmp_path):
    _, _, rows, _ = run(
        tmp_path, [{"taken_at_utc": "2026-12-06T02:10:00Z"}],
        [("1", "2026-12-06T01:00:00Z", "40.0")],
    )
    assert rows[0]["match_basis"] == "adjacent_hour"
    assert rows[0]["pm25_ugm3"] == "40.0"


def test_adjacent_hour_picks_the_closer_of_the_two_neighbours(tmp_path):
    # 02:50 is 20 min from the 03:00 hour's midpoint and 40 min from the 01:00 hour's.
    _, _, rows, _ = run(
        tmp_path, [{"taken_at_utc": "2026-12-06T02:50:00Z"}],
        [("1", "2026-12-06T01:00:00Z", "40.0"), ("1", "2026-12-06T03:00:00Z", "90.0")],
    )
    assert rows[0]["hour_utc"] == "2026-12-06T03:00:00Z"
    assert rows[0]["pm25_ugm3"] == "90.0"


def test_adjacent_hour_can_be_switched_off(tmp_path):
    config = dict(CONFIG, own_photo_labels={"allow_adjacent_hour": False})
    _, _, rows, _ = run(
        tmp_path, [{"taken_at_utc": "2026-12-06T02:10:00Z"}],
        [("1", "2026-12-06T01:00:00Z", "40.0")], config=config,
    )
    assert rows[0]["pm25_ugm3"] == ""
    assert "no hourly mean for the photo's hour" in rows[0]["unlabelled_reason"]


def test_an_hour_with_no_concentration_is_not_a_label(tmp_path):
    _, _, rows, _ = run(
        tmp_path, [{"taken_at_utc": "2026-12-06T02:10:00Z"}],
        [("1", "2026-12-06T02:00:00Z", ""), ("2", "2026-12-06T02:00:00Z", "90.0")],
    )
    assert rows[0]["station"] == "Mid"


# --- the exclusion blocklist -------------------------------------------------------


def test_excluded_station_cannot_label_even_when_nearest(tmp_path):
    # The kiln station is nearer than Mid, but a monitor sited on an emission source must
    # not become a photo's label by being close (open question 3, log.md D51).
    config = dict(CONFIG, excluded_stations=[{"id": "3", "name": "Kiln"}])
    counts, _, rows, _ = run(
        tmp_path, [{"taken_at_utc": "2026-12-06T02:10:00Z"}],
        [("3", "2026-12-06T02:00:00Z", "300.0"), ("2", "2026-12-06T02:00:00Z", "20.0")],
        config=config,
    )
    assert rows[0]["station"] == "Mid"
    assert rows[0]["pm25_ugm3"] == "20.0"
    assert rows[0]["stations_excluded"] == "1"


def test_exclusion_matches_on_name_alone(tmp_path):
    config = dict(CONFIG, excluded_stations=[{"name": "Kiln"}])
    _, _, rows, _ = run(
        tmp_path, [{"taken_at_utc": "2026-12-06T02:10:00Z"}],
        [("3", "2026-12-06T02:00:00Z", "300.0"), ("2", "2026-12-06T02:00:00Z", "20.0")],
        config=config,
    )
    assert rows[0]["station"] == "Mid"


def test_a_bare_string_exclusion_is_read_as_an_id():
    ids, names = excluded_ids_and_names({"excluded_stations": ["6484977", {"name": "X"}]})
    assert ids == {"6484977"}
    assert names == {"X"}


def test_excluding_every_station_leaves_the_photo_unlabelled(tmp_path):
    config = dict(CONFIG, excluded_stations=[{"id": s[0]} for s in STATIONS])
    _, _, rows, _ = run(
        tmp_path, [{"taken_at_utc": "2026-12-06T02:10:00Z"}],
        [("1", "2026-12-06T02:00:00Z", "40.0")], config=config,
    )
    assert rows[0]["pm25_ugm3"] == ""
    assert "after exclusions" in rows[0]["unlabelled_reason"]


# --- tiers -------------------------------------------------------------------------


def test_a_low_cost_station_earns_only_tier_l_however_close(tmp_path):
    _, _, rows, _ = run(
        tmp_path, [{"taken_at_utc": "2026-12-06T02:10:00Z"}],
        [("1", "2026-12-06T02:00:00Z", "40.0")],
    )
    assert rows[0]["label_quality"] == "L"
    assert rows[0]["station_type"] == "lowcost"


def test_an_official_station_keeps_its_type_from_the_fetcher(tmp_path):
    # station_type came from the provider (AirNow), which is a positive identification, so
    # it survives even though official_stations in the config is empty.
    _, _, rows, _ = run(
        tmp_path, [{"taken_at_utc": "2026-12-06T02:10:00Z"}],
        [("5", "2026-12-06T02:00:00Z", "40.0")],
    )
    assert rows[0]["station_type"] == "official"
    assert rows[0]["label_quality"] == "A"   # 0.26 km, same clock hour, official


def test_an_adjacent_hour_cannot_reach_tier_a(tmp_path):
    # Tier A and B require the same clock hour; an adjacent hour is given a 60-minute gap,
    # which only C and L admit.
    _, _, rows, _ = run(
        tmp_path, [{"taken_at_utc": "2026-12-06T02:10:00Z"}],
        [("5", "2026-12-06T01:00:00Z", "40.0")],
    )
    assert rows[0]["match_basis"] == "adjacent_hour"
    assert rows[0]["label_quality"] == "C"


# --- the aqicn cross-check ---------------------------------------------------------


def test_cross_check_is_empty_when_there_are_no_measurements(tmp_path):
    counts, _, rows, _ = run(
        tmp_path, [{"taken_at_utc": "2026-12-06T02:10:00Z"}],
        [("1", "2026-12-06T02:00:00Z", "40.0")],
    )
    assert rows[0]["aqicn_pm25_ugm3"] == ""
    assert rows[0]["aqicn_minus_openaq"] == ""
    assert counts["cross_checked"] == 0


def test_cross_check_records_the_signed_difference(tmp_path):
    from src.label.station_log import COLUMNS as M

    measurements = tmp_path / "measurements.csv"
    with measurements.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=M)
        writer.writeheader()
        row = {c: "" for c in M}
        row.update({
            "station_id": "A1", "station": "Ramkot", "latitude": "27.6594",
            "longitude": "85.3419", "reading_time_utc": "2026-12-06T02:15:00Z",
            "pm25_ugm3": "94.23", "aqi_censored": "false",
        })
        writer.writerow(row)

    manifest = write_manifest(tmp_path / "manifest.csv",
                             [{"taken_at_utc": "2026-12-06T02:10:00Z"}])
    counts, rows = match(
        CONFIG, manifest,
        write_stations(tmp_path / "stations.csv"),
        write_hourly(tmp_path / "hourly.csv", [("1", "2026-12-06T02:00:00Z", "115.0")]),
        measurements, tmp_path / "out.csv",
    )
    assert rows[0]["pm25_ugm3"] == "115.0"          # the label is OpenAQ's
    assert rows[0]["aqicn_pm25_ugm3"] == "94.23"    # aqicn is only recorded
    assert rows[0]["aqicn_minus_openaq"] == "-20.77"
    assert counts["cross_checked"] == 1


# --- bookkeeping -------------------------------------------------------------------


def test_an_unknown_site_is_reported_not_guessed(tmp_path):
    counts, _, rows, _ = run(
        tmp_path, [{"site": "kathmandu"}], [("1", "2026-12-01T05:00:00Z", "40.0")],
    )
    assert counts["unknown_site"] == 1
    assert "not in the config" in rows[0]["unlabelled_reason"]


def test_only_own_photos_are_matched(tmp_path):
    counts, _, _, _ = run(
        tmp_path,
        [{}, {"id": "mapillary_x", "dataset": "mapillary", "source": "mapillary"}],
        [("1", "2026-12-01T05:00:00Z", "40.0")],
    )
    assert counts["own_photos"] == 1


def test_the_written_file_has_the_declared_columns(tmp_path):
    _, _, rows, _ = run(
        tmp_path, [{"taken_at_utc": "2026-12-06T02:10:00Z"}],
        [("1", "2026-12-06T02:00:00Z", "40.0")],
    )
    assert list(rows[0]) == COLUMNS


def test_write_back_puts_the_openaq_tier_in_the_manifest(tmp_path):
    from src.label.match_station import write_back_tiers

    _, label_rows, _, manifest = run(
        tmp_path, [{"taken_at_utc": "2026-12-06T02:10:00Z"}],
        [("1", "2026-12-06T02:00:00Z", "40.0")],
    )
    write_back_tiers(label_rows, manifest)
    written = list(csv.DictReader(manifest.open(encoding="utf-8")))
    assert written[0]["label_quality"] == "L"
