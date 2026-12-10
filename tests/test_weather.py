"""Tests for the weather cache and the photo join. No network: the API is never called."""

import csv
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.label.fetch_weather import (
    cell_dir_name,
    cell_of,
    merge_needs,
    next_free_path,
    read_coverage,
    read_points,
    to_ranges,
)
from src.label import fetch_weather, match_weather
from src.label.match_weather import (
    haversine_km,
    index_cells,
    nearest_hour,
    window_stats,
)

NEPAL_BBOX = [79.9, 26.0, 88.5, 30.6]
VARIABLES = ["relative_humidity_2m", "temperature_2m", "wind_speed_10m", "precipitation"]


def utc(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc)


# ---------------------------------------------------------------------------- the grid


def test_cell_of_has_no_floating_point_dirt():
    """27.7, not 27.700000000000003 - otherwise one place becomes two cache keys."""
    cell = cell_of(27.6612, 85.3291, 0.05)
    assert cell == (27.65, 85.35)
    assert repr(cell[0]) == "27.65"
    assert repr(cell[1]) == "85.35"


def test_nearby_photos_share_a_cell():
    """The whole point of the cache: two photos 2 km apart download once, not twice."""
    assert cell_of(27.6612, 85.3291, 0.05) == cell_of(27.6688, 85.3410, 0.05)


def test_cell_dir_name_is_filesystem_safe_and_signed():
    assert "-" not in cell_dir_name((-0.95, -87.79))
    assert cell_dir_name((27.65, 85.35)) != cell_dir_name((27.7, 85.35))


# -------------------------------------------------------------------- request planning


def test_to_ranges_merges_near_days_and_splits_far_ones():
    days = {date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 8), date(2024, 6, 1)}
    assert to_ranges(days, merge_gap_days=7) == [
        (date(2024, 1, 1), date(2024, 1, 8)),
        (date(2024, 6, 1), date(2024, 6, 1)),
    ]


def test_to_ranges_with_no_tolerance_keeps_consecutive_days_together():
    """A gap of 1 is adjacency, not a gap: consecutive days must never split."""
    days = {date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3)}
    assert to_ranges(days, merge_gap_days=0) == [(date(2024, 1, 1), date(2024, 1, 3))]


def test_to_ranges_of_nothing_is_nothing():
    assert to_ranges(set(), 7) == []


# ------------------------------------------------------------------- reading the points


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def points_file(tmp_path: Path) -> Path:
    path = tmp_path / "meta.csv"
    write_csv(
        path,
        ["id", "taken_at_utc", "latitude", "longitude"],
        [
            {"id": "a", "taken_at_utc": "2024-03-18T09:17:00Z", "latitude": "27.6612", "longitude": "85.3291"},
            {"id": "b", "taken_at_utc": "2024-03-18T10:00:00Z", "latitude": "27.6688", "longitude": "85.3410"},
            # the real Mapillary failure: structure-from-motion put it in the Pacific
            {"id": "pacific", "taken_at_utc": "2022-11-26T02:42:38Z", "latitude": "-0.954219", "longitude": "-87.785190"},
            {"id": "no_gps", "taken_at_utc": "2024-03-18T09:17:00Z", "latitude": "", "longitude": ""},
            {"id": "no_time", "taken_at_utc": "", "latitude": "27.66", "longitude": "85.33"},
            {"id": "junk", "taken_at_utc": "not-a-date", "latitude": "27.66", "longitude": "85.33"},
        ],
    )
    return path


def test_read_points_rejects_the_pacific_and_the_unusable(points_file: Path):
    spec = {"path": str(points_file), "id_column": "id", "time_column": "taken_at_utc"}
    needs, rows, skipped, off_map = read_points("own", spec, 0.05, 1, NEPAL_BBOX)
    assert rows == 6
    assert skipped == 3  # no gps, no time, unparseable date
    assert off_map == 1  # the Pacific frame
    assert len(needs) == 1  # a and b share one cell
    assert needs[(27.65, 85.35)].photos == 2


def test_read_points_pads_each_day_on_both_sides(points_file: Path):
    """Padding keeps an hour-level join safe near a date boundary (Nepal is UTC+05:45)."""
    spec = {"path": str(points_file), "id_column": "id", "time_column": "taken_at_utc"}
    needs, *_ = read_points("own", spec, 0.05, 1, NEPAL_BBOX)
    assert needs[(27.65, 85.35)].days == {date(2024, 3, 17), date(2024, 3, 18), date(2024, 3, 19)}


def test_merge_needs_unions_days_and_sums_photos():
    a = fetch_weather.Need(cell=(27.65, 85.35), days={date(2024, 1, 1)}, photos=1, sources={"own"})
    b = fetch_weather.Need(cell=(27.65, 85.35), days={date(2024, 1, 2)}, photos=4, sources={"mapillary"})
    into = {a.cell: a}
    merge_needs(into, {b.cell: b})
    assert into[a.cell].days == {date(2024, 1, 1), date(2024, 1, 2)}
    assert into[a.cell].photos == 5
    assert into[a.cell].sources == {"own", "mapillary"}


# --------------------------------------------------------------- the append-only cache


def test_next_free_path_never_overwrites(tmp_path: Path):
    """data/raw/ is append-only: a second fetch of one range gets a new name."""
    first = next_free_path(tmp_path, date(2024, 1, 1), date(2024, 1, 3))
    first.write_text("x")
    second = next_free_path(tmp_path, date(2024, 1, 1), date(2024, 1, 3))
    assert first != second
    assert first.exists()  # still there


def test_read_coverage_expands_ranges_to_days(tmp_path: Path):
    index = tmp_path / fetch_weather.COVERAGE_INDEX
    index.write_text(
        json.dumps(
            {"cell_lat": 27.65, "cell_lon": 85.35, "start_date": "2024-01-01", "end_date": "2024-01-03"}
        )
        + "\n"
    )
    held = read_coverage(tmp_path)
    assert held[(27.65, 85.35)] == {date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3)}


def test_read_coverage_of_an_absent_index_is_empty(tmp_path: Path):
    assert read_coverage(tmp_path) == {}


def test_plan_subtracts_what_is_held_and_defers_the_era5_lag(tmp_path: Path, points_file: Path):
    """Recent days must be reported pending, NOT cached empty - that would hide them."""
    recent = tmp_path / "recent.csv"
    today = datetime.now(timezone.utc).date()
    write_csv(
        recent,
        ["id", "taken_at_utc", "latitude", "longitude"],
        [{"id": "r", "taken_at_utc": f"{today}T09:00:00Z", "latitude": "27.66", "longitude": "85.33"}],
    )
    config = {
        "api_url": "http://unused",
        "grid_resolution_deg": 0.05,
        "hourly_variables": VARIABLES,
        "nepal_bbox": NEPAL_BBOX,
        "pad_days": 0,
        "archive_lag_days": 6,
        "point_sources": {
            "own": {"path": str(recent), "id_column": "id", "time_column": "taken_at_utc"}
        },
    }
    result = fetch_weather.plan(config, None, tmp_path)
    assert result["pending_days"] == 1
    assert result["todo"] == []  # nothing is requested for a day ERA5 has not finalised


def test_plan_skips_a_source_that_does_not_exist_yet(tmp_path: Path):
    """The Mapillary table may be absent; the config should still work."""
    config = {
        "api_url": "http://unused",
        "grid_resolution_deg": 0.05,
        "hourly_variables": VARIABLES,
        "point_sources": {
            "mapillary": {
                "path": str(tmp_path / "nope.csv"),
                "id_column": "image_id",
                "time_column": "captured_at_utc",
            }
        },
    }
    result = fetch_weather.plan(config, None, tmp_path)
    assert result["todo"] == []
    assert "not present yet" in " ".join(result["read_report"])


# ------------------------------------------------------------------------- the join


def build_cache(tmp_path: Path, hours: int = 48) -> Path:
    """A cache of one cell, hourly, written the way the fetcher writes it."""
    cell_dir = tmp_path / "cell"
    cell_dir.mkdir()
    start = utc("2024-03-17T00:00:00")
    rows = []
    for index in range(hours):
        stamp = start + timedelta(hours=index)
        rows.append(
            {
                "cell_lat": "27.65",
                "cell_lon": "85.35",
                "grid_lat": "27.662565",
                "grid_lon": "85.35353",
                "elevation_m": "1323.0",
                "time_utc": stamp.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "relative_humidity_2m": "80",
                "temperature_2m": str(10.0 + index % 12),
                "wind_speed_10m": "4.0",
                # precipitation only in the first hour, so a sum is distinguishable
                "precipitation": "2.0" if index == 0 else "0.0",
                "model": "era5_best_match",
                "fetched_at_utc": "2026-12-10T00:00:00Z",
            }
        )
    path = cell_dir / "range.csv"
    write_csv(path, list(rows[0].keys()), rows)
    (tmp_path / fetch_weather.COVERAGE_INDEX).write_text(
        json.dumps(
            {
                "cell_lat": 27.65,
                "cell_lon": 85.35,
                "start_date": "2024-03-17",
                "end_date": "2024-03-18",
                "path": str(path),
                "variables": VARIABLES,
                "fetched_at_utc": "2026-12-10T00:00:00Z",
            }
        )
        + "\n"
    )
    return tmp_path


def test_nearest_hour_picks_a_real_hour_not_an_average():
    hours = [utc("2024-03-18T09:00:00"), utc("2024-03-18T10:00:00")]
    assert nearest_hour(hours, utc("2024-03-18T09:17:00")) == hours[0]
    assert nearest_hour(hours, utc("2024-03-18T09:44:00")) == hours[1]


def test_nearest_hour_at_the_ends_of_the_series():
    hours = [utc("2024-03-18T09:00:00"), utc("2024-03-18T10:00:00")]
    assert nearest_hour(hours, utc("2024-03-18T00:00:00")) == hours[0]
    assert nearest_hour(hours, utc("2024-03-19T23:00:00")) == hours[1]


def test_window_stats_uses_only_cached_hours_and_reports_how_many(tmp_path: Path):
    cache, variables = match_weather.load_cache(build_cache(tmp_path))
    cell = (27.65, 85.35)
    hours_sorted = index_cells(cache)[cell]
    stats, hours = window_stats(cache[cell], hours_sorted, utc("2024-03-18T00:00:00"))
    assert hours == 25  # 12 either side, plus the hour itself
    assert stats["wind_speed_mean_24h_kmh"] == "4.00"
    assert stats["precip_sum_24h_mm"] == "0.00"  # the 2 mm hour is outside this window
    # a window at the very start of the series is short, and says so
    _, short = window_stats(cache[cell], hours_sorted, utc("2024-03-17T00:00:00"))
    assert short == 13


def test_match_photo_records_provenance_and_the_time_gap(tmp_path: Path):
    cache, variables = match_weather.load_cache(build_cache(tmp_path))
    hour_index = index_cells(cache)
    photo = {
        "id": "a",
        "dataset": "own",
        "taken_at_utc": utc("2024-03-18T09:17:00"),
        "latitude": 27.6612,
        "longitude": 85.3291,
    }
    row = match_weather.match_photo(photo, cache, hour_index, variables, 0.05)
    assert row["no_weather_reason"] == ""
    assert row["weather_time_utc"] == "2024-03-18T09:00:00Z"
    assert row["weather_time_gap_min"] == "17.0"
    assert row["weather_kind"] == "reanalysis"  # never mistakable for a measurement
    assert row["weather_source"] == "open_meteo_archive"
    assert float(row["weather_cell_distance_km"]) == pytest.approx(2.8, abs=0.5)
    assert row["dew_point_depression_c"] == ""  # no dew point in this fixture: stays empty


def test_match_photo_says_why_when_the_cell_is_absent(tmp_path: Path):
    cache, variables = match_weather.load_cache(build_cache(tmp_path))
    photo = {
        "id": "far",
        "dataset": "own",
        "taken_at_utc": utc("2024-03-18T09:17:00"),
        "latitude": 28.2,
        "longitude": 83.9,
    }
    row = match_weather.match_photo(photo, cache, index_cells(cache), variables, 0.05)
    assert row["no_weather_reason"] == "cell not in cache"
    assert row["relative_humidity_2m"] == ""  # nothing invented


def test_match_photo_refuses_a_distant_hour(tmp_path: Path):
    """Better no weather than weather from a day away."""
    cache, variables = match_weather.load_cache(build_cache(tmp_path))
    photo = {
        "id": "late",
        "dataset": "own",
        "taken_at_utc": utc("2024-06-01T09:17:00"),
        "latitude": 27.6612,
        "longitude": 85.3291,
    }
    row = match_weather.match_photo(photo, cache, index_cells(cache), variables, 0.05)
    assert "nearest cached hour" in row["no_weather_reason"]
    assert row["temperature_2m"] == ""


def test_load_cache_without_an_index_is_a_clear_error(tmp_path: Path):
    with pytest.raises(SystemExit) as error:
        match_weather.load_cache(tmp_path)
    assert "fetch_weather" in str(error.value)


def test_haversine_matches_a_known_distance():
    # Imadol to Phora Durbar, the project's one tier-A station pairing (~1.3 km)
    assert haversine_km(27.66167, 85.34028, 27.7172, 85.3240) == pytest.approx(6.4, abs=0.5)
    assert haversine_km(27.66, 85.34, 27.66, 85.34) == 0.0
