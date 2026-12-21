"""Tests for the DoENV hourly reader and label source (log.md D90)."""

import csv
import datetime
from datetime import timezone
from pathlib import Path

import pytest

from src.label.doenv_hourly import read_sheet, station_name_for, to_utc
from src.label.sources import DoenvHourly, Station

UTC = timezone.utc
D = datetime.datetime


# ---------------------------------------------------------------- reading the sheets

def test_the_stamp_is_nepal_time_so_utc_is_five_forty_five_earlier():
    """D90 checked this against AirNow: read as UTC the series correlates at 0.69, not 0.89."""
    assert to_utc(D(2023, 1, 1, 8, 0)) == D(2023, 1, 1, 2, 15)
    assert to_utc(D(2023, 1, 1, 0, 0)) == D(2022, 12, 31, 18, 15)   # crosses the date


def test_na_is_missing_never_zero():
    values, counts = read_sheet([("Date", "PM2.5"), (D(2023, 1, 1, 0), "NA"),
                                 (D(2023, 1, 1, 1), 42.5)])
    assert values == {D(2023, 1, 1, 1): 42.5}
    assert counts["missing"] == 1


def test_the_date_column_is_found_by_its_header_not_assumed_to_be_first():
    """2025 sheets carry a blank row-number column: the header is (None, 'date', 'PM2.5')."""
    values, _ = read_sheet([(None, "date", "PM2.5"), (1, D(2025, 1, 1, 0), 10.0)])
    assert values == {D(2025, 1, 1, 0): 10.0}


def test_padding_rows_without_a_date_are_skipped_and_counted():
    values, counts = read_sheet([("Date", "PM2.5"), (D(2024, 1, 1, 0), 5.0), ("NA", "NA")])
    assert len(values) == 1
    assert counts["no_date"] == 1


def test_a_year_stacked_twice_keeps_the_number_over_the_na_copy():
    """2022 SImara holds every hour twice; the second copy is all NA."""
    values, _ = read_sheet([("Date", "PM2.5"), (D(2022, 1, 1, 0), 30.0),
                            (D(2022, 1, 1, 0), "NA")])
    assert values == {D(2022, 1, 1, 0): 30.0}


def test_two_different_numbers_for_one_hour_stop_the_read():
    with pytest.raises(ValueError, match="two readings"):
        read_sheet([("Date", "PM2.5"), (D(2022, 1, 1, 0), 30.0), (D(2022, 1, 1, 0), 31.0)])


def test_a_header_with_no_date_column_is_refused():
    with pytest.raises(ValueError, match="no 'date' column"):
        read_sheet([("Time", "PM2.5"), (D(2022, 1, 1, 0), 30.0)])


@pytest.mark.parametrize("sheet, name", [
    ("rara", "Rara"), ("BHaratpur", "BHaratpur"), ("GBS Pkr", "GBS Pokhara"),
    ("Kritipur", "Kirtipur"), ("Shankapark", "Shankhapark"), ("Pulchwok ", "Pulchowk"),
    ("Deukhuri", "Dang"), ("Deukhuri Dang", "Dang"), ("SImara", "Simara"),
    ("Bhaisipati", "Bhaisepati"), ("PU pokhara", "PU Pokhara"),
])
def test_every_spelling_in_the_files_reaches_one_station_name(sheet, name):
    # The station lookup is case-insensitive, so BHaratpur -> Bharatpur happens there.
    assert station_name_for(sheet).lower() == name.lower()


# ---------------------------------------------------------------- the label source

STATION = Station("doenv_khumaltar", "Khumaltar", 27.652, 85.326, "official",
                  "Department of Environment Nepal",
                  notes={"geocode_precision": "station_published"})
SETTINGS = {"max_distance_km": 5.0, "allow_adjacent_hour": True,
            "skip_geocode_precision": ["town", "guess"]}


def write_hourly(path: Path, rows: list[tuple[str, str, float]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["station_id", "start_utc", "pm25"])
        writer.writeheader()
        for station_id, start, value in rows:
            writer.writerow({"station_id": station_id, "start_utc": start, "pm25": value})
    return path


def offers(source, taken_at, settings=SETTINGS):
    return source.candidates(27.652, 85.326, taken_at, settings, set(), set())


def test_the_npt_hour_containing_the_photo_is_matched_as_its_own_hour(tmp_path):
    """NPT 08:00-09:00 is 02:15-03:15 UTC, so a photo at 02:20 UTC sits inside it."""
    source = DoenvHourly(write_hourly(tmp_path / "h.csv", [
        ("doenv_khumaltar", "2023-01-01T01:15:00Z", 99.0),
        ("doenv_khumaltar", "2023-01-01T02:15:00Z", 60.0),
    ]), {STATION.station_id: STATION})
    [offer] = offers(source, D(2023, 1, 1, 2, 20, tzinfo=UTC))
    assert offer.pm25_ugm3 == 60.0
    assert offer.match_basis == "same_clock_hour"
    assert offer.resolution == "hourly"
    assert offer.station_type == "official"
    assert offer.time_gap_min == pytest.approx(25.0)    # midpoint 02:45 minus 02:20


def test_a_photo_at_two_past_utc_belongs_to_the_previous_npt_hour(tmp_path):
    """The 45-minute trap: 02:05 UTC is NPT 07:50, i.e. the hour starting 01:15 UTC."""
    source = DoenvHourly(write_hourly(tmp_path / "h.csv", [
        ("doenv_khumaltar", "2023-01-01T01:15:00Z", 99.0),
        ("doenv_khumaltar", "2023-01-01T02:15:00Z", 60.0),
    ]), {STATION.station_id: STATION})
    [offer] = offers(source, D(2023, 1, 1, 2, 5, tzinfo=UTC))
    assert offer.pm25_ugm3 == 99.0
    assert offer.match_basis == "same_clock_hour"


def test_a_neighbouring_hour_is_only_a_fallback(tmp_path):
    source = DoenvHourly(write_hourly(tmp_path / "h.csv", [
        ("doenv_khumaltar", "2023-01-01T03:15:00Z", 70.0),
    ]), {STATION.station_id: STATION})
    [offer] = offers(source, D(2023, 1, 1, 2, 20, tzinfo=UTC))
    assert offer.match_basis == "adjacent_hour"
    assert offers(source, D(2023, 1, 1, 2, 20, tzinfo=UTC),
                  {**SETTINGS, "allow_adjacent_hour": False}) == []


def test_a_station_with_only_a_guessed_position_is_skipped(tmp_path):
    guessed = Station("doenv_achham", "Achham", 27.652, 85.326, "official", "DoENV",
                      notes={"geocode_precision": "guess"})
    source = DoenvHourly(write_hourly(tmp_path / "h.csv", [
        ("doenv_achham", "2025-01-01T02:15:00Z", 10.0),
    ]), {guessed.station_id: guessed})
    assert offers(source, D(2025, 1, 1, 2, 20, tzinfo=UTC)) == []


def test_an_unpositioned_station_can_never_offer_a_label(tmp_path):
    """Mustang has readings but no coordinates in doenv_stations.csv."""
    source = DoenvHourly(write_hourly(tmp_path / "h.csv", [
        ("", "2025-01-01T02:15:00Z", 10.0),
    ]), {STATION.station_id: STATION})
    assert offers(source, D(2025, 1, 1, 2, 20, tzinfo=UTC)) == []


def test_an_excluded_station_is_never_offered(tmp_path):
    source = DoenvHourly(write_hourly(tmp_path / "h.csv", [
        ("doenv_khumaltar", "2023-01-01T02:15:00Z", 60.0),
    ]), {STATION.station_id: STATION})
    assert source.candidates(27.652, 85.326, D(2023, 1, 1, 2, 20, tzinfo=UTC), SETTINGS,
                             {"doenv_khumaltar"}, set()) == []
