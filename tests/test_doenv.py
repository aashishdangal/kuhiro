"""Tests for the DoENV daily-label path (log.md D45, D46)."""

import csv
import datetime

import pytest

from src.label.doenv import (as_date, as_pm25, canonical_name, read_blocked_sheet,
                             read_column_sheet)
from src.label.doenv_match import nearest_with_data


# ---------------------------------------------------------------- value parsing

def test_as_date_accepts_datetimes_and_strings():
    """DoENV stores dates as real datetimes in some files and strings in others.

    A `hasattr(value, "year")` test alone silently discarded every row of the
    2022-2024 files, which is how three whole years came out as zero.
    """
    assert as_date(datetime.datetime(2021, 1, 2, 0, 0)) == datetime.date(2021, 1, 2)
    assert as_date("2022-01-01") == datetime.date(2022, 1, 1)
    assert as_date("2021-01-01 00:00:00") == datetime.date(2021, 1, 1)
    assert as_date("not a date") is None
    assert as_date(None) is None
    assert as_date(42) is None


def test_as_pm25_rejects_negative_codes():
    assert as_pm25("52.14") == pytest.approx(52.14)
    assert as_pm25(0) == 0.0
    assert as_pm25(-999) is None          # a missing-data code, not a reading
    assert as_pm25("") is None
    assert as_pm25(None) is None


def test_canonical_name_merges_spelling_variants():
    """Two spellings of one station must not become two stations."""
    assert canonical_name("nepalgaunj") == canonical_name("Nepalgunj") == "Nepalgunj"
    assert canonical_name("bhaisipati") == "Bhaisepati"
    assert canonical_name("Ratnapark") == "Ratnapark"
    # the three Pokhara sites stay distinct: they are different places
    assert canonical_name("GBS Pkh") != canonical_name("PU Pkh")


# ---------------------------------------------------------------- sheet layouts

def test_blocked_sheet_reads_only_the_pm25_block():
    """2016-2020 stacks PM1/PM2.5/PM10/TSP blocks with years side by side.

    Reading the wrong block would silently label photos with PM10 or TSP.
    """
    rows = [("PM1 daily",), ("Date", "Value"),
            (datetime.datetime(2017, 1, 1), 21.69),
            ("PM2.5",), ("Date", "Value", "Date", "Value"),
            (datetime.datetime(2017, 1, 1), 31.0, datetime.datetime(2018, 1, 1), 44.0),
            ("PM10",), ("Date", "Value"),
            (datetime.datetime(2017, 1, 1), 999.0)]
    out = list(read_blocked_sheet(rows, "Test", "f.xlsx"))
    assert [(r["date_local"], r["pm25"]) for r in out] == [
        ("2017-01-01", "31.00"), ("2018-01-01", "44.00")]


def test_column_sheet_finds_the_date_column_when_it_is_not_first():
    """The 2021 Biratnagar sheet has a leading row-number column.

    Assuming column 0 is the date dropped that whole station without error.
    """
    rows = [(None, "date", "PM2.5", "PM10"),
            ("1", datetime.datetime(2021, 1, 1), 166.1, 195.4),
            ("2", datetime.datetime(2021, 1, 2), 155.1, 177.9)]
    out = list(read_column_sheet(rows, "Biratnagar", "f.xlsx"))
    assert [r["pm25"] for r in out] == ["166.10", "155.10"]
    assert out[0]["station_name"] == "Biratnagar"


def test_month_first_sheet_is_read_month_first():
    """D88: the 2024 Mahendranagar sheet writes 1/13/2024.

    One unambiguous date (13 > 12 in the middle) proves the sheet's order, and
    the ambiguous 2/1/2024 must then be February 1, not January 2.
    """
    rows = [("date", "PM2.5"), ("1/13/2024", 50.0), ("2/1/2024", 40.0)]
    out = list(read_column_sheet(rows, "Mahendranagar", "f.xlsx"))
    assert [r["date_local"] for r in out] == ["2024-01-13", "2024-02-01"]


def test_day_first_sheet_stays_day_first():
    rows = [("date", "PM2.5"), ("13/1/2024", 50.0), ("2/1/2024", 40.0)]
    out = list(read_column_sheet(rows, "X", "f.xlsx"))
    assert [r["date_local"] for r in out] == ["2024-01-13", "2024-01-02"]


def test_a_sheet_proving_both_orders_is_refused():
    rows = [("date", "PM2.5"), ("13/1/2024", 50.0), ("1/14/2024", 40.0)]
    with pytest.raises(ValueError, match="both"):
        list(read_column_sheet(rows, "X", "f.xlsx"))


def test_doenv_coords_applies_aliases_and_is_idempotent():
    import pandas as pd
    from src.label.doenv_coords import apply, official_coordinates

    archive = [{"name": "TU Kritipur", "latitude": 27.6817219, "longitude": 85.2893149},
               {"name": "Bhaktapur ", "latitude": 27.67, "longitude": 85.41}]
    official = official_coordinates(archive)
    assert set(official) == {"TU", "Kirtipur", "Bhaktapur"}
    table = pd.DataFrame([{"name": "Kirtipur", "latitude": 27.676664, "longitude": 85.278244,
                           "geocode_precision": "town", "coord_source": "osm_nominatim", "geocode_note": ""},
                          {"name": "Ilam", "latitude": 26.9, "longitude": 87.9,
                           "geocode_precision": "town", "coord_source": "osm_nominatim", "geocode_note": ""}])
    once, changes = apply(table, official)
    assert [c["name"] for c in changes] == ["Kirtipur"] and 1.1 < changes[0]["shift_km"] < 1.4
    assert once.loc[0, "latitude"] == 27.681722 and "27.676664" in once.loc[0, "geocode_note"]
    assert once.loc[1, "latitude"] == 26.9                   # no portal entry: untouched
    twice, changes = apply(once, official)
    assert changes == [] and twice.equals(once)


# ---------------------------------------------------------------- matching

STATIONS = [
    {"station_id": "a", "name": "Near", "latitude": "27.70", "longitude": "85.30",
     "geocode_precision": "town", "geocode_corroborated_km": "", "city": "x", "region": "valley"},
    {"station_id": "b", "name": "Far", "latitude": "28.70", "longitude": "85.30",
     "geocode_precision": "town", "geocode_corroborated_km": "", "city": "y", "region": "hills"},
]


def test_nearest_station_must_have_measured_that_day():
    """These stations run intermittently, so the closest one is often silent.

    Picking it anyway and carrying yesterday's value would be a fabricated label.
    """
    daily = {("Far", "2017-05-01"): 40.0}
    found = nearest_with_data(27.70, 85.30, "2017-05-01", STATIONS, daily, radius_km=200.0)
    assert found is not None and found[0]["name"] == "Far"   # Near had no reading

    daily[("Near", "2017-05-01")] = 30.0
    found = nearest_with_data(27.70, 85.30, "2017-05-01", STATIONS, daily, radius_km=200.0)
    assert found[0]["name"] == "Near"                        # now the closer one wins


def test_no_match_outside_the_radius():
    daily = {("Far", "2017-05-01"): 40.0}
    assert nearest_with_data(27.70, 85.30, "2017-05-01", STATIONS, daily, radius_km=10.0) is None


def test_a_station_with_no_coordinate_is_skipped():
    stations = [{"station_id": "c", "name": "Nowhere", "latitude": "", "longitude": "",
                 "geocode_precision": "guess", "geocode_corroborated_km": "",
                 "city": "", "region": ""}]
    daily = {("Nowhere", "2017-05-01"): 50.0}
    assert nearest_with_data(27.70, 85.30, "2017-05-01", stations, daily, 200.0) is None
