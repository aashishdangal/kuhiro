import csv
from pathlib import Path

import pytest

from src.label.station_log import COLUMNS, clean, clean_row, iso_z, to_utc

RAW_HEADER = [
    "fetch_time_utc", "station_id", "station", "latitude", "longitude", "source",
    "station_reading_time", "timezone", "pm25_aqi", "pm10_aqi", "temperature", "humidity",
]


def raw(**overrides: str) -> dict[str, str]:
    row = {
        "fetch_time_utc": "2026-12-01 05:31:05",
        "station_id": "A2315905",
        "station": "Kalikasthan, Ghattekulo",
        "latitude": "27.701371",
        "longitude": "85.32681",
        "source": "Clean Energy Nepal (CEN); World Air Quality Index Project",
        "station_reading_time": "2026-12-01 11:11:41",
        "timezone": "+05:45",
        "pm25_aqi": "167",
        "pm10_aqi": "69",
        "temperature": "20.9",
        "humidity": "49",
    }
    row.update(overrides)
    return row


def test_nepal_offset_subtracts_five_hours_forty_five_minutes():
    # The 45 minutes is the classic bug in this project: 11:11 local is 05:26 UTC.
    assert iso_z(to_utc("2026-12-01 11:11:41", "+05:45")) == "2026-12-01T05:26:41Z"


def test_a_non_nepal_offset_is_refused():
    with pytest.raises(ValueError):
        to_utc("2026-12-01 11:11:41", "+05:30")


def test_row_from_another_country_is_dropped():
    assert clean_row(raw(timezone="+05:30"), "snap.csv", "legacy") is None


def test_the_original_local_timestamp_is_kept():
    row = clean_row(raw(), "snap.csv", "legacy")
    assert row["reading_time_local"] == "2026-12-01 11:11:41"
    assert row["reading_time_utc"] == "2026-12-01T05:26:41Z"


def test_index_is_inverted_to_a_concentration():
    row = clean_row(raw(pm25_aqi="167"), "snap.csv", "legacy")
    assert float(row["pm25_ugm3"]) == pytest.approx(86.49, abs=0.01)
    assert float(row["pm25_ugm3_halfwidth"]) > 0
    assert row["breakpoint_table"] == "legacy"
    assert row["missing_reason"] == ""


def test_zero_becomes_missing_not_clean_air():
    row = clean_row(raw(pm25_aqi="0"), "snap.csv", "legacy")
    assert row["pm25_ugm3"] == ""
    assert row["missing_reason"] == "aqi_zero_treated_as_fault"
    assert row["pm25_aqi"] == "0"  # the raw index is still recorded


def test_blank_index_becomes_missing():
    row = clean_row(raw(pm25_aqi=""), "snap.csv", "legacy")
    assert row["pm25_ugm3"] == ""
    assert row["missing_reason"] == "api_gave_no_pm25"


def test_top_of_scale_is_flagged_as_censored():
    row = clean_row(raw(pm25_aqi="500"), "snap.csv", "legacy")
    assert row["aqi_censored"] == "true"
    assert float(row["pm25_ugm3"]) == pytest.approx(500.4, abs=0.05)


def test_an_ordinary_reading_is_not_censored():
    assert clean_row(raw(), "snap.csv", "legacy")["aqi_censored"] == "false"


def write_raw(path: Path, rows: list[dict[str, str]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RAW_HEADER)
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_clean_deduplicates_and_sorts(tmp_path):
    snapshot = write_raw(tmp_path / "snap.csv", [
        raw(station_reading_time="2026-12-01 12:11:41"),
        raw(station_reading_time="2026-12-01 11:11:41"),
        raw(station_reading_time="2026-12-01 11:11:41", fetch_time_utc="2026-12-01 06:01:00"),
    ])
    out = tmp_path / "measurements.csv"
    counts = clean(snapshot, out)
    assert counts == {"read": 3, "dropped_not_nepal": 0, "duplicates": 1,
                      "written": 2, "missing": 0, "censored": 0}
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert [r["reading_time_utc"] for r in rows] == [
        "2026-12-01T05:26:41Z", "2026-12-01T06:26:41Z"]
    assert list(rows[0]) == COLUMNS
