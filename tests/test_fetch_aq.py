import csv

import pytest

from src.label.fetch_aq import (RateLimiter, average_station_hours, classify_provider,
                                floor_to_hour, month_starts, read_extra_csvs,
                                region_for, summarise_coverage, usable_pm25)

OFFICIAL = ["department of environment", "us embassy", "icimod"]
VALLEY = (85.20, 27.60, 85.45, 27.80)


def test_a_recognised_provider_is_official():
    assert classify_provider("Department of Environment", OFFICIAL) == "official"
    assert classify_provider("  US EMBASSY Kathmandu ", OFFICIAL) == "official"


def test_an_unrecognised_provider_defaults_to_lowcost():
    # The safe direction to be wrong in: it costs tier letters, not correctness.
    assert classify_provider("sensor.community", OFFICIAL) == "lowcost"
    assert classify_provider("", OFFICIAL) == "lowcost"
    assert classify_provider(None, OFFICIAL) == "lowcost"


def test_region_puts_kathmandu_in_the_valley():
    assert region_for(27.70, VALLEY, 85.32) == "valley"


def test_region_splits_terai_hills_and_mountain():
    assert region_for(26.80, VALLEY, 87.28) == "terai"        # Biratnagar
    assert region_for(28.21, VALLEY, 83.99) == "hills"        # Pokhara
    assert region_for(29.50, VALLEY, 82.00) == "mountain"


def test_floor_to_hour_normalises_to_utc():
    assert floor_to_hour("2026-12-01T05:41:23Z") == "2026-12-01T05:00:00Z"
    # 11:15 Nepal time is 05:30 UTC, so it floors to the 05:00 UTC hour.
    assert floor_to_hour("2026-12-01T11:15:00+05:45") == "2026-12-01T05:00:00Z"


def test_a_timestamp_without_a_timezone_is_refused():
    with pytest.raises(ValueError):
        floor_to_hour("2026-12-01T05:41:23")


def test_implausible_pm25_values_are_dropped():
    assert usable_pm25("42.5", 0.0, 1000.0) == 42.5
    assert usable_pm25("-1", 0.0, 1000.0) is None
    assert usable_pm25("1001", 0.0, 1000.0) is None
    assert usable_pm25("", 0.0, 1000.0) is None
    assert usable_pm25(None, 0.0, 1000.0) is None
    assert usable_pm25("nan", 0.0, 1000.0) is None


def test_several_sensors_in_one_hour_are_averaged():
    rows = [
        {"station_id": "S1", "hour_utc": "2026-12-01T05:00:00Z", "pm25": "40.0", "source": "openaq"},
        {"station_id": "S1", "hour_utc": "2026-12-01T05:00:00Z", "pm25": "60.0", "source": "openaq"},
        {"station_id": "S1", "hour_utc": "2026-12-01T06:00:00Z", "pm25": "50.0", "source": "openaq"},
    ]
    out = average_station_hours(rows)
    assert len(out) == 2
    assert out[0]["pm25"] == "50.00"
    assert out[0]["n_sensors"] == "2"
    assert out[1]["n_sensors"] == "1"


def test_coverage_summary_reports_span_and_count():
    hourly = [
        {"station_id": "S1", "hour_utc": "2026-01-01T00:00:00Z"},
        {"station_id": "S1", "hour_utc": "2026-06-01T00:00:00Z"},
        {"station_id": "S2", "hour_utc": "2026-03-01T00:00:00Z"},
    ]
    summary = summarise_coverage(hourly)
    assert summary["S1"]["n_hours"] == "2"
    assert summary["S1"]["first_hour_utc"] == "2026-01-01T00:00:00Z"
    assert summary["S1"]["last_hour_utc"] == "2026-06-01T00:00:00Z"
    assert summary["S2"]["n_hours"] == "1"


def test_month_windows_cover_the_range_without_gaps():
    from datetime import datetime, timezone
    start = datetime(2026, 1, 15, tzinfo=timezone.utc)
    end = datetime(2026, 4, 2, tzinfo=timezone.utc)
    windows = list(month_starts(start, end))
    assert windows[0][0] == start
    assert windows[-1][1] == end
    for earlier, later in zip(windows, windows[1:]):
        assert earlier[1] == later[0]          # no gap, no overlap


def test_manual_csvs_are_read_and_cleaned(tmp_path):
    path = tmp_path / "doenv.csv"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["station_id", "lat", "lon", "hour_utc", "pm25", "station_type"])
        writer.writerow(["DOE1", "27.70", "85.32", "2026-12-01T05:41:00Z", "88.0", "official"])
        writer.writerow(["DOE1", "27.70", "85.32", "2026-12-01T06:00:00Z", "-5", "official"])
    stations, hourly = read_extra_csvs(tmp_path, 0.0, 1000.0)
    assert len(stations) == 1
    assert stations[0]["station_type"] == "official"
    assert len(hourly) == 1                     # the negative reading was dropped
    assert hourly[0]["hour_utc"] == "2026-12-01T05:00:00Z"


def test_a_missing_manual_directory_is_not_an_error(tmp_path):
    assert read_extra_csvs(tmp_path / "nope", 0.0, 1000.0) == ([], [])


def test_the_rate_limiter_spaces_requests_out():
    slept: list[float] = []
    limiter = RateLimiter(60, sleep=slept.append)
    limiter.wait()
    limiter.wait()
    assert slept and slept[0] > 0.9           # 60/min means ~1 s apart


def test_country_id_is_found_from_the_iso_code():
    from src.label.fetch_aq import find_country_id
    countries = [{"id": 9, "code": "IN", "name": "India"},
                 {"id": 155, "code": "NP", "name": "Nepal"}]
    assert find_country_id(countries, "NP") == 155
    assert find_country_id(countries, "np") == 155        # case does not matter
    assert find_country_id(countries, "XX") is None       # caller must handle this
