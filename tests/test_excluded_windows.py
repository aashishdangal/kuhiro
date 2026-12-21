"""Tests for dated station exclusions (log.md D95)."""

from pathlib import Path

from src.label.match_all import (excluded_windows, in_excluded_window, load_config,
                                 rank_candidates)
from src.label.sources import DAILY, SUB_DAILY, Candidate

WINDOWS = {"excluded_windows": [
    {"id": "s1", "start_utc": "2024-11-15T18:15:00Z"},                       # open-ended
    {"id": "s2", "start_utc": "2024-01-06T02:00:00Z", "end_utc": "2024-01-26T05:00:00Z"},
]}


def cand(station_id, reading, resolution="hourly", value=50.0):
    return Candidate(
        source="test", pm25_ugm3=value, resolution=resolution,
        temporal_class=DAILY if resolution == "daily" else SUB_DAILY,
        station_id=station_id, station_name=station_id, station_type="official",
        provider="", distance_km=1.0, reading_time_utc=reading,
        time_gap_min=None if resolution == "daily" else 10.0, native_units=True,
        match_basis="same_day" if resolution == "daily" else "same_clock_hour",
    )


def test_a_reading_inside_an_open_ended_window_is_excluded():
    assert in_excluded_window(cand("s1", "2024-12-01T04:15:00Z"), WINDOWS)


def test_the_good_years_before_the_window_are_kept():
    assert not in_excluded_window(cand("s1", "2024-10-01T04:15:00Z"), WINDOWS)


def test_another_station_is_untouched_by_the_window():
    assert not in_excluded_window(cand("other", "2024-12-01T04:15:00Z"), WINDOWS)


def test_the_end_bound_is_exclusive():
    assert in_excluded_window(cand("s2", "2024-01-26T04:00:00Z"), WINDOWS)
    assert not in_excluded_window(cand("s2", "2024-01-26T05:00:00Z"), WINDOWS)


def test_an_hourly_mean_overlapping_the_start_is_excluded():
    """The DoENV hour 2024-11-15T17:15 runs to 18:15 - it touches, but does not overlap."""
    assert not in_excluded_window(cand("s1", "2024-11-15T17:15:00Z"), WINDOWS)
    assert in_excluded_window(cand("s1", "2024-11-15T17:30:00Z"), WINDOWS)


def test_an_instant_reading_is_a_point():
    assert in_excluded_window(cand("s2", "2024-01-06T02:00:00Z", "instant"), WINDOWS)
    assert not in_excluded_window(cand("s2", "2024-01-06T01:59:00Z", "instant"), WINDOWS)


def test_a_daily_mean_uses_the_nepal_local_day():
    """Local 2024-11-16 starts at 18:15 UTC on the 15th: that day is inside the window,
    and the local 15th, which ends exactly at the start, is not."""
    assert in_excluded_window(cand("s1", "2024-11-16", "daily"), WINDOWS)
    assert not in_excluded_window(cand("s1", "2024-11-15", "daily"), WINDOWS)


def test_an_excluded_reading_never_wins_and_is_not_counted_implausible():
    config = {**WINDOWS, "plausibility": {}, "tiers": {
        "B": {"max_distance_km": 5.0, "max_time_gap_min": 60, "station_type": "official"}}}
    near_bad = cand("s1", "2024-12-01T04:15:00Z", value=17.6)
    far_good = cand("other", "2024-12-01T04:00:00Z", value=65.6)
    far_good.distance_km = 3.0
    ranked, dropped = rank_candidates([near_bad, far_good], config)
    assert [c.station_id for c, _ in ranked] == ["other"]
    assert dropped == 0


def test_the_real_config_carries_the_three_decided_windows():
    ids = [w[0] for w in excluded_windows(load_config(Path("configs/label_all.yaml")))]
    assert ids == ["doenv_shankhapark", "doenv_ratnapark", "3460"]


def test_a_new_config_is_never_served_an_old_configs_windows():
    """The cache is keyed by id(); a freed list's id can be reused by a new list."""
    for start in ("2020-01-01T00:00:00Z", "2030-01-01T00:00:00Z"):
        config = {"excluded_windows": [{"id": "s9", "start_utc": start}]}
        assert excluded_windows(config)[0][1].year == int(start[:4])
