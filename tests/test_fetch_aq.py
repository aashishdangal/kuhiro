import csv

import pytest

from src.label.fetch_aq import (RateLimiter, average_station_hours, classify_provider,
                                floor_to_hour, month_starts, read_extra_csvs,
                                drop_isolated_spikes, region_for, summarise_coverage,
                                usable_pm25)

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


# ---- place classification (real station names from the 2026-12-08 fetch) ----

import yaml as _yaml

_CFG = _yaml.safe_load(open("configs/collect_nepal.yaml", encoding="utf-8"))
PLACES = _CFG["stations"]["places"]
VALLEY_BBOX = tuple(_CFG["area"]["kathmandu_valley_bbox"])


def test_the_whole_valley_is_one_city_group():
    from src.label.fetch_aq import place_for_station
    # Kathmandu, Lalitpur and Bhaktapur share one air basin. Splitting them would
    # be near-duplicate air posing as a generalisation test.
    for name, lat, lon in [("Embassy Kathmandu", 27.738703, 85.336206),
                           ("Lagankhel (SC - 05) - GD Labs", 27.667, 85.324),
                           ("Kaushaltar (SC - 33) GD labs", 27.675, 85.370)]:
        city, region, _ = place_for_station(name, lat, lon, VALLEY_BBOX, PLACES)
        assert city == "kathmandu_valley"
        assert region == "valley"


def test_the_municipality_is_still_recorded_inside_the_valley():
    from src.label.fetch_aq import place_for_station
    _, _, municipality = place_for_station(
        "Lagankhel (SC - 05) - GD Labs", 27.667, 85.324, VALLEY_BBOX, PLACES)
    assert municipality == "lalitpur"


def test_a_neighbourhood_name_inside_the_valley_still_gets_a_city():
    from src.label.fetch_aq import place_for_station
    # 42 of 92 stations are GD Labs neighbourhood names that match no keyword.
    # The bbox has to catch them, or they drop out of every city split.
    city, region, municipality = place_for_station(
        "Kalikasthan, Ghattekulo", 27.701371, 85.32681, VALLEY_BBOX, PLACES)
    assert city == "kathmandu_valley"
    assert municipality == ""            # no keyword matched, and that is fine


def test_cities_outside_the_valley_come_from_the_name():
    from src.label.fetch_aq import place_for_station
    cases = [
        ("Pokhara Metropolitan City Ward No. 7 Office", 28.205667, 83.973964, "pokhara", "hills"),
        ("Biratnagar metropolitan city office", 26.465215, 87.283333, "biratnagar", "terai"),
        ("FHI-OU-01: Butwal Sub-metro City Office", 27.707793, 83.464583, "butwal", "terai"),
        ("Birendranagar Municipality", 28.595355, 81.623170, "birendranagar", "hills"),
    ]
    for name, lat, lon, expected_city, expected_region in cases:
        city, region, _ = place_for_station(name, lat, lon, VALLEY_BBOX, PLACES)
        assert city == expected_city, name
        assert region == expected_region, name


def test_the_diagonal_terai_is_classified_by_place_not_latitude():
    from src.label.fetch_aq import place_for_station, region_for
    # Latitude alone misclassifies both of these. Birgunj sits at 27.0 and
    # Dhangadhi at 28.7, yet both are southern plains.
    for name, lat, lon in [("Birgunj Metropolitan City Office", 27.026413, 84.852162),
                           ("Dhangadhi Sub-metropolitan Ward 8", 28.699953, 80.600298)]:
        _, region, _ = place_for_station(name, lat, lon, VALLEY_BBOX, PLACES)
        assert region == "terai", name
        assert region_for(lat, VALLEY_BBOX, lon) == "hills"   # the old guess was wrong


def test_kathmandu_university_is_dhulikhel_not_kathmandu():
    from src.label.fetch_aq import place_for_station
    # Longest-keyword-wins: "kathmandu university" must beat the bare "kathmandu",
    # and the campus is outside the valley bbox.
    city, region, _ = place_for_station(
        "Kathmandu University", 27.620041, 85.539436, VALLEY_BBOX, PLACES)
    assert city == "dhulikhel"
    assert region == "hills"


def test_an_unknown_station_name_yields_no_city():
    from src.label.fetch_aq import place_for_station
    city, _, _ = place_for_station("LCS_HM_AB_026_07", 29.5, 82.0, VALLEY_BBOX, PLACES)
    assert city == ""          # the run warns about these so keywords can be added


def test_every_real_station_name_gets_a_city():
    import csv
    from pathlib import Path
    from src.label.fetch_aq import place_for_station
    path = Path("data/interim/stations.csv")
    if not path.exists():
        return                 # the fetch has not been run on this machine
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    unplaced = []
    for row in rows:
        try:
            lat, lon = float(row["latitude"]), float(row["longitude"])
        except ValueError:
            continue
        city, _, _ = place_for_station(row["name"], lat, lon, VALLEY_BBOX, PLACES)
        if not city:
            unplaced.append(row["name"])
    assert unplaced == [], f"{len(unplaced)} stations have no city: {unplaced[:5]}"


def test_usable_pm25_rejects_airnow_sentinels():
    """985 and -999 are AirNow error codes, not readings (log.md D42).

    985 is the dangerous one: it sits inside any plausibility range wide
    enough to keep a real Kathmandu winter episode, so the range alone
    cannot reject it.
    """
    assert usable_pm25(985, 0.0, 1000.0) is None
    assert usable_pm25(985.0, 0.0, 1000.0) is None
    assert usable_pm25("985", 0.0, 1000.0) is None
    assert usable_pm25(-999, -1000.0, 1000.0) is None
    # Neighbouring real values must still pass, or we would be cutting a hole
    # in the top of the scale where the worst air actually lives.
    assert usable_pm25(984, 0.0, 1000.0) == 984.0
    assert usable_pm25(986, 0.0, 1000.0) == 986.0
    assert usable_pm25(400, 0.0, 1000.0) == 400.0


def _hours(station, start_hour, values):
    """Consecutive hourly rows for one station, starting at a given UTC hour."""
    return [{"station_id": station,
             "hour_utc": f"2021-01-04T{start_hour + i:02d}:00:00Z",
             "pm25": f"{v:.1f}"}
            for i, v in enumerate(values)]


def test_an_isolated_spike_is_dropped():
    # 48 -> 985 -> 44 in consecutive hourly means: no aerosol can do this.
    rows = _hours("s1", 3, [48, 985, 44])
    kept, dropped = drop_isolated_spikes(rows, floor=150.0, ratio=5.0)
    assert len(dropped) == 1
    assert dropped[0]["pm25"] == 985.0
    assert [r["pm25"] for r in kept] == ["48.0", "44.0"]


def test_a_sustained_episode_is_kept():
    """The control that matters: real Kathmandu winter peaks must survive.

    These are the exact values Phora Durbar recorded on 2021-01-04, which the
    rule must not touch - they are the high-PM labels the dataset is short of.
    """
    rows = _hours("s1", 0, [574, 660, 746, 659, 608, 551])
    kept, dropped = drop_isolated_spikes(rows, floor=150.0, ratio=5.0)
    assert dropped == []
    assert len(kept) == len(rows)


def test_near_zero_noise_is_ignored_despite_a_huge_ratio():
    # 0.0 -> 1.7 -> 0.0 has a ratio of 169 and means nothing. The floor is why.
    rows = _hours("s1", 3, [0.0, 1.7, 0.0])
    kept, dropped = drop_isolated_spikes(rows, floor=150.0, ratio=5.0)
    assert dropped == []
    assert len(kept) == 3


def test_an_hour_beside_a_gap_is_never_judged():
    """One neighbour cannot establish what is normal, so the hour is kept.

    This errs toward keeping data: a spike at the edge of a gap survives.
    """
    rows = [{"station_id": "s1", "hour_utc": "2021-01-04T03:00:00Z", "pm25": "40.0"},
            {"station_id": "s1", "hour_utc": "2021-01-04T04:00:00Z", "pm25": "900.0"}]
    kept, dropped = drop_isolated_spikes(rows, floor=150.0, ratio=5.0)
    assert dropped == []
    assert len(kept) == 2


def test_a_rising_edge_is_kept():
    """The first hour of a real build-up looks like a jump from below but not
    from above, so max(before, after) keeps the ratio small and it survives."""
    rows = _hours("s1", 0, [20, 300, 420, 500, 380])
    kept, dropped = drop_isolated_spikes(rows, floor=150.0, ratio=5.0)
    assert dropped == []


def test_stations_are_judged_independently():
    rows = _hours("s1", 3, [48, 985, 44]) + _hours("s2", 3, [500, 520, 510])
    kept, dropped = drop_isolated_spikes(rows, floor=150.0, ratio=5.0)
    assert len(dropped) == 1
    assert dropped[0]["station_id"] == "s1"
    assert sum(1 for r in kept if r["station_id"] == "s2") == 3


def test_a_bad_hour_inside_a_gap_is_caught_at_six_hours():
    """Embassy's 2017-09-25 reading, which a 3 h window missed.

    It read 27, (gap), 550, (gap), 18 and went on to label 63 photos as the
    dirtiest air in the dataset. The neighbours exist, just not adjacent.
    """
    rows = [{"station_id": "s1", "hour_utc": "2017-09-25T00:00:00Z", "pm25": "27.0"},
            {"station_id": "s1", "hour_utc": "2017-09-25T06:00:00Z", "pm25": "550.0"},
            {"station_id": "s1", "hour_utc": "2017-09-25T08:00:00Z", "pm25": "18.0"}]
    _, narrow = drop_isolated_spikes(rows, 150.0, 5.0, gap_hours=3)
    assert narrow == []                       # why the default is not 3
    _, wide = drop_isolated_spikes(rows, 150.0, 5.0, gap_hours=6)
    assert [d["pm25"] for d in wide] == [550.0]


def test_two_consecutive_high_hours_survive_a_wide_window():
    """A wider window must not start eating short real episodes: each high hour
    has the other as its neighbour, so the ratio stays at 1."""
    rows = [{"station_id": "s1", "hour_utc": "2021-01-04T00:00:00Z", "pm25": "20.0"},
            {"station_id": "s1", "hour_utc": "2021-01-04T06:00:00Z", "pm25": "400.0"},
            {"station_id": "s1", "hour_utc": "2021-01-04T07:00:00Z", "pm25": "420.0"},
            {"station_id": "s1", "hour_utc": "2021-01-04T13:00:00Z", "pm25": "25.0"}]
    _, dropped = drop_isolated_spikes(rows, 150.0, 5.0, gap_hours=6)
    assert dropped == []
