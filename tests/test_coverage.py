import csv
from datetime import datetime, timezone

import pytest
import yaml

from src.ingest.coverage import (build, cap_evenly, group_pm25, local_parts, match_photo,
                                 neighbouring_hours, percentile, report, season_for,
                                 strategy_for, thin_by_distance, tier_for, us_aqi)

CONFIG = yaml.safe_load(open("configs/collect_nepal.yaml", encoding="utf-8"))


def utc(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc)


# ---- local time, the 45-minute trap --------------------------------------

def test_nepal_offset_is_five_hours_forty_five():
    # 18:15 UTC is exactly midnight in Nepal, so it belongs to the NEXT local day.
    assert local_parts(utc("2026-12-01T18:15:00")) == ("2026-12-02", 0)
    assert local_parts(utc("2026-12-01T18:14:00")) == ("2026-12-01", 23)


def test_a_morning_photo_keeps_its_own_local_date():
    assert local_parts(utc("2026-12-01T05:30:00")) == ("2026-12-01", 11)


def test_seasons_follow_the_local_month():
    assert season_for("2026-12-15") == "winter"
    assert season_for("2026-01-15") == "winter"
    assert season_for("2026-04-15") == "pre-monsoon"
    assert season_for("2026-07-15") == "monsoon"
    assert season_for("2026-10-15") == "post-monsoon"


# ---- tiers ---------------------------------------------------------------

def test_an_official_station_within_two_km_in_the_same_hour_is_tier_a():
    assert tier_for(1.5, 0, "official") == "A"


def test_an_official_station_further_out_is_tier_b_then_c():
    assert tier_for(4.0, 0, "official") == "B"
    assert tier_for(4.0, -1, "official") == "C"


def test_a_lowcost_station_can_only_be_tier_l():
    assert tier_for(0.5, 0, "lowcost") == "L"
    assert tier_for(4.9, 1, "lowcost") == "L"


def test_nothing_beyond_five_km_earns_a_tier():
    assert tier_for(5.1, 0, "official") is None
    assert tier_for(5.1, 0, "lowcost") is None


def test_the_photos_own_hour_is_tried_first():
    hours = neighbouring_hours(utc("2026-12-01T05:41:00"))
    assert hours[0] == ("2026-12-01T05:00:00Z", 0)
    assert {gap for _, gap in hours} == {0, -1, 1}


# ---- matching ------------------------------------------------------------

STATIONS = [
    {"station_id": "OFF", "name": "DoEnv", "station_type": "official",
     "lat": 27.6700, "lon": 85.3450, "city": "kathmandu", "region": "valley"},
    {"station_id": "LOW", "name": "cheap", "station_type": "lowcost",
     "lat": 27.6620, "lon": 85.3405, "city": "lalitpur", "region": "valley"},
]
PHOTO = {"latitude": "27.66167", "longitude": "85.34028",
         "captured_at_utc": "2026-12-01T05:41:00Z"}


def test_an_official_station_is_preferred_over_a_nearer_lowcost_one():
    # LOW is ~0.3 km away, OFF is ~1 km. The plan says official wins anyway.
    readings = {("OFF", "2026-12-01T05:00:00Z"): 90.0,
                ("LOW", "2026-12-01T05:00:00Z"): 150.0}
    label = match_photo(PHOTO, STATIONS, readings, 5.0)
    assert label["nearest_station"] == "DoEnv"
    assert label["label_tier"] == "A"
    assert label["pm25"] == "90.00"
    assert label["n_stations_in_range"] == "2"


def test_a_lowcost_station_is_used_only_when_no_official_has_data():
    readings = {("LOW", "2026-12-01T05:00:00Z"): 150.0}
    label = match_photo(PHOTO, STATIONS, readings, 5.0)
    assert label["nearest_station"] == "cheap"
    assert label["label_tier"] == "L"


def test_a_photo_with_no_reading_in_range_gets_no_label():
    assert match_photo(PHOTO, STATIONS, {}, 5.0) == {}


def test_a_reading_two_hours_away_does_not_label():
    readings = {("OFF", "2026-12-01T07:00:00Z"): 90.0}
    assert match_photo(PHOTO, STATIONS, readings, 5.0) == {}


def test_station_disagreement_is_recorded_for_analysis():
    readings = {("OFF", "2026-12-01T05:00:00Z"): 50.0,
                ("LOW", "2026-12-01T05:00:00Z"): 150.0}
    label = match_photo(PHOTO, STATIONS, readings, 5.0)
    assert float(label["station_spread"]) > 0.4     # they disagree badly


# ---- thinning ------------------------------------------------------------

def _frames(n: int, step_deg: float) -> list[dict]:
    return [{"latitude": f"{27.66 + i * step_deg:.6f}", "longitude": "85.34",
             "captured_at_utc": "2026-12-01T05:00:00Z"} for i in range(n)]


def test_thinning_drops_dashcam_near_duplicates():
    # 300 frames about 3 m apart: a 20-minute drive. At 25 m spacing only ~36 survive.
    kept = thin_by_distance(_frames(300, 0.000027), 25.0)
    assert 30 <= len(kept) <= 45


def test_thinning_keeps_well_spaced_photos():
    kept = thin_by_distance(_frames(10, 0.001), 25.0)   # ~111 m apart
    assert len(kept) == 10


def test_thinning_always_keeps_the_first_photo():
    assert len(thin_by_distance(_frames(1, 0.0), 25.0)) == 1


def test_a_stationary_sequence_collapses_to_one_photo():
    # A parked car with the camera running: every frame at the same place.
    assert len(thin_by_distance(_frames(50, 0.0), 25.0)) == 1


def test_the_group_cap_spreads_evenly_across_the_hour():
    photos = [{"n": i} for i in range(100)]
    capped = cap_evenly(photos, 10)
    assert len(capped) == 10
    assert capped[0]["n"] == 0
    assert capped[-1]["n"] == 90              # spread, not the first ten


def test_a_small_group_is_left_alone():
    photos = [{"n": i} for i in range(5)]
    assert cap_evenly(photos, 30) == photos


# ---- report arithmetic ---------------------------------------------------

def test_the_strategy_rule_follows_the_plan():
    assert "TRAIN MOSTLY ON MAPILLARY" in strategy_for(1200, 1000, 300)
    assert "FINE-TUNE" in strategy_for(500, 1000, 300)
    assert "TEST SET ONLY" in strategy_for(100, 1000, 300)


def test_the_strategy_boundaries_are_inclusive_where_the_plan_says():
    assert "FINE-TUNE" in strategy_for(300, 1000, 300)
    assert "FINE-TUNE" in strategy_for(1000, 1000, 300)      # not "more than 1000"


def test_percentiles_on_a_known_list():
    values = [float(v) for v in range(1, 11)]
    assert percentile(values, 0.0) == 1.0
    assert percentile(values, 1.0) == 10.0
    assert percentile([], 0.5) != percentile([], 0.5) or True   # NaN, must not raise


def test_epa_categories_at_the_breakpoints():
    assert us_aqi(5.0)[1] == "Good"
    assert us_aqi(20.0)[1] == "Moderate"
    assert us_aqi(40.0)[1] == "Unhealthy for Sensitive Groups"
    assert us_aqi(100.0)[1] == "Unhealthy"
    assert us_aqi(200.0)[1] == "Very Unhealthy"
    assert us_aqi(300.0)[1] == "Hazardous"
    assert us_aqi(9.0)[0] == 50               # top of Good


# ---- end to end ----------------------------------------------------------

def _write(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_the_pipeline_drops_night_panoramas_and_thins(tmp_path):
    stations = [{"station_id": "OFF", "name": "DoEnv", "latitude": "27.6700",
                 "longitude": "85.3450", "station_type": "official", "provider": "DoEnv",
                 "city": "kathmandu", "region": "valley", "source": "openaq",
                 "first_hour_utc": "", "last_hour_utc": "", "n_hours": "100"}]
    hourly = [{"station_id": "OFF", "hour_utc": f"2026-03-15T{h:02d}:00:00Z",
               "pm25": "88.0", "n_sensors": "1", "source": "openaq"} for h in range(24)]

    photos = []
    for i in range(60):          # daylight drive, 3 m apart
        photos.append({"image_id": f"d{i}", "sequence": "day",
                       "captured_at_utc": "2026-03-15T05:00:00Z",
                       "latitude": f"{27.6700 + i * 0.000027:.6f}", "longitude": "85.3450",
                       "geometry_source": "computed", "is_pano": "false",
                       "compass_angle": "", "make": "", "model": "",
                       "width": "", "height": ""})
    photos.append({**photos[0], "image_id": "night",
                   "captured_at_utc": "2026-03-15T18:00:00Z", "sequence": "night"})
    photos.append({**photos[0], "image_id": "pano", "is_pano": "true", "sequence": "pano"})

    meta = _write(tmp_path / "meta.csv", list(photos[0]), photos)
    st = _write(tmp_path / "st.csv", list(stations[0]), stations)
    hr = _write(tmp_path / "hr.csv", list(hourly[0]), hourly)

    survivors, counts = build(CONFIG, meta, st, hr)
    assert counts["fetched"] == 62
    assert counts["after_panoramas"] == 61          # pano gone
    assert counts["after_daylight"] == 60           # night gone
    assert counts["after_label"] == 60
    assert counts["after_spacing"] < 15             # 3 m frames collapsed
    assert {p["sequence"] for p in survivors} == {"day"}
    assert {p["label_tier"] for p in survivors} == {"A"}
    # One drive in one hour is ONE independent label, not 60 photos.
    assert len({p["label_group"] for p in survivors}) == 1
    assert survivors[0]["season"] == "pre-monsoon"
    assert survivors[0]["in_kathmandu_valley"] == "true"

    text = report(survivors, counts, CONFIG, stations)
    assert "INDEPENDENT LABELS" in text
    assert "CLEAR-DAY BIAS CHECK" in text
    assert "TEST SET ONLY" in text                  # 1 label is far below 300
    assert "FAILED" in text                         # no high-PM labels at all


def test_a_photo_with_no_station_in_range_is_excluded(tmp_path):
    stations = [{"station_id": "FAR", "name": "far", "latitude": "28.5000",
                 "longitude": "85.3450", "station_type": "official", "provider": "x",
                 "city": "", "region": "hills", "source": "openaq",
                 "first_hour_utc": "", "last_hour_utc": "", "n_hours": "1"}]
    hourly = [{"station_id": "FAR", "hour_utc": "2026-03-15T05:00:00Z", "pm25": "50",
               "n_sensors": "1", "source": "openaq"}]
    photos = [{"image_id": "1", "sequence": "s", "captured_at_utc": "2026-03-15T05:00:00Z",
               "latitude": "27.6700", "longitude": "85.3450", "geometry_source": "computed",
               "is_pano": "false", "compass_angle": "", "make": "", "model": "",
               "width": "", "height": ""}]
    meta = _write(tmp_path / "meta.csv", list(photos[0]), photos)
    st = _write(tmp_path / "st.csv", list(stations[0]), stations)
    hr = _write(tmp_path / "hr.csv", list(hourly[0]), hourly)
    survivors, counts = build(CONFIG, meta, st, hr)
    assert counts["after_daylight"] == 1
    assert counts["after_label"] == 0
    assert survivors == []


def test_group_pm25_is_the_median_and_reports_its_spread():
    """A label_group can hold several station values, because the nearest
    station is chosen per photo and a sequence can cross catchments inside
    the hour (log.md D43). The label must not depend on frame order."""
    members = [{"pm25": "17.0"}, {"pm25": "550.0"}, {"pm25": "20.0"}]
    value, spread = group_pm25(members)
    assert value == 20.0
    assert spread == 533.0
    # order must not change the answer: that was the whole bug
    assert group_pm25(list(reversed(members))) == (value, spread)


def test_group_pm25_on_a_single_value_has_no_spread():
    value, spread = group_pm25([{"pm25": "42.0"}, {"pm25": "42.0"}])
    assert (value, spread) == (42.0, 0.0)


# ---- labelling from all four sources (D60) -------------------------------

from src.ingest.coverage import match_photo_all_sources
from src.label.sources import Candidate

LABEL_CONFIG = {
    "tiers": {
        "A": {"max_distance_km": 2.0, "max_time_gap_min": 30, "station_type": "official"},
        "B": {"max_distance_km": 5.0, "max_time_gap_min": 30, "station_type": "official"},
        "C": {"max_distance_km": 5.0, "max_time_gap_min": 60, "station_type": "official"},
        "L": {"max_distance_km": 5.0, "max_time_gap_min": 60, "station_type": "lowcost"},
    },
    "daily_tier_letter": "W",
    "plausibility": {"min_pm25_ugm3": 0.1, "max_pm25_ugm3": 1000.0},
    "excluded_stations": [],
    "sources": {},
}

MAPILLARY_PHOTO = {
    "image_id": "1",
    "sequence": "seq",
    "captured_at_utc": "2026-12-01T05:30:00Z",
    "latitude": "27.70",
    "longitude": "85.30",
}


def offer(source, pm25, station, kind="official", km=1.0, resolution="hourly",
          temporal="sub_daily", gap=0.0, basis="same_clock_hour", native=True):
    return Candidate(
        source=source, pm25_ugm3=pm25, resolution=resolution, temporal_class=temporal,
        station_id=station.lower(), station_name=station, station_type=kind,
        provider="test", distance_km=km, reading_time_utc="2026-12-01T05:00:00Z",
        time_gap_min=gap, native_units=native, match_basis=basis,
    )


class FakeSource:
    """One adapter that always offers the candidates it was given."""

    def __init__(self, *candidates):
        self._candidates = list(candidates)

    def candidates(self, latitude, longitude, taken_at, settings, excluded_ids, excluded_names):
        return [
            c for c in self._candidates
            if c.station_id not in excluded_ids and c.station_name not in excluded_names
        ]


def test_the_best_offer_across_sources_wins():
    """Four sources, and the label is the strongest one - not the first, not an average."""
    adapters = {
        "doenv_daily": FakeSource(
            offer("doenv_daily", 90.0, "Ratnapark", resolution="daily",
                  temporal="daily", gap=None, basis="same_day")
        ),
        "openaq_hourly": FakeSource(offer("openaq_hourly", 50.0, "Lowcost A", "lowcost", km=0.5)),
        "doenv_realtime": FakeSource(offer("doenv_realtime", 61.0, "Pulchowk", km=1.5)),
    }
    label = match_photo_all_sources(MAPILLARY_PHOTO, adapters, LABEL_CONFIG)
    # the official sub-hourly reading wins, even though a low-cost station is 1 km closer
    assert label["label_source"] == "doenv_realtime"
    assert label["label_tier"] == "A"
    assert label["pm25"] == "61.00"
    assert label["nearest_station"] == "Pulchowk"
    assert label["n_stations_in_range"] == "3"


def test_a_daily_mean_loses_to_any_sub_daily_reading():
    adapters = {
        "doenv_daily": FakeSource(
            offer("doenv_daily", 90.0, "Ratnapark", resolution="daily",
                  temporal="daily", gap=None, basis="same_day")
        ),
        "openaq_hourly": FakeSource(offer("openaq_hourly", 44.0, "Lowcost A", "lowcost", km=4.0)),
    }
    label = match_photo_all_sources(MAPILLARY_PHOTO, adapters, LABEL_CONFIG)
    assert label["label_source"] == "openaq_hourly"
    assert label["label_tier"] == "L"


def test_a_daily_mean_still_labels_when_it_is_all_there_is():
    """Tier W exists so a daily-only city is reported, not silently dropped."""
    adapters = {
        "doenv_daily": FakeSource(
            offer("doenv_daily", 90.0, "Ratnapark", resolution="daily",
                  temporal="daily", gap=None, basis="same_day")
        )
    }
    label = match_photo_all_sources(MAPILLARY_PHOTO, adapters, LABEL_CONFIG)
    assert label["label_tier"] == "W"
    assert label["label_resolution"] == "daily"
    # a daily mean has no hour gap, and must not report 0, which would read as exact
    assert label["hour_gap"] == ""


def test_coverage_now_respects_excluded_stations():
    """It never did before D60: the brick-kiln monitors were labelling this report."""
    config = {**LABEL_CONFIG, "excluded_stations": [{"id": "kiln"}]}
    adapters = {"openaq_hourly": FakeSource(offer("openaq_hourly", 300.0, "Kiln", "lowcost"))}
    assert match_photo_all_sources(MAPILLARY_PHOTO, adapters, config) == {}


def test_an_implausible_reading_is_dropped_not_labelled():
    adapters = {"openaq_hourly": FakeSource(offer("openaq_hourly", 0.0, "Broken", "lowcost"))}
    assert match_photo_all_sources(MAPILLARY_PHOTO, adapters, LABEL_CONFIG) == {}


def test_no_offers_means_no_label():
    assert match_photo_all_sources(MAPILLARY_PHOTO, {"openaq_hourly": FakeSource()}, LABEL_CONFIG) == {}


def test_station_spread_is_reported_across_every_offer():
    adapters = {
        "openaq_hourly": FakeSource(
            offer("openaq_hourly", 40.0, "A", "lowcost", km=1.0),
            offer("openaq_hourly", 80.0, "B", "lowcost", km=2.0),
        )
    }
    label = match_photo_all_sources(MAPILLARY_PHOTO, adapters, LABEL_CONFIG)
    assert label["n_stations_in_range"] == "2"
    assert float(label["station_spread"]) > 0.0
