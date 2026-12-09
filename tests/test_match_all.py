import csv
from pathlib import Path

import pytest

from src.ingest.manifest import COLUMNS as MANIFEST_COLUMNS
from src.label.match_all import (
    LABEL_COLUMNS,
    in_valley,
    label_group_of,
    load_config,
    plausible,
    rank_candidates,
    resolve_position,
    run,
    tier_for,
)
from src.label.sources import SUB_DAILY, Candidate, nepal_local_date, parse_utc

TIERS = {
    "A": {"max_distance_km": 2.0, "max_time_gap_min": 30, "station_type": "official"},
    "B": {"max_distance_km": 5.0, "max_time_gap_min": 30, "station_type": "official"},
    "C": {"max_distance_km": 5.0, "max_time_gap_min": 60, "station_type": "official"},
    "L": {"max_distance_km": 5.0, "max_time_gap_min": 60, "station_type": "lowcost"},
}

CONFIG = {
    "sites": {"imadol": {"latitude": 27.66167, "longitude": 85.34028}},
    "tiers": TIERS,
    "excluded_stations": [],
    "kathmandu_valley_bbox": [85.20, 27.60, 85.45, 27.80],
    "datasets_to_label": ["own", "mapillary"],
    "daily_tier_letter": "W",
    "plausibility": {"min_pm25_ugm3": 0.1, "max_pm25_ugm3": 1000.0},
    "sources": {
        "openaq_hourly": {"enabled": True, "max_distance_km": 5.0,
                          "allow_adjacent_hour": True},
        "aqicn_log": {"enabled": True, "max_distance_km": 5.0, "max_time_gap_min": 60,
                      "exclude_censored": True},
        "doenv_daily": {"enabled": True, "max_distance_km": 3.0},
    },
}


def candidate(**kwargs) -> Candidate:
    defaults = dict(
        source="openaq_hourly", pm25_ugm3=50.0, resolution="hourly",
        temporal_class=SUB_DAILY, station_id="1", station_name="Near",
        station_type="lowcost", provider="AirGradient", distance_km=1.0,
        reading_time_utc="2026-12-06T02:00:00Z", time_gap_min=5.0,
        native_units=True, match_basis="same_clock_hour",
    )
    defaults.update(kwargs)
    return Candidate(**defaults)


# --- the ranking rule, which is the whole point of this module ---------------------


def test_an_official_station_beats_a_nearer_low_cost_one():
    # Step 1 of the rule: tier first. D19 measured a low-cost station ~27 ug/m3 off a
    # reference with zero correlation, so closeness must not buy its way past that.
    ranked, _ = rank_candidates([
        candidate(station_name="VeryNearLowcost", distance_km=0.2),
        candidate(station_name="Official", station_type="official", distance_km=4.0),
    ], CONFIG)
    assert ranked[0][0].station_name == "Official"
    # Official, 4.0 km, covering the photo's own hour -> tier B. The nearer low-cost
    # sensor could only ever have reached L, so it loses on step 1 regardless.
    assert ranked[0][1] == "B"
    assert ranked[1][1] == "L"


def test_sub_daily_beats_daily_at_equal_tier():
    # Step 2: a daily mean cannot represent an instant (~15.2 ug/m3, D45).
    ranked, _ = rank_candidates([
        candidate(source="doenv_daily", resolution="daily", temporal_class="daily",
                  station_name="DailyOfficial", station_type="official",
                  distance_km=0.1, time_gap_min=None),
        candidate(source="openaq_hourly", station_name="HourlyLowcost", distance_km=4.9),
    ], CONFIG)
    assert ranked[0][0].station_name == "HourlyLowcost"


def test_distance_decides_within_a_tier_and_class():
    # Step 3: this is what moved our own photos from 3.79 km to 0.74 km (D51).
    ranked, _ = rank_candidates([
        candidate(station_name="Far", distance_km=3.79),
        candidate(station_name="Near", distance_km=0.74),
    ], CONFIG)
    assert ranked[0][0].station_name == "Near"


def test_an_hourly_mean_is_not_preferred_over_an_instant_reading_or_the_reverse():
    # Deliberate: instantaneous and hourly are equivalent in step 2, so a tie at equal
    # tier falls through to distance. Nothing we have measured justifies ranking them.
    ranked, _ = rank_candidates([
        candidate(source="aqicn_log", resolution="instant", station_name="Instant",
                  distance_km=2.0, native_units=False, match_basis="nearest_reading"),
        candidate(source="openaq_hourly", station_name="Hourly", distance_km=1.0),
    ], CONFIG)
    assert ranked[0][0].station_name == "Hourly"   # won on distance, not on resolution


def test_native_units_break_a_tie_against_a_converted_aqi():
    # Step 5: the aqicn inversion returns a band, and its table is unverified (D18).
    ranked, _ = rank_candidates([
        candidate(source="aqicn_log", station_name="Converted", native_units=False,
                  resolution="instant", match_basis="nearest_reading"),
        candidate(source="openaq_hourly", station_name="Native", native_units=True),
    ], CONFIG)
    assert ranked[0][0].station_name == "Native"


def test_ranking_is_deterministic_when_everything_else_ties():
    first, _ = rank_candidates([
        candidate(source="openaq_hourly", station_name="A"),
        candidate(source="aqicn_log", station_name="B"),
    ], CONFIG)
    second, _ = rank_candidates([
        candidate(source="aqicn_log", station_name="B"),
        candidate(source="openaq_hourly", station_name="A"),
    ], CONFIG)
    assert [c.source for c, _ in first] == [c.source for c, _ in second]


# --- plausibility ------------------------------------------------------------------


def test_a_reading_of_exactly_zero_is_rejected():
    # 4,404 hourly means in our own table are exactly 0. Zero is a fault, not clean air.
    assert not plausible(candidate(pm25_ugm3=0.0), CONFIG)


def test_an_implausible_reading_cannot_win_on_distance():
    ranked, dropped = rank_candidates([
        candidate(station_name="ZeroButNearest", pm25_ugm3=0.0, distance_km=0.1),
        candidate(station_name="Real", pm25_ugm3=45.0, distance_km=3.0),
    ], CONFIG)
    assert dropped == 1
    assert [c.station_name for c, _ in ranked] == ["Real"]


def test_an_absurdly_high_reading_is_rejected():
    assert not plausible(candidate(pm25_ugm3=5000.0), CONFIG)


def test_a_normal_reading_passes():
    assert plausible(candidate(pm25_ugm3=115.0), CONFIG)


# --- tiers -------------------------------------------------------------------------


def test_a_daily_candidate_gets_its_own_letter_not_a_station_tier():
    # D46 declared daily a separate weaker tier; squeezing it into A-L would let it be
    # pooled with sub-daily labels, which is exactly what must not happen.
    tier = tier_for(
        candidate(resolution="daily", temporal_class="daily", time_gap_min=None,
                  station_type="official", distance_km=0.5),
        CONFIG,
    )
    assert tier == "W"


def test_same_clock_hour_is_scored_as_this_sources_best_case():
    # An hourly mean has no single instant, so covering the photo's own hour is treated as
    # gap 0 and can reach tier A; an adjacent hour cannot.
    assert tier_for(candidate(station_type="official", distance_km=1.0,
                              match_basis="same_clock_hour", time_gap_min=28.0),
                    CONFIG) == "A"
    assert tier_for(candidate(station_type="official", distance_km=1.0,
                              match_basis="adjacent_hour", time_gap_min=58.0),
                    CONFIG) == "C"


def test_a_candidate_that_earns_no_tier_is_dropped_entirely():
    ranked, _ = rank_candidates([candidate(distance_km=99.0)], CONFIG)
    assert ranked == []


# --- position resolution -----------------------------------------------------------


def test_per_photo_gps_is_preferred_over_the_site_centroid():
    # A valley-wide set cannot be labelled from one centroid: EXIF GPS is metres-accurate
    # and the centroid gets worse the further the photo was taken from it.
    photo = {"id": "own_1", "dataset": "own", "site": "imadol"}
    lat, lon, how, problem = resolve_position(photo, {"own_1": (27.70, 85.30)}, {}, CONFIG)
    assert (lat, lon, how, problem) == (27.70, 85.30, "exif_gps", "")


def test_the_site_centroid_is_the_fallback_when_there_is_no_gps():
    photo = {"id": "own_1", "dataset": "own", "site": "imadol"}
    lat, lon, how, _ = resolve_position(photo, {}, {}, CONFIG)
    assert (lat, lon, how) == (27.66167, 85.34028, "site_config")


def test_a_photo_with_no_gps_and_an_unknown_site_is_reported_not_guessed():
    photo = {"id": "own_1", "dataset": "own", "site": "somewhere_new"}
    lat, lon, _, problem = resolve_position(photo, {}, {}, CONFIG)
    assert (lat, lon) == (None, None)
    assert "not in the config" in problem


def test_a_photo_with_gps_does_not_need_a_registered_site():
    # This is what lets photos from around the valley be labelled at all.
    photo = {"id": "own_1", "dataset": "own", "site": "somewhere_new"}
    lat, _, how, problem = resolve_position(photo, {"own_1": (27.70, 85.30)}, {}, CONFIG)
    assert (lat, how, problem) == (27.70, "exif_gps", "")


def test_mapillary_positions_come_from_its_own_metadata():
    photo = {"id": "mapillary_123", "dataset": "mapillary", "site": "pokhara"}
    lat, lon, how, _ = resolve_position(photo, {}, {"123": (28.20, 83.98)}, CONFIG)
    assert (lat, lon, how) == (28.20, 83.98, "photo_metadata")


# --- grouping, geography, time -----------------------------------------------------


def test_label_group_is_sequence_plus_hour():
    # Thirty frames from one drive-hour are ONE observation (CLAUDE.md).
    group = label_group_of({"id": "x", "sequence": "seq9"},
                           parse_utc("2026-12-06T02:43:55Z"))
    assert group == "seq9@2026-12-06T02:00:00Z"


def test_two_photos_minutes_apart_share_one_label_group():
    first = label_group_of({"id": "a", "sequence": "s"}, parse_utc("2026-12-06T02:01:00Z"))
    second = label_group_of({"id": "b", "sequence": "s"}, parse_utc("2026-12-06T02:59:00Z"))
    assert first == second


def test_a_photo_with_no_sequence_is_its_own_group():
    group = label_group_of({"id": "own_1", "sequence": ""},
                           parse_utc("2026-12-06T02:00:00Z"))
    assert group.startswith("own_1@")


def test_the_valley_bbox_is_applied():
    assert in_valley(27.66167, 85.34028, CONFIG["kathmandu_valley_bbox"])
    assert not in_valley(28.2096, 83.9856, CONFIG["kathmandu_valley_bbox"])  # Pokhara


def test_the_local_date_uses_nepals_forty_five_minute_offset():
    # 18:30 UTC is already the next day in Nepal (UTC+05:45), and a daily mean is published
    # against the local date, so this decides which day's mean a photo belongs to.
    assert nepal_local_date(parse_utc("2026-12-05T18:30:00Z")) == "2026-12-06"
    assert nepal_local_date(parse_utc("2026-12-05T18:00:00Z")) == "2026-12-05"


# --- config ------------------------------------------------------------------------


def test_extends_merges_the_parent_config(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "parent.yaml").write_text(
        "sites:\n  imadol:\n    latitude: 1.0\n    longitude: 2.0\nshared: parent\n",
        encoding="utf-8",
    )
    child = tmp_path / "configs" / "child.yaml"
    child.write_text("extends: configs/parent.yaml\nshared: child\nown_key: 1\n",
                     encoding="utf-8")
    config = load_config(child)
    assert config["sites"]["imadol"]["latitude"] == 1.0   # inherited
    assert config["shared"] == "child"                    # child wins
    assert config["own_key"] == 1


def test_the_real_config_loads_and_inherits_the_sites():
    config = load_config(Path("configs/label_all.yaml"))
    assert "imadol" in config["sites"]          # from label_station.yaml
    assert config["excluded_stations"]          # the blocklist is inherited too
    assert config["sources"]["openaq_hourly"]["enabled"] is True


# --- end to end --------------------------------------------------------------------


def write_manifest(path: Path, photos: list[dict[str, str]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for i, photo in enumerate(photos):
            row = {
                "id": f"own_{i:012d}", "path": f"p{i}.jpg",
                "taken_at_utc": "2026-12-06T02:10:00Z", "tz_assumed": "false",
                "site": "imadol", "source": "iphone", "view_type": "skyline",
                "camera": "iPhone", "sha256": f"{i:064d}", "sequence": "seq1",
                "dataset": "own", "label_quality": "unlabelled",
            }
            row.update(photo)
            writer.writerow(row)
    return path


def write_openaq(tmp_path: Path, stations, hourly) -> dict[str, Path]:
    station_file = tmp_path / "stations.csv"
    columns = ["station_id", "name", "latitude", "longitude", "station_type", "provider"]
    with station_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(stations)
    hourly_file = tmp_path / "hourly.csv"
    with hourly_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["station_id", "hour_utc", "pm25",
                                               "n_sensors", "source"])
        writer.writeheader()
        writer.writerows(hourly)
    return {
        "stations": station_file, "hourly": hourly_file,
        "measurements": tmp_path / "none.csv",
        "doenv_stations": tmp_path / "none.csv", "daily": tmp_path / "none.csv",
        "doenv_realtime": tmp_path / "no_dir",
    }


def test_end_to_end_labels_a_photo_and_records_the_rejected_offers(tmp_path):
    manifest = write_manifest(tmp_path / "manifest.csv", [{}])
    paths = write_openaq(
        tmp_path,
        [{"station_id": "1", "name": "Near", "latitude": 27.661062,
          "longitude": 85.347716, "station_type": "lowcost", "provider": "AirGradient"},
         {"station_id": "2", "name": "Far", "latitude": 27.63, "longitude": 85.36,
          "station_type": "lowcost", "provider": "AirGradient"}],
        [{"station_id": "1", "hour_utc": "2026-12-06T02:00:00Z", "pm25": "115.0",
          "n_sensors": "1", "source": "openaq"},
         {"station_id": "2", "hour_utc": "2026-12-06T02:00:00Z", "pm25": "90.0",
          "n_sensors": "1", "source": "openaq"}],
    )
    summary, rows = run(
        CONFIG, manifest, tmp_path / "labels.csv", tmp_path / "candidates.csv",
        paths=paths, own_meta_path=tmp_path / "no_meta.csv",
        mapillary_meta_path=tmp_path / "no_meta.csv",
    )
    assert summary["labelled"] == 1
    assert rows[0]["pm25_ugm3"] == "115.00"
    assert rows[0]["station"] == "Near"
    assert rows[0]["label_source"] == "openaq_hourly"
    assert rows[0]["position_source"] == "site_config"
    assert rows[0]["in_kathmandu_valley"] == "true"
    assert rows[0]["n_candidates"] == "2"
    assert rows[0]["station_spread_ugm3"] == "25.00"
    assert rows[0]["source_spread_ugm3"] == ""      # only one source offered

    # The rejected offer is kept, so the choice can be audited rather than trusted.
    candidates = list(csv.DictReader((tmp_path / "candidates.csv").open(encoding="utf-8")))
    assert [c["chosen"] for c in candidates] == ["true", "false"]
    assert candidates[1]["station"] == "Far"


def test_photos_with_no_source_in_range_are_reported_with_a_reason(tmp_path):
    manifest = write_manifest(tmp_path / "manifest.csv", [{}])
    paths = write_openaq(tmp_path, [], [])
    summary, rows = run(
        CONFIG, manifest, tmp_path / "labels.csv", tmp_path / "candidates.csv",
        paths=paths, own_meta_path=tmp_path / "no_meta.csv",
        mapillary_meta_path=tmp_path / "no_meta.csv",
    )
    assert summary["unlabelled"] == 1
    assert "no source had a reading" in rows[0]["unlabelled_reason"]


def test_label_groups_are_counted_not_photos(tmp_path):
    # Three frames in one sequence within one hour: one observation, not three.
    manifest = write_manifest(tmp_path / "manifest.csv", [
        {"taken_at_utc": "2026-12-06T02:01:00Z"},
        {"taken_at_utc": "2026-12-06T02:30:00Z"},
        {"taken_at_utc": "2026-12-06T02:59:00Z"},
    ])
    paths = write_openaq(
        tmp_path,
        [{"station_id": "1", "name": "Near", "latitude": 27.661062,
          "longitude": 85.347716, "station_type": "lowcost", "provider": "AirGradient"}],
        [{"station_id": "1", "hour_utc": "2026-12-06T02:00:00Z", "pm25": "115.0",
          "n_sensors": "1", "source": "openaq"}],
    )
    summary, _ = run(
        CONFIG, manifest, tmp_path / "labels.csv", tmp_path / "candidates.csv",
        paths=paths, own_meta_path=tmp_path / "no_meta.csv",
        mapillary_meta_path=tmp_path / "no_meta.csv",
    )
    assert summary["labelled"] == 3
    assert summary["label_groups"] == 1


def test_pretraining_datasets_are_never_matched_here(tmp_path):
    manifest = write_manifest(tmp_path / "manifest.csv", [
        {}, {"id": "india_nepal_x", "dataset": "india_nepal", "source": "kaggle",
             "label_quality": "D"},
    ])
    paths = write_openaq(tmp_path, [], [])
    summary, _ = run(
        CONFIG, manifest, tmp_path / "labels.csv", tmp_path / "candidates.csv",
        paths=paths, own_meta_path=tmp_path / "no_meta.csv",
        mapillary_meta_path=tmp_path / "no_meta.csv",
    )
    assert summary["photos"] == 1


def test_the_written_file_has_the_declared_columns(tmp_path):
    manifest = write_manifest(tmp_path / "manifest.csv", [{}])
    paths = write_openaq(tmp_path, [], [])
    run(CONFIG, manifest, tmp_path / "labels.csv", tmp_path / "candidates.csv",
        paths=paths, own_meta_path=tmp_path / "no_meta.csv",
        mapillary_meta_path=tmp_path / "no_meta.csv")
    rows = list(csv.DictReader((tmp_path / "labels.csv").open(encoding="utf-8")))
    assert list(rows[0]) == LABEL_COLUMNS


# --- distance as a covariate, not a filter (D53) -----------------------------------


def test_distance_bins_label_each_band():
    from src.label.match_all import distance_bin

    bins = [1.0, 2.0, 3.0, 5.0]
    assert distance_bin(0.74, bins) == "<=1km"
    assert distance_bin(1.77, bins) == "1-2km"
    assert distance_bin(2.50, bins) == "2-3km"
    assert distance_bin(3.79, bins) == "3-5km"
    assert distance_bin(7.00, bins) == ">5km"


def test_an_edge_distance_falls_in_the_lower_band():
    from src.label.match_all import distance_bin

    assert distance_bin(2.0, [1.0, 2.0, 3.0, 5.0]) == "1-2km"


def test_the_robustness_subset_is_marked(tmp_path):
    manifest = write_manifest(tmp_path / "manifest.csv", [{}])
    paths = write_openaq(
        tmp_path,
        [{"station_id": "1", "name": "Near", "latitude": 27.661062,
          "longitude": 85.347716, "station_type": "lowcost", "provider": "AirGradient"}],
        [{"station_id": "1", "hour_utc": "2026-12-06T02:00:00Z", "pm25": "50.0",
          "n_sensors": "1", "source": "openaq"}],
    )
    config = dict(CONFIG, distance_bins=[1.0, 2.0, 3.0, 5.0], robustness_radius_km=2.0)
    _, rows = run(config, manifest, tmp_path / "l.csv", tmp_path / "c.csv", paths=paths,
                  own_meta_path=tmp_path / "n.csv", mapillary_meta_path=tmp_path / "n.csv")
    assert rows[0]["within_2km"] == "true"
    assert rows[0]["distance_bin"] == "<=1km"


# --- outliers are flagged, never dropped (D53) -------------------------------------


def test_an_outlier_is_flagged_and_still_used():
    from src.label.match_all import flag_outlier

    # 138 against neighbours around 50: far out, but it is kept. A faulty sensor and a
    # genuine local spike are indistinguishable in one reading.
    median, deviation, flag = flag_outlier(138.0, [138.0, 50.0, 48.0, 52.0], CONFIG)
    assert median == "51.00"
    assert deviation == "+87.00"
    assert flag == "true"


def test_a_normal_reading_is_not_flagged():
    from src.label.match_all import flag_outlier

    _median, _deviation, flag = flag_outlier(52.0, [50.0, 48.0, 52.0, 54.0], CONFIG)
    assert flag == "false"


def test_nothing_is_flagged_without_enough_neighbours():
    from src.label.match_all import flag_outlier

    # Two stations cannot establish what "normal" is, so no claim is made either way.
    assert flag_outlier(138.0, [138.0, 50.0], CONFIG) == ("", "", "")


def test_the_ratio_test_does_not_fire_near_clean_air():
    from src.label.match_all import flag_outlier

    # 23.1 is 2.5x a median of 9.3, but the absolute gap is 13.8 ug/m3 and harmless.
    # Without the concentration floor this fired on ordinary good days.
    _median, _deviation, flag = flag_outlier(23.1, [23.1, 9.3, 8.0, 10.5, 9.0], CONFIG)
    assert flag == "false"


def test_the_ratio_test_fires_on_a_bad_day():
    from src.label.match_all import flag_outlier

    # Same factor of two, but at concentrations where it means something.
    _median, _deviation, flag = flag_outlier(200.0, [200.0, 90.0, 85.0, 95.0, 88.0], CONFIG)
    assert flag == "true"


def test_a_flagged_label_is_still_written_as_the_label(tmp_path):
    manifest = write_manifest(tmp_path / "manifest.csv", [{}])
    # Station 1 sits exactly on the site, so it wins on distance; the other three are
    # progressively further out and agree with each other.
    stations = [
        {"station_id": str(i), "name": f"S{i}", "latitude": lat, "longitude": 85.34028,
         "station_type": "lowcost", "provider": "AirGradient"}
        for i, lat in enumerate([27.66167, 27.67, 27.68, 27.69], start=1)
    ]
    hourly = [
        {"station_id": "1", "hour_utc": "2026-12-06T02:00:00Z", "pm25": "300.0",
         "n_sensors": "1", "source": "openaq"},
    ] + [
        {"station_id": str(i), "hour_utc": "2026-12-06T02:00:00Z", "pm25": "50.0",
         "n_sensors": "1", "source": "openaq"} for i in (2, 3, 4)
    ]
    paths = write_openaq(tmp_path, stations, hourly)
    summary, rows = run(CONFIG, manifest, tmp_path / "l.csv", tmp_path / "c.csv",
                        paths=paths, own_meta_path=tmp_path / "n.csv",
                        mapillary_meta_path=tmp_path / "n.csv")
    assert rows[0]["pm25_ugm3"] == "300.00"          # kept, not dropped
    assert rows[0]["label_outlier_flag"] == "true"   # but flagged
    assert summary["outliers"] == 1


# --- unregistered sites are flagged for naming (D53) -------------------------------


def test_an_unregistered_site_is_labelled_from_gps_but_flagged(tmp_path):
    manifest = write_manifest(tmp_path / "manifest.csv", [{"site": "somewhere_new"}])
    meta = tmp_path / "own_meta.csv"
    with meta.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "latitude", "longitude"])
        writer.writeheader()
        writer.writerow({"id": "own_000000000000", "latitude": "27.661062",
                         "longitude": "85.347716"})
    paths = write_openaq(
        tmp_path,
        [{"station_id": "1", "name": "Near", "latitude": 27.661062,
          "longitude": 85.347716, "station_type": "lowcost", "provider": "AirGradient"}],
        [{"station_id": "1", "hour_utc": "2026-12-06T02:00:00Z", "pm25": "50.0",
          "n_sensors": "1", "source": "openaq"}],
    )
    summary, rows = run(CONFIG, manifest, tmp_path / "l.csv", tmp_path / "c.csv",
                        paths=paths, own_meta_path=meta,
                        mapillary_meta_path=tmp_path / "n.csv")
    assert rows[0]["pm25_ugm3"] == "50.00"            # labelled, because GPS was there
    assert rows[0]["site_registered"] == "false"      # but the place still needs a name
    assert summary["unregistered_sites"] == ["somewhere_new"]


def test_a_registered_site_is_not_flagged(tmp_path):
    manifest = write_manifest(tmp_path / "manifest.csv", [{}])
    paths = write_openaq(tmp_path, [], [])
    summary, rows = run(CONFIG, manifest, tmp_path / "l.csv", tmp_path / "c.csv",
                        paths=paths, own_meta_path=tmp_path / "n.csv",
                        mapillary_meta_path=tmp_path / "n.csv")
    assert rows[0]["site_registered"] == "true"
    assert summary["unregistered_sites"] == []


# --- per-tier reporting (D53) ------------------------------------------------------


def test_label_groups_are_counted_per_tier(tmp_path):
    # Metrics must be quoted per tier, never pooled, so the summary has to give the
    # independent sample size for each tier separately.
    manifest = write_manifest(tmp_path / "manifest.csv", [
        {"sequence": "seqA"}, {"sequence": "seqB", "taken_at_utc": "2026-12-06T05:10:00Z"},
    ])
    paths = write_openaq(
        tmp_path,
        [{"station_id": "1", "name": "Official", "latitude": 27.661062,
          "longitude": 85.347716, "station_type": "official", "provider": "AirNow"},
         {"station_id": "2", "name": "Lowcost", "latitude": 27.661062,
          "longitude": 85.347716, "station_type": "lowcost", "provider": "AirGradient"}],
        [{"station_id": "1", "hour_utc": "2026-12-06T02:00:00Z", "pm25": "50.0",
          "n_sensors": "1", "source": "openaq"},
         {"station_id": "2", "hour_utc": "2026-12-06T05:00:00Z", "pm25": "60.0",
          "n_sensors": "1", "source": "openaq"}],
    )
    summary, _ = run(CONFIG, manifest, tmp_path / "l.csv", tmp_path / "c.csv",
                     paths=paths, own_meta_path=tmp_path / "n.csv",
                     mapillary_meta_path=tmp_path / "n.csv")
    assert summary["groups_by_tier"] == {"A": 1, "L": 1}
