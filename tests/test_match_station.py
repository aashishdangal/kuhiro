import csv
from pathlib import Path

import pytest

from src.ingest.manifest import COLUMNS as MANIFEST_COLUMNS
from src.label.match_station import (
    COLUMNS,
    haversine_km,
    load_config,
    match,
    write_back_tiers,
)

# Tiers follow docs/data_collection.md 7.5 as adopted in log.md D23. A rule asking for
# an official station is closed to any sensor not named in official_stations.
CONFIG = {
    "sites": {"imadol": {"latitude": 27.6594, "longitude": 85.3419}},
    "matching": {"max_time_gap_min": 60, "max_distance_km": 5.0, "exclude_censored": True},
    "official_stations": [],
    "tiers": {
        "A": {"max_distance_km": 2.0, "max_time_gap_min": 30, "station_type": "official"},
        "B": {"max_distance_km": 5.0, "max_time_gap_min": 30, "station_type": "official"},
        "C": {"max_distance_km": 5.0, "max_time_gap_min": 60, "station_type": "official"},
        "L": {"max_distance_km": 5.0, "max_time_gap_min": 60, "station_type": "lowcost"},
    },
}


def write_manifest(path: Path, photos: list[dict[str, str]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for i, photo in enumerate(photos):
            row = {
                "id": f"own_{i:012d}", "path": f"data/raw/photos/rig/p{i}.jpg",
                "taken_at_utc": "2026-12-01T05:30:00Z", "tz_assumed": "false",
                "site": "imadol", "source": "iphone", "view_type": "skyline",
                "camera": "iPhone 15 Pro Max", "sha256": f"{i:064d}", "sequence": "",
                "dataset": "own", "label_quality": "unlabelled",
            }
            row.update(photo)
            writer.writerow(row)
    return path


def write_measurements(path: Path, readings: list[dict[str, str]]) -> Path:
    from src.label.station_log import COLUMNS as M
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=M)
        writer.writeheader()
        for reading in readings:
            row = {c: "" for c in M}
            row.update({
                "station_id": "A2315905", "station": "Kalikasthan, Ghattekulo",
                "latitude": "27.701371", "longitude": "85.32681",
                "pm25_aqi": "167", "pm25_ugm3": "86.49", "pm25_ugm3_halfwidth": "0.97",
                "aqi_censored": "false", "breakpoint_table": "legacy",
                "snapshot": "station_log_2026-12-06.csv",
            })
            row.update(reading)
            writer.writerow(row)
    return path


def run(tmp_path, photos, readings, config=None) -> list[dict[str, str]]:
    manifest = write_manifest(tmp_path / "manifest.csv", photos)
    measurements = write_measurements(tmp_path / "measurements.csv", readings)
    out = tmp_path / "labels.csv"
    match(config or CONFIG, manifest, measurements, out)
    return list(csv.DictReader(out.open(encoding="utf-8")))


def test_haversine_against_a_known_distance():
    # Kalikasthan to the Imadol site: about 4.9 km.
    assert haversine_km(27.6594, 85.3419, 27.701371, 85.32681) == pytest.approx(4.9, abs=0.2)


def test_an_unverified_station_can_only_reach_tier_l(tmp_path):
    # Kalikasthan is not in official_stations, so it counts as low-cost however close
    # it is: tiers A-C are closed to it (log.md D19, D23).
    rows = run(tmp_path, [{}], [{"reading_time_utc": "2026-12-01T05:41:00Z"}])
    assert len(rows) == 1
    row = rows[0]
    assert row["pm25_ugm3"] == "86.49"
    assert row["label_quality"] == "L"
    assert row["station_type"] == "lowcost"
    assert row["time_gap_min"] == "11.0"        # reading 11 min after the photo
    assert float(row["station_distance_km"]) == pytest.approx(4.9, abs=0.2)
    assert row["station_id"] == "A2315905"
    assert row["snapshot"] == "station_log_2026-12-06.csv"
    assert row["humidity_corrected"] == "false"
    assert row["unlabelled_reason"] == ""
    assert list(row) == COLUMNS


def test_the_closest_reading_in_time_wins(tmp_path):
    rows = run(tmp_path, [{}], [
        {"reading_time_utc": "2026-12-01T05:11:00Z", "pm25_ugm3": "40.0"},
        {"reading_time_utc": "2026-12-01T05:41:00Z", "pm25_ugm3": "86.49"},
    ])
    assert rows[0]["pm25_ugm3"] == "86.49"
    assert rows[0]["time_gap_min"] == "11.0"


def test_a_reading_outside_the_window_does_not_label(tmp_path):
    rows = run(tmp_path, [{}], [{"reading_time_utc": "2026-12-01T09:00:00Z"}])
    assert rows[0]["pm25_ugm3"] == ""
    assert "within 60 min" in rows[0]["unlabelled_reason"]


def test_an_official_station_at_the_same_distance_earns_tier_b(tmp_path):
    config = {**CONFIG, "official_stations": ["A2315905"]}
    rows = run(tmp_path, [{}], [{"reading_time_utc": "2026-12-01T05:41:00Z"}], config)
    assert rows[0]["label_quality"] == "B"      # 4.9 km, 11 min gap, official
    assert rows[0]["station_type"] == "official"


def test_an_official_station_within_two_km_earns_tier_a(tmp_path):
    config = {**CONFIG, "official_stations": ["Kalikasthan, Ghattekulo"]}
    rows = run(tmp_path, [{}], [{"reading_time_utc": "2026-12-01T05:41:00Z",
                                 "latitude": "27.6594", "longitude": "85.3419"}], config)
    assert rows[0]["label_quality"] == "A"


def test_an_official_station_beyond_the_half_hour_drops_to_tier_c(tmp_path):
    config = {**CONFIG, "official_stations": ["A2315905"]}
    rows = run(tmp_path, [{}], [{"reading_time_utc": "2026-12-01T06:15:00Z"}], config)
    assert rows[0]["label_quality"] == "C"      # 45 min gap: outside B, inside C


def test_a_months_stale_reading_does_not_label(tmp_path):
    # Real hazard: Pulchowk ICE Labs answered on 2026-10-29 with a reading from
    # 2026-08-05. Without the time window that would have become a label.
    rows = run(tmp_path, [{}], [{"reading_time_utc": "2026-08-05T02:29:00Z"}])
    assert rows[0]["pm25_ugm3"] == ""


def test_a_station_beyond_the_radius_does_not_label(tmp_path):
    # Dhulikhel's nearest live station is 17.8 km away: outside the 5 km radius.
    rows = run(tmp_path, [{}],
               [{"reading_time_utc": "2026-12-01T05:41:00Z",
                 "latitude": "27.74857", "longitude": "85.549052"}])
    assert rows[0]["pm25_ugm3"] == ""
    assert "no station within" in rows[0]["unlabelled_reason"]


def test_a_censored_reading_is_not_used_as_a_label(tmp_path):
    rows = run(tmp_path, [{}], [{"reading_time_utc": "2026-12-01T05:41:00Z",
                                 "pm25_aqi": "500", "aqi_censored": "true"}])
    assert rows[0]["pm25_ugm3"] == ""


def test_a_reading_with_no_concentration_is_not_used(tmp_path):
    rows = run(tmp_path, [{}], [{"reading_time_utc": "2026-12-01T05:41:00Z",
                                 "pm25_ugm3": "", "missing_reason": "aqi_zero_treated_as_fault"}])
    assert rows[0]["pm25_ugm3"] == ""


def test_a_site_missing_from_the_config_is_reported(tmp_path):
    rows = run(tmp_path, [{"site": "dhulikhel"}], [{"reading_time_utc": "2026-12-01T05:41:00Z"}])
    assert rows[0]["pm25_ugm3"] == ""
    assert "not in the config" in rows[0]["unlabelled_reason"]


def test_external_photos_are_not_matched_here(tmp_path):
    rows = run(tmp_path,
               [{"dataset": "india_nepal", "site": "biratnagar", "label_quality": "D"}],
               [{"reading_time_utc": "2026-12-01T05:41:00Z"}])
    assert rows == []


def test_every_photo_produces_exactly_one_row(tmp_path):
    rows = run(tmp_path, [{}, {"taken_at_utc": "2026-12-01T20:00:00Z"}],
               [{"reading_time_utc": "2026-12-01T05:41:00Z"}])
    assert len(rows) == 2
    assert [r["taken_at_utc"] for r in rows] == [
        "2026-12-01T05:30:00Z", "2026-12-01T20:00:00Z"]


def test_the_repo_config_loads_with_the_sites_we_actually_hold_photos_for():
    config = load_config(Path("configs/label_station.yaml"))
    # Imadol is the main site; "kathmandu_valley_other" is the umbrella for 20 handheld
    # photos at 15 scattered valley places (D54), matched on their own EXIF GPS rather
    # than on its centroid; "other" is one logged session on 2026-11-21 whose real place
    # name is still unknown (D36). Dhulikhel stays absent (D17).
    assert list(config["sites"]) == ["imadol", "kathmandu_valley_other", "other"]
    assert "dhulikhel" not in config["sites"]
    assert config["matching"]["max_distance_km"] == 5.0
    assert list(config["tiers"]) == ["A", "B", "C", "L"]
    # No station has been verified as official yet, so nothing can beat tier L.
    assert config["official_stations"] == []


# --- writing the earned tier back into the manifest -------------------------------


def read_manifest(path: Path) -> list[dict[str, str]]:
    return list(csv.DictReader(path.open(encoding="utf-8")))


def test_write_back_sets_the_earned_tier(tmp_path):
    manifest = write_manifest(tmp_path / "manifest.csv", [{}])
    measurements = write_measurements(
        tmp_path / "measurements.csv", [{"reading_time_utc": "2026-12-01T05:41:00Z"}]
    )
    _, rows = match(CONFIG, manifest, measurements, tmp_path / "labels.csv")
    counts = write_back_tiers(rows, manifest)

    assert counts == {"rows": 1, "changed": 1, "cleared": 0, "not_matched": 0}
    assert read_manifest(manifest)[0]["label_quality"] == "L"


def test_write_back_leaves_an_unlabelled_photo_unlabelled(tmp_path):
    # The reading is 5 hours away, well outside the 60-minute window.
    manifest = write_manifest(tmp_path / "manifest.csv", [{}])
    measurements = write_measurements(
        tmp_path / "measurements.csv", [{"reading_time_utc": "2026-12-01T10:30:00Z"}]
    )
    _, rows = match(CONFIG, manifest, measurements, tmp_path / "labels.csv")
    counts = write_back_tiers(rows, manifest)

    assert counts["changed"] == 0
    assert read_manifest(manifest)[0]["label_quality"] == "unlabelled"


def test_write_back_clears_a_tier_whose_reading_has_gone(tmp_path):
    # A photo that already carries a tier, but this run can no longer label it: the
    # manifest must stop claiming a label rather than keep a stale one.
    manifest = write_manifest(tmp_path / "manifest.csv", [{"label_quality": "L"}])
    measurements = write_measurements(
        tmp_path / "measurements.csv", [{"reading_time_utc": "2026-12-01T10:30:00Z"}]
    )
    _, rows = match(CONFIG, manifest, measurements, tmp_path / "labels.csv")
    counts = write_back_tiers(rows, manifest)

    assert counts["cleared"] == 1
    assert read_manifest(manifest)[0]["label_quality"] == "unlabelled"


def test_write_back_touches_nothing_but_label_quality(tmp_path):
    manifest = write_manifest(tmp_path / "manifest.csv", [{}])
    before = read_manifest(manifest)[0]
    measurements = write_measurements(
        tmp_path / "measurements.csv", [{"reading_time_utc": "2026-12-01T05:41:00Z"}]
    )
    _, rows = match(CONFIG, manifest, measurements, tmp_path / "labels.csv")
    write_back_tiers(rows, manifest)

    after = read_manifest(manifest)[0]
    assert list(after) == MANIFEST_COLUMNS
    for column in MANIFEST_COLUMNS:
        if column != "label_quality":
            assert after[column] == before[column], column


def test_write_back_leaves_other_datasets_alone(tmp_path):
    # A pretraining photo carries tier D, which the station matcher never sees. Its cell
    # must survive untouched - clearing it would destroy a label we did not produce.
    manifest = write_manifest(tmp_path / "manifest.csv", [
        {},
        {"id": "india_nepal_x", "dataset": "india_nepal", "source": "kaggle",
         "label_quality": "D"},
    ])
    measurements = write_measurements(
        tmp_path / "measurements.csv", [{"reading_time_utc": "2026-12-01T05:41:00Z"}]
    )
    _, rows = match(CONFIG, manifest, measurements, tmp_path / "labels.csv")
    counts = write_back_tiers(rows, manifest)

    assert counts["not_matched"] == 1
    kept = {r["id"]: r["label_quality"] for r in read_manifest(manifest)}
    assert kept["own_000000000000"] == "L"
    assert kept["india_nepal_x"] == "D"


def test_write_back_refuses_a_header_it_does_not_recognise(tmp_path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("id,label_quality\nown_1,unlabelled\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="manifest header"):
        write_back_tiers([{"photo_id": "own_1", "label_quality": "L"}], manifest)


def test_write_back_refuses_a_non_station_tier(tmp_path):
    manifest = write_manifest(tmp_path / "manifest.csv", [{}])
    with pytest.raises(ValueError, match="station tier"):
        write_back_tiers(
            [{"photo_id": "own_000000000000", "label_quality": "D"}], manifest
        )
