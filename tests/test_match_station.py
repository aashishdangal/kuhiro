import csv
from pathlib import Path

import pytest

from src.ingest.manifest import COLUMNS as MANIFEST_COLUMNS
from src.label.match_station import COLUMNS, haversine_km, load_config, match

CONFIG = {
    "sites": {"imadol": {"latitude": 27.6594, "longitude": 85.3419}},
    "matching": {"max_time_gap_min": 30, "max_distance_km": 10.0, "exclude_censored": True},
    "tiers": {"B": {"max_distance_km": 2.0, "max_time_gap_min": 60},
              "C": {"max_distance_km": 10.0, "max_time_gap_min": 180}},
}


def write_manifest(path: Path, photos: list[dict[str, str]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for i, photo in enumerate(photos):
            row = {
                "id": f"own_{i:012d}", "path": f"data/raw/photos/rig/p{i}.jpg",
                "taken_at_utc": "2026-12-01T05:30:00Z", "tz_assumed": "false",
                "site": "imadol", "source": "rig-pi", "view_type": "skyline",
                "camera": "imx708", "sha256": f"{i:064d}", "dataset": "own",
                "label_quality": "unlabelled",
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


def test_a_photo_gets_the_nearby_reading_as_tier_c(tmp_path):
    rows = run(tmp_path, [{}], [{"reading_time_utc": "2026-12-01T05:41:00Z"}])
    assert len(rows) == 1
    row = rows[0]
    assert row["pm25_ugm3"] == "86.49"
    assert row["label_quality"] == "C"          # 4.9 km is outside tier B's 2 km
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
    assert "within 30 min" in rows[0]["unlabelled_reason"]


def test_a_months_stale_reading_does_not_label(tmp_path):
    # Real hazard: Pulchowk ICE Labs answered on 2026-10-29 with a reading from
    # 2026-08-05. Without the time window that would have become a label.
    rows = run(tmp_path, [{}], [{"reading_time_utc": "2026-08-05T02:29:00Z"}])
    assert rows[0]["pm25_ugm3"] == ""


def test_a_station_beyond_the_radius_does_not_label(tmp_path):
    # Dhulikhel's nearest live station is 17.8 km away: outside tier C.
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


def test_the_repo_config_loads_and_has_imadol_only():
    config = load_config(Path("configs/label_station.yaml"))
    assert list(config["sites"]) == ["imadol"]
    assert config["matching"]["max_distance_km"] == 10.0
