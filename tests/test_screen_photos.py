"""Screening triages photos for label-ability without touching anything."""

from datetime import datetime, timezone
from pathlib import Path

from src.ingest.screen_photos import best_tier, covers, nearest, screen

TIERS = {
    "A": {"max_distance_km": 2.0, "max_time_gap_min": 60, "station_type": "official"},
    "B": {"max_distance_km": 5.0, "max_time_gap_min": 60, "station_type": "official"},
    "C": {"max_distance_km": 5.0, "max_time_gap_min": 60, "station_type": "official"},
    "L": {"max_distance_km": 5.0, "max_time_gap_min": 60},
}
# Phora Durbar (official, central Kathmandu) and a low-cost sensor near Imadol.
STATIONS = [
    {"station_id": "3460", "name": "Phora Durbar", "latitude": "27.7119",
     "longitude": "85.3159", "station_type": "official",
     "first_hour_utc": "2017-01-01T00:00:00Z", "last_hour_utc": "2026-12-01T00:00:00Z"},
    {"station_id": "99", "name": "Imadol GD Labs", "latitude": "27.6620",
     "longitude": "85.3400", "station_type": "lowcost",
     "first_hour_utc": "2024-03-01T00:00:00Z", "last_hour_utc": "2026-12-01T00:00:00Z"},
]


def test_only_an_official_station_can_earn_the_top_tiers():
    assert best_tier(1.0, "official", TIERS) == "A"
    assert best_tier(4.0, "official", TIERS) == "B"
    # The same distance from a low-cost sensor cannot beat L, however close.
    assert best_tier(1.0, "lowcost", TIERS) == "L"
    assert best_tier(0.1, "lowcost", TIERS) == "L"


def test_beyond_the_radius_there_is_no_tier_at_all():
    assert best_tier(9.0, "official", TIERS) is None
    assert best_tier(5.001, "lowcost", TIERS) is None


def test_nearest_can_be_restricted_to_official_stations():
    imadol = (27.66167, 85.34028)
    any_station, any_km = nearest(STATIONS, *imadol)
    official, official_km = nearest(STATIONS, *imadol, official_only=True)
    assert any_station["name"] == "Imadol GD Labs"
    assert any_km < 1.0
    # The nearest official station is kilometres away - this is the D39 finding.
    assert official["name"] == "Phora Durbar"
    assert official_km > 5.0


def test_coverage_is_a_date_range_check():
    old = datetime(2020, 6, 1, tzinfo=timezone.utc)
    recent = datetime(2026, 6, 1, tzinfo=timezone.utc)
    assert covers(STATIONS[0], old) is True        # official, reporting since 2017
    assert covers(STATIONS[1], old) is False       # low-cost, only since 2024
    assert covers(STATIONS[1], recent) is True


def test_coverage_is_unknown_before_the_history_fetch_finishes():
    pending = {"first_hour_utc": "", "last_hour_utc": ""}
    assert covers(pending, datetime(2020, 6, 1, tzinfo=timezone.utc)) is None


def _photo(path: Path, when: str, lat_dms, lon_dms) -> None:
    from PIL import Image
    image = Image.new("RGB", (32, 24), "gray")
    exif = image.getexif()
    exif[271], exif[272] = "Apple", "iPhone 11"
    sub = exif.get_ifd(0x8769)
    sub[36867], sub[36880] = when, "+05:45"
    gps = exif.get_ifd(0x8825)
    gps[1], gps[2] = "N", lat_dms
    gps[3], gps[4] = "E", lon_dms
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, "JPEG", exif=exif)


def test_a_photo_near_an_official_station_is_reported_as_such(tmp_path):
    # 27 42 43 N, 85 18 57 E - a few hundred metres from Phora Durbar.
    _photo(tmp_path / "central.jpg", "2020:02:10 11:00:00",
           (27.0, 42.0, 43.0), (85.0, 18.0, 57.0))
    results, problems = screen([tmp_path / "central.jpg"], STATIONS, TIERS, 5.0)
    assert problems == []
    row = results[0]
    assert row["official"]["name"] == "Phora Durbar"
    assert row["official_km"] < 2.0
    assert row["official_tier"] == "A"
    assert row["official_covered"] is True       # AirNow reaches back to 2017


def test_a_2020_photo_at_imadol_has_no_station_reporting_then(tmp_path):
    # 27 39 42 N, 85 20 25 E - the Imadol rooftop.
    _photo(tmp_path / "imadol2020.jpg", "2020:02:10 11:00:00",
           (27.0, 39.0, 42.0), (85.0, 20.0, 25.0))
    results, _ = screen([tmp_path / "imadol2020.jpg"], STATIONS, TIERS, 5.0)
    row = results[0]
    # A sensor is close enough, but it did not exist in 2020.
    assert row["nearest"]["name"] == "Imadol GD Labs"
    assert row["tier"] == "L"
    assert row["covered"] is False
    # And the nearest official station is out of range, so there is no fallback.
    assert row["official_tier"] is None


def test_a_photo_with_stripped_metadata_is_reported_not_guessed(tmp_path):
    from PIL import Image
    stripped = tmp_path / "whatsapp.jpg"
    Image.new("RGB", (32, 24), "gray").save(stripped, "JPEG")
    results, problems = screen([stripped], STATIONS, TIERS, 5.0)
    assert results == []
    assert len(problems) == 1 and "whatsapp.jpg" in problems[0]


def test_a_photo_with_time_but_no_gps_is_reported(tmp_path):
    from PIL import Image
    image = Image.new("RGB", (32, 24), "gray")
    exif = image.getexif()
    exif.get_ifd(0x8769)[36867] = "2020:02:10 11:00:00"
    (tmp_path / "nogps.jpg").parent.mkdir(parents=True, exist_ok=True)
    image.save(tmp_path / "nogps.jpg", "JPEG", exif=exif)
    results, problems = screen([tmp_path / "nogps.jpg"], STATIONS, TIERS, 5.0)
    assert results == []
    assert any("no GPS" in note for note in problems)
