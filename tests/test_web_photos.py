"""Tests for the winter web-archive collector (fetch_commons, web_photos, match_web)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from src.geo import haversine_km
from src.ingest.download_web_photos import downloadable, target_path
from src.ingest.fetch_commons import child_points, grid_points
from src.ingest.web_photos import (
    grade,
    is_phone,
    licence_ok,
    parse_exif_datetime,
    parse_gps_utc,
    parse_offset,
    parse_page,
    valid_coord,
)
from src.label.match_all import resolve_position
from src.label.match_web import groups, in_window, pm_band

PHONES = {
    "makes": ["apple", "samsung", "xiaomi"],
    "model_prefixes": {"sony": ["XQ-", "SO-"]},
}
LICENCES = {
    "allowed_prefixes": ["CC0", "CC BY", "Public domain"],
    "refused_substrings": ["Fair use", "All rights reserved"],
}
CONFIG = {"phones": PHONES, "licences": LICENCES}


# --- parsing ------------------------------------------------------------------------

def test_exif_datetime_is_naive_and_both_spellings_parse():
    assert parse_exif_datetime("2019:01:05 13:20:11") == datetime(2019, 1, 5, 13, 20, 11)
    assert parse_exif_datetime("2019-01-05 13:20") == datetime(2019, 1, 5, 13, 20)
    assert parse_exif_datetime("2019:01:05 13:20:11").tzinfo is None


@pytest.mark.parametrize("bad", ["0000:00:00 00:00:00", "1970:01:01 00:00:00", "", None,
                                 "2019:13:40 10:00:00", "taken in winter"])
def test_camera_default_and_garbage_dates_are_rejected(bad):
    assert parse_exif_datetime(bad) is None


def test_offset_and_gps_time():
    assert parse_offset("+05:45") == timedelta(hours=5, minutes=45)
    assert parse_offset("-03:00") == -timedelta(hours=3)
    assert parse_offset("NPT") is None
    assert parse_gps_utc("2019:01:05", "07:35:11") == datetime(2019, 1, 5, 7, 35, 11,
                                                               tzinfo=timezone.utc)
    assert parse_gps_utc("2019:01:05", [7, 35, 11.0]).hour == 7
    assert parse_gps_utc(None, "07:35:11") is None


def test_phone_detection_is_conservative():
    assert is_phone("Apple", "iPhone 12", PHONES)
    assert not is_phone("Apple", "iPad Air", PHONES)
    assert is_phone("samsung", "SM-M307F", PHONES)
    assert is_phone("SONY", "XQ-AT51", PHONES)
    assert not is_phone("SONY", "ILCE-7M3", PHONES)   # a Sony mirrorless, hand-set clock
    assert not is_phone("Canon", "Canon EOS 80D", PHONES)
    assert not is_phone("", "", PHONES)


def test_licence_gate_is_strict():
    assert licence_ok("CC BY-SA 4.0", LICENCES)
    assert licence_ok("CC0", LICENCES)
    assert licence_ok("Public domain", LICENCES)
    assert not licence_ok("Fair use", LICENCES)
    assert not licence_ok("", LICENCES)
    assert not licence_ok("Copyrighted", LICENCES)


def test_zero_zero_is_no_fix():
    assert valid_coord(0, 0) is None
    assert valid_coord("27.7", "85.3") == (27.7, 85.3)
    assert valid_coord("x", 85) is None


# --- grading --------------------------------------------------------------------------

def test_grades():
    assert grade("exif_gps", "exif_offset", True) == ("verified", "")
    assert grade("exif_gps", "gps_utc", True) == ("verified", "")
    assert grade("exif_gps", "exif_local_phone", True) == ("probable", "")
    assert grade("exif_gps", "exif_local_camera", True)[0] == "unverified"
    assert grade("page", "exif_offset", True)[0] == "unverified"   # place not verified
    assert grade("exif_gps", "exif_offset", False)[0] == "unverified"


def _page(exif=None, ext=None, coords=None, timestamp="2020-02-01T00:00:00Z", **info):
    return {
        "found_by": ["geosearch"],
        "fetched_at_utc": "2026-12-13T00:00:00Z",
        "page": {
            "pageid": 42, "title": "File:Test.jpg",
            "coordinates": coords or [],
            "categories": [{"title": "Category:Kathmandu"}],
            "imageinfo": [{
                "timestamp": timestamp, "user": "Someone", "mime": "image/jpeg",
                "thumburl": "https://upload.example/thumb/1024px-Test.jpg",
                "metadata": [{"name": k, "value": v} for k, v in (exif or {}).items()],
                "extmetadata": {k: {"value": v} for k, v in
                                (ext or {"LicenseShortName": "CC BY-SA 4.0"}).items()},
                **info,
            }],
        },
    }


def test_phone_with_gps_is_probable_and_assumes_nepal_time():
    row = parse_page(_page(exif={"DateTimeOriginal": "2020:01:10 13:00:00", "Make": "samsung",
                                 "Model": "SM-A505F", "GPSLatitude": 27.71,
                                 "GPSLongitude": 85.31}), CONFIG)
    assert row["verification"] == "probable"
    assert row["tz_assumed"] == "true"
    # 13:00 Nepal time is 07:15 UTC - the 45 minutes is the classic bug.
    assert row["taken_at_utc"] == "2020-01-10T07:15:00Z"
    assert row["coord_source"] == "exif_gps"
    assert row["sequence"] == "commons:Someone:2020-01-10"
    assert row["licence_ok"] == "true"


def test_explicit_offset_is_verified_and_used():
    row = parse_page(_page(exif={"DateTimeOriginal": "2020:01:10 13:00:00",
                                 "OffsetTimeOriginal": "+01:00", "Make": "Canon",
                                 "GPSLatitude": 27.71, "GPSLongitude": 85.31}), CONFIG)
    assert row["verification"] == "verified"
    assert row["tz_assumed"] == "false"
    assert row["taken_at_utc"] == "2020-01-10T12:00:00Z"   # a visitor's clock, corrected


def test_gps_utc_wins_and_clock_offset_is_recorded():
    row = parse_page(_page(exif={"DateTimeOriginal": "2020:01:10 08:00:00",
                                 "GPSDateStamp": "2020:01:10", "GPSTimeStamp": "07:15:00",
                                 "GPSLatitude": 27.71, "GPSLongitude": 85.31}), CONFIG)
    assert row["verification"] == "verified"
    assert row["taken_at_utc"] == "2020-01-10T07:15:00Z"
    assert row["clock_offset_vs_gps_min"] == "45"   # camera clock was 45 min off UTC


def test_page_coordinate_only_is_unverified_even_with_good_time():
    row = parse_page(_page(exif={"DateTimeOriginal": "2020:01:10 13:00:00",
                                 "OffsetTimeOriginal": "+05:45"},
                           coords=[{"lat": 27.7172, "lon": 85.324, "primary": True}]), CONFIG)
    assert row["verification"] == "unverified"
    assert row["coord_source"] == "page"
    assert "not EXIF GPS" in row["verification_reason"]


def test_photo_after_its_upload_is_implausible():
    row = parse_page(_page(exif={"DateTimeOriginal": "2024:01:10 13:00:00", "Make": "samsung",
                                 "GPSLatitude": 27.71, "GPSLongitude": 85.31},
                           timestamp="2020-02-01T00:00:00Z"), CONFIG)
    assert row["verification"] == "unverified"
    assert "implausible" in row["verification_reason"]


def test_html_is_stripped_from_credit_fields():
    row = parse_page(_page(ext={"LicenseShortName": "CC BY 4.0",
                                "Artist": '<a href="//x">Ram &amp; Sita</a>'}), CONFIG)
    assert row["artist"] == "Ram & Sita"


# --- tiling ---------------------------------------------------------------------------

def test_grid_covers_every_point_of_the_station_circle():
    centres = [("s", 27.70, 85.31)]
    radius_m = 2000
    points = grid_points(centres, 5.0, radius_m)
    # Sample the 5 km circle; every sample must lie inside some tile circle.
    for i in range(36):
        for frac in (0.0, 0.5, 1.0):
            import math
            ang = math.radians(i * 10)
            lat = 27.70 + frac * (5.0 / 111.32) * math.cos(ang)
            lon = 85.31 + frac * (5.0 / (111.32 * math.cos(math.radians(27.7)))) * math.sin(ang)
            assert min(haversine_km(lat, lon, p[0], p[1]) for p in points) <= radius_m / 1000 + 1e-6


def test_children_cover_the_parent_square():
    import math
    lat, lon, r = 27.70, 85.31, 1000.0
    kids = child_points(lat, lon, r)
    assert len(kids) == 4 and all(k[2] == 500.0 for k in kids)
    half_km = (r / 1000) * math.sqrt(2) / 2
    for corner_lat in (-1, 1):
        for corner_lon in (-1, 1):
            c_lat = lat + corner_lat * half_km / 111.32
            c_lon = lon + corner_lon * half_km / (111.32 * math.cos(math.radians(lat)))
            assert min(haversine_km(c_lat, c_lon, k[0], k[1]) for k in kids) <= 0.5 + 0.01


# --- labelling integration ------------------------------------------------------------

def test_resolve_position_uses_extra_gps_for_new_datasets():
    photo = {"id": "commons_1", "dataset": "commons", "site": ""}
    lat, lon, source, problem = resolve_position(photo, {}, {}, {"sites": {}},
                                                 {"commons_1": (27.7, 85.3)})
    assert (lat, lon, source, problem) == (27.7, 85.3, "photo_metadata", "")
    # Existing datasets are untouched by the new argument.
    lat, _lon, _src, problem = resolve_position(photo | {"id": "x"}, {}, {}, {"sites": {}}, {})
    assert lat is None and problem


SELECTION = {"image_mimes": ["image/jpeg"], "min_year": 2017, "winter_months": [12, 1, 2],
             "min_sun_elevation_deg": 5.0}


def _row(**kw):
    base = {"mime": "image/jpeg", "taken_at_utc": "2020-01-10T07:15:00Z",
            "latitude": "27.71", "longitude": "85.31"}
    return base | kw


def test_window_keeps_a_winter_midday_photo():
    row = _row()
    assert in_window(row, SELECTION) == (True, "")
    assert float(row["sun_elevation_deg"]) > 30


@pytest.mark.parametrize("change,reason", [
    ({"taken_at_utc": "2020-06-10T07:15:00Z"}, "not winter"),
    ({"taken_at_utc": "2016-01-10T07:15:00Z"}, "before official hourly PM2.5"),
    ({"taken_at_utc": "2020-01-10T15:00:00Z"}, "night or twilight (sun < 5 deg)"),
    ({"mime": "image/svg+xml"}, "not a photo (mime)"),
    ({"latitude": ""}, "no position"),
])
def test_window_drops(change, reason):
    assert in_window(_row(**change), SELECTION) == (False, reason)


def test_local_month_decides_winter_not_utc():
    # 2020-02-29 20:00 UTC is 1 March 01:45 in Nepal: not winter. (It is also night, so
    # use the date boundary the other way: 30 Nov 20:00 UTC = 1 Dec 01:45 local.)
    keep, why = in_window(_row(taken_at_utc="2020-02-29T20:00:00Z"), SELECTION)
    assert why == "not winter"


def test_groups_count_observations_not_photos():
    rows = [
        {"label_group": "a@1", "pm25_ugm3": "120", "label_quality": "B"},
        {"label_group": "a@1", "pm25_ugm3": "120", "label_quality": "B"},
        {"label_group": "b@2", "pm25_ugm3": "40", "label_quality": "W"},
        {"label_group": "c@3", "pm25_ugm3": "", "label_quality": ""},
    ]
    assert list(groups(rows)) == ["a@1"]
    assert sorted(groups(rows, sub_daily_only=False)) == ["a@1", "b@2"]


def test_pm_band_edges():
    assert pm_band(0) == "0-35"
    assert pm_band(35) == "35-60"
    assert pm_band(99.9) == "60-100"
    assert pm_band(100) == ">=100"


def test_download_gate_and_paths(tmp_path):
    assert downloadable({"licence_ok": "true", "thumb_url": "https://x/a.jpg"})
    assert not downloadable({"licence_ok": "false", "thumb_url": "https://x/a.jpg"})
    assert not downloadable({"licence_ok": "true", "thumb_url": ""})
    assert target_path(tmp_path, {"photo_id": "commons_1",
                                  "thumb_url": "https://x/1024px-a.JPG?x=1"}).name == "commons_1.jpg"
    assert target_path(tmp_path, {"photo_id": "commons_2",
                                  "thumb_url": "https://x/a.svg.png"}).suffix == ".png"
