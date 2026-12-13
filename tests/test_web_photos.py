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


# --- review + manifest entry (D69) ----------------------------------------------------

from pathlib import Path  # noqa: E402

from src.ingest.add_web_photos import manifest_row, select  # noqa: E402
from src.ingest.manifest import validate_row  # noqa: E402
from src.ingest.review_photos import load_decisions, record  # noqa: E402


def test_review_log_appends_and_newest_decision_wins(tmp_path):
    log = tmp_path / "review.csv"
    record("commons_1", "4", people=False, path=log)
    record("commons_1", "1", people=True, path=log)      # changed my mind
    record("commons_2", "3", people=False, path=log)
    assert len(log.read_text(encoding="utf-8").strip().splitlines()) == 4  # header + 3, nothing rewritten
    d = load_decisions(log)
    assert d["commons_1"]["decision"] == "keep" and d["commons_1"]["view_type"] == "skyline"
    assert d["commons_1"]["people"] == "true"
    assert d["commons_2"]["reason"] == "indoor"


def test_review_rejects_unknown_keys(tmp_path):
    with pytest.raises(ValueError):
        record("commons_1", "9", people=False, path=tmp_path / "r.csv")


def _label(pid, grade="probable"):
    return {"photo_id": pid, "verification": grade, "taken_at_utc": "2020-01-10T07:15:00Z",
            "tz_assumed": "true", "camera_make": "samsung", "camera_model": "SM-A505F",
            "label_group": f"commons:Someone:2020-01-10@2020-01-10T07:00:00Z"}


def test_both_gates_must_pass():
    labels = [_label("a"), _label("b"), _label("c"), _label("d", grade="unverified")]
    decisions = {"a": {"decision": "keep", "reason": ""},
                 "b": {"decision": "drop", "reason": "indoor"},
                 "d": {"decision": "keep", "reason": ""}}           # unverified: never enters
    kept, why = select(labels, decisions)
    assert [r["photo_id"] for r in kept] == ["a"]
    assert why["not reviewed yet"] == 1
    assert why["dropped in review: indoor"] == 1
    assert why["not probable/verified"] == 1


def test_manifest_row_is_valid_and_groups_by_photographer_day():
    row = manifest_row(_label("commons_5"), {"view_type": "skyline"},
                       Path("data/raw/photos/commons/commons_5.jpg"), "ab" * 32)
    assert validate_row(row) == []
    assert row["dataset"] == "commons" and row["label_quality"] == "unlabelled"
    assert row["sequence"] == "commons:Someone:2020-01-10"
    assert row["path"] == "data/raw/photos/commons/commons_5.jpg"   # forward slashes


# --- news photos (D70) ------------------------------------------------------------------

from datetime import date  # noqa: E402

from src.ingest.fetch_news import (  # noqa: E402
    article_date, file_photo, parse_article, relevant, upload_date,
)

NEWS_CFG = {"file_photo_words": ["file photo", "archive"], "file_photo_gap_days": 2}


def test_upload_dates_from_both_outlets():
    assert upload_date("https://x/wp-content/uploads/2018/01/a.jpg") == (date(2018, 1, 1), "month")
    assert upload_date("https://media.x/1/feature_images/20230901060936_abc.jpg") == (date(2023, 9, 1), "day")
    assert upload_date("https://x/a.jpg") == (None, "")


def test_article_date_is_nepal_local():
    # 20:30 UTC on the 4th is already 02:15 on the 5th in Kathmandu.
    assert article_date("2023-01-04T20:30:00+00:00")[0] == date(2023, 1, 5)
    assert article_date("2026-04-23T15:22:38+05:45") == (date(2026, 4, 23), "2026-04-23 15:22")
    assert article_date("") == (None, "")


def test_file_photo_detection():
    # The real case found while probing: a 2026-04 article with a 2018-01 upload.
    assert file_photo("", date(2018, 1, 1), "month", date(2026, 4, 23), NEWS_CFG)[0]
    assert file_photo("", date(2026, 4, 1), "month", date(2026, 4, 23), NEWS_CFG) == (False, "")
    assert file_photo("", date(2023, 9, 1), "day", date(2025, 10, 23), NEWS_CFG)[0]
    assert file_photo("", date(2025, 10, 22), "day", date(2025, 10, 23), NEWS_CFG) == (False, "")
    assert file_photo("Smog over Kathmandu. File photo", None, "", date(2025, 1, 1), NEWS_CFG)[0]


def test_parser_reads_meta_figures_and_captions():
    page = """<html><head><title>T</title>
      <meta property="og:title" content="Smog chokes Kathmandu">
      <meta property="og:image" content="/wp-content/uploads/2024/01/smog.jpg">
      <meta property="article:published_time" content="2024-01-10T09:00:00+05:45"></head>
      <body><script>var x = "pollution";</script>
      <figure><img data-src="/wp-content/uploads/2024/01/b.jpg" alt="haze">
      <figcaption>Haze over the valley. Photo: Ram Shrestha</figcaption></figure>
      <p>Kathmandu air quality is hazardous.</p></body></html>"""
    a = parse_article(page, "https://english.onlinekhabar.com/x.html")
    assert a["title"] == "Smog chokes Kathmandu"
    assert a["images"][0]["src"] == "https://english.onlinekhabar.com/wp-content/uploads/2024/01/smog.jpg"
    assert a["images"][1]["caption"].startswith("Haze over the valley")
    assert "var x" not in a["text"]
    rules = {"place": ["kathmandu"], "air": ["air quality"], "exclude_title": ["delhi"]}
    assert relevant(a, rules)
    assert not relevant(a | {"title": "Delhi smog"}, rules)


def test_furniture_filter_checks_the_file_name_not_the_path():
    from src.ingest.fetch_news import image_ok
    outlet = {"image_hosts": ["english.onlinekhabar.com/wp-content/uploads"]}
    cfg = {"skip_image_substrings": ["ads", "logo", "author"]}
    # "uploads" contains "ads": this rejected every Onlinekhabar photo once.
    assert image_ok("https://english.onlinekhabar.com/wp-content/uploads/2021/01/IMG_8744-1024x683.jpg", outlet, cfg)
    assert not image_ok("https://english.onlinekhabar.com/wp-content/uploads/2021/01/site-logo.png", outlet, cfg)
    assert not image_ok("https://english.onlinekhabar.com/wp-content/themes/x/img/author-img.png", outlet, cfg)


def test_news_items_sort_by_pm_and_unknown_last(tmp_path):
    from src.ingest.review_photos import load_news_items
    img = tmp_path / "a.jpg"; img.write_bytes(b"x")
    table = tmp_path / "news.csv"
    cols = ["photo_id", "file", "pm25_article_day", "article_date", "article_title",
            "article_url", "outlet", "file_photo", "caption"]
    rows = [["n1", str(img), "50", "2021-03-01", "t", "u1", "nt", "false", ""],
            ["n2", str(img), "", "2021-03-02", "t", "u2", "nt", "true", ""],
            ["n3", str(img), "200", "2021-03-03", "t", "u3", "nt", "false", ""],
            ["n4", "", "300", "2021-03-04", "t", "u4", "nt", "false", ""]]   # not downloaded
    table.write_text("\n".join([",".join(cols)] + [",".join(r) for r in rows]) + "\n", encoding="utf-8")
    items = load_news_items(table)
    assert [it["photo_id"] for it in items] == ["n3", "n1", "n2"]
    assert "FILE PHOTO" in items[2]["camera"]


def test_aqi_quotes_and_note():
    from src.ingest.fetch_news import aqi_quoted
    from src.ingest.review_photos import news_pm_note
    assert aqi_quoted("The AQI reached 320 at Ratnapark, AQI 380 later; AQI 320 again") == "320;380"
    assert aqi_quoted("PM2.5 was 2021 levels") == ""
    note = news_pm_note({"aqi_article_day": "162", "pm25_article_day": "77.6", "aqi_peak_hour": "210",
                         "aqi_doenv_valley_max": "190", "doenv_valley_max_station": "Ratnapark",
                         "aqi_quoted_in_article": "320;380"})
    assert "day mean AQI 162 (78" in note and "worst hour AQI 210" in note
    assert "Ratnapark" in note and "article says AQI 320 / 380" in note
    assert news_pm_note({}) == "no station data for the article date"


# --- hand-supplied leads (D70 addendum) -------------------------------------------------

def test_whatsapp_filename_time():
    from src.ingest.fetch_news import filename_time
    url = "https://assets-cdn.kathmandupost.com/uploads/source/news/2026/news/WhatsAppImage20261209at45300PM-1796814845.jpg"
    assert filename_time(url) == datetime(2026, 12, 9, 16, 53, 0)
    assert filename_time("https://x/uploads/WhatsApp Image 2025-01-21 at 09.15.02 AM.jpg") == datetime(2025, 1, 21, 9, 15, 2)
    assert filename_time("https://x/uploads/IMG_1234.jpg") is None


def test_lead_images_same_site_content_only_and_cut_at_related():
    from src.ingest.fetch_news import lead_images
    page = ('<img src="https://assets-cdn.kathmandupost.com/uploads/source/news/a.jpg">'
            '<img src="https://jcss-cdn.kathmandupost.com/assets/images/logo.png">'
            '<img src="https://openweathermap.org/img/w/01d.png">'
            '<img src="https://assets-cdn.kathmandupost.com/uploads/source/news/b.jpg?w=900">'
            '<h2>Related News</h2><img src="https://assets-cdn.kathmandupost.com/uploads/source/news/c.jpg">')
    cfg = {"lead_cut_markers": ["Related News"], "skip_image_substrings": ["logo"], "lead_max_images": 40}
    got = lead_images(page, "https://kathmandupost.com/visual-stories/x", cfg)
    assert got == ["https://assets-cdn.kathmandupost.com/uploads/source/news/a.jpg",
                   "https://assets-cdn.kathmandupost.com/uploads/source/news/b.jpg"]


def test_agency_metadata_reads_date_taken():
    from src.ingest.fetch_news import agency_metadata
    page = ('<meta property="og:description" content="Air pollution rises in Kathmandu">'
            '<meta property="og:image" content="https://www.nurphoto.com/photo/1/picture/photo">'
            '<div>Date taken</div> <div>10 December 2026</div><div>Location</div>')
    meta = agency_metadata(page)
    assert meta["date_taken"] == "10 December 2026"
    assert meta["caption"] == "Air pollution rises in Kathmandu"


def test_lead_date_prefers_list_then_url_then_metadata():
    from src.ingest.fetch_news import lead_publication_date
    kp = "https://kathmandupost.com/visual-stories/2026/12/09/kathmandu-under-a-veil-of-haze"
    # The Kathmandu Post's metadata placeholder must never win over the URL.
    assert lead_publication_date({}, kp, "2015-02-05T00:00:00+05:45")[0] == date(2026, 12, 9)
    assert lead_publication_date({"published": "2026-12-08"}, kp, "")[2] == "lead_list"
    assert lead_publication_date({}, "https://x/story/1", "2025-01-21T10:00:00+05:45")[2] == "page_metadata"
