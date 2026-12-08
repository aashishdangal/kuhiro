"""Ingest of handheld iPhone photos: time, sessions, sites, derivatives, schema."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.ingest.add_photos import (MAX_EDGE_PX, SIDECAR_COLUMNS, assign_sessions,
                                   build_records, exif_moment, find_photos,
                                   load_known_hashes, load_session_log, read_exif,
                                   render_derivative, sequence_id, sha256_file,
                                   stored_path)
from src.ingest.manifest import COLUMNS, validate_row

SITES = {"imadol": {"latitude": 27.66167, "longitude": 85.34028},
         "other": {"latitude": 27.62522, "longitude": 85.35921}}


def _make_jpeg(path: Path, when: str = "2026:12:06 14:46:03", offset: str = "+05:45",
               colour: str = "gray", gps: bool = True, size=(64, 48)) -> None:
    """A tiny JPEG carrying the EXIF the ingest reads, GPS included."""
    from PIL import Image
    image = Image.new("RGB", size, colour)
    exif = image.getexif()
    exif[271], exif[272] = "Apple", "iPhone 15 Pro Max"
    sub = exif.get_ifd(0x8769)
    sub[36867] = when
    if offset:
        sub[36880] = offset
    sub[34855], sub[33437], sub[37386] = 64, 1.78, 6.765
    if gps:
        gps_ifd = exif.get_ifd(0x8825)
        gps_ifd[1], gps_ifd[2] = "N", (27.0, 39.0, 42.0)
        gps_ifd[3], gps_ifd[4] = "E", (85.0, 20.0, 25.0)
        gps_ifd[5], gps_ifd[6] = 0, 1313.0
        gps_ifd[17] = 274.0
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, "JPEG", exif=exif)


# --- capture time -----------------------------------------------------------------

def test_explicit_exif_offset_is_used_exactly():
    moment, assumed = exif_moment("2026:12:08 17:04:33", "+05:45")
    assert moment == datetime(2026, 12, 8, 11, 19, 33, tzinfo=timezone.utc)
    assert assumed is False


def test_a_foreign_offset_is_honoured_not_overridden_with_nepal():
    moment, assumed = exif_moment("2026:12:08 17:04:33", "+01:00")
    assert moment == datetime(2026, 12, 8, 16, 4, 33, tzinfo=timezone.utc)
    assert assumed is False


def test_missing_offset_falls_back_to_nepal_and_says_so():
    moment, assumed = exif_moment("2026:12:08 17:04:33", "")
    assert moment == datetime(2026, 12, 8, 11, 19, 33, tzinfo=timezone.utc)
    assert assumed is True


def test_a_photo_with_no_capture_time_is_refused():
    with pytest.raises(ValueError, match="DateTimeOriginal"):
        exif_moment("", "+05:45")


# --- sessions ---------------------------------------------------------------------

def test_fallback_sessions_group_a_burst_and_split_a_later_visit():
    base = datetime(2026, 12, 8, 11, 0, tzinfo=timezone.utc)
    times = [base, base + timedelta(minutes=2), base + timedelta(hours=4)]
    assert assign_sessions(times) == [1, 1, 2]


def test_fallback_sessions_follow_time_not_input_order():
    base = datetime(2026, 12, 8, 11, 0, tzinfo=timezone.utc)
    assert assign_sessions([base + timedelta(hours=5), base]) == [2, 1]


def test_sequence_id_is_named_by_local_date():
    moment = datetime(2026, 12, 8, 21, 30, tzinfo=timezone.utc)   # 03:15 local, 9 Dec
    assert sequence_id("imadol", moment, 2) == "own-imadol-20261209-s2"


# --- the capture log --------------------------------------------------------------

def _write_log(path: Path) -> Path:
    path.write_text(
        "timestamp,session_id,date,time,site,sky_condition,visibility_level,"
        "farthest_landmark,sun_position,image_names,description,notes\n"
        "2026-12-06T14:46:03+05:45,2026-12-06_1446_imadol,2026-12-06,14:46,imadol,"
        "hazy,far hills hazy,Chandragiri,side,"
        '"imadol_20261206-144603_west_1.jpeg, IMG_9999",,\n',
        encoding="utf-8")
    return path


def test_log_is_keyed_by_stem_so_extensions_do_not_matter(tmp_path):
    index = load_session_log(_write_log(tmp_path / "log.csv"))
    assert "imadol_20261206-144603_west_1" in index     # logged with .jpeg
    assert "img_9999" in index                           # logged with no extension
    assert index["img_9999"]["session_id"] == "2026-12-06_1446_imadol"


def test_a_missing_log_is_not_an_error(tmp_path):
    assert load_session_log(None) == {}
    assert load_session_log(tmp_path / "absent.csv") == {}


def test_the_logged_session_id_is_used_not_an_invented_one(tmp_path):
    photos = tmp_path / "photos"
    _make_jpeg(photos / "imadol_20261206-144603_west_1.jpeg")
    log = load_session_log(_write_log(tmp_path / "log.csv"))

    rows, sidecar, skipped = build_records(
        find_photos(photos), log, "", "skyline", set(), SITES)

    assert skipped == []
    assert rows[0]["sequence"] == "2026-12-06_1446_imadol"
    assert sidecar[0]["site_source"] == "capture log"
    assert sidecar[0]["visibility_level"] == "far hills hazy"
    assert sidecar[0]["sun_position_logged"] == "side"


def test_a_photo_absent_from_the_log_falls_back_to_a_time_gap_session(tmp_path):
    photos = tmp_path / "photos"
    _make_jpeg(photos / "unlogged.jpg")
    rows, sidecar, _ = build_records(find_photos(photos), {}, "imadol",
                                     "skyline", set(), SITES)
    assert rows[0]["sequence"].startswith("own-imadol-")
    assert sidecar[0]["site_source"] == "--site"


# --- sites ------------------------------------------------------------------------

def test_an_unknown_site_is_refused_not_guessed(tmp_path):
    photos = tmp_path / "photos"
    _make_jpeg(photos / "a.jpg")
    rows, _, skipped = build_records(find_photos(photos), {}, "dhulikhel",
                                     "skyline", set(), SITES)
    assert rows == []
    assert any("not in the label config" in note for note in skipped)


def test_site_other_is_accepted_once_configured(tmp_path):
    photos = tmp_path / "photos"
    _make_jpeg(photos / "b.jpg")
    rows, _, skipped = build_records(find_photos(photos), {}, "other",
                                     "skyline", set(), SITES)
    assert skipped == []
    assert rows[0]["site"] == "other"


# --- schema, dedup, and what is recorded ------------------------------------------

def test_rows_satisfy_the_manifest_schema_and_point_at_the_derivative(tmp_path):
    photos = tmp_path / "photos"
    _make_jpeg(photos / "a.jpg")
    rows, sidecar, _ = build_records(find_photos(photos), {}, "imadol",
                                     "skyline", set(), SITES)
    row, meta = rows[0], sidecar[0]
    assert list(row) == COLUMNS
    assert validate_row(row) == []
    assert row["dataset"] == "own" and row["source"] == "iphone"
    assert row["label_quality"] == "unlabelled"
    assert row["camera"] == "Apple iPhone 15 Pro Max"
    assert row["path"].startswith("data/interim/photos/own/")
    assert list(meta) == SIDECAR_COLUMNS
    assert meta["original_filename"] == "a.jpg"
    assert meta["original_format"] == "jpg"
    assert int(meta["original_bytes"]) > 0


def test_gps_and_solar_geometry_are_recorded(tmp_path):
    photos = tmp_path / "photos"
    _make_jpeg(photos / "a.jpg")                      # 2026-12-06 14:46 local
    _, sidecar, _ = build_records(find_photos(photos), {}, "imadol",
                                  "skyline", set(), SITES)
    meta = sidecar[0]
    assert float(meta["latitude"]) == pytest.approx(27.6617, abs=1e-3)
    assert float(meta["longitude"]) == pytest.approx(85.3403, abs=1e-3)
    assert meta["compass_heading_deg"] == "274.0"
    # Mid-afternoon in December: sun to the south-west and well above the horizon.
    assert 200 < float(meta["solar_azimuth_deg"]) < 260
    assert float(meta["solar_elevation_deg"]) > 5
    assert meta["sun_stratum"] == "daylight"
    assert meta["sun_relative_computed"] in {"in front", "side", "behind me"}


def test_a_photo_shot_near_sunset_is_stratified_not_dropped(tmp_path):
    photos = tmp_path / "photos"
    _make_jpeg(photos / "late.jpg", when="2026:12:05 16:59:45")
    _, sidecar, _ = build_records(find_photos(photos), {}, "imadol",
                                  "skyline", set(), SITES)
    assert float(sidecar[0]["solar_elevation_deg"]) < 5
    # Kept, and labelled by illumination regime rather than discarded (D37).
    assert sidecar[0]["sun_stratum"] == "low_sun"


def test_identical_images_are_ingested_once(tmp_path):
    photos = tmp_path / "photos"
    _make_jpeg(photos / "first.jpg")
    _make_jpeg(photos / "copy.jpg")
    rows, _, skipped = build_records(find_photos(photos), {}, "imadol",
                                     "skyline", set(), SITES)
    assert len(rows) == 1
    assert any("already ingested" in note for note in skipped)


def test_a_photo_without_exif_time_is_skipped_not_guessed(tmp_path):
    from PIL import Image
    photos = tmp_path / "photos"
    photos.mkdir()
    Image.new("RGB", (8, 8), "gray").save(photos / "nodate.jpg", "JPEG")
    _make_jpeg(photos / "good.jpg")
    rows, _, skipped = build_records(find_photos(photos), {}, "imadol",
                                     "skyline", set(), SITES)
    assert len(rows) == 1
    assert any("nodate.jpg" in note for note in skipped)


def test_find_photos_accepts_raw_and_ignores_other_files(tmp_path):
    _make_jpeg(tmp_path / "a.jpg")
    (tmp_path / "b.dng").write_bytes(b"not really a dng")
    (tmp_path / "c.HEIC").write_bytes(b"nor this")
    (tmp_path / "notes.txt").write_text("not a photo")
    assert {p.name for p in find_photos(tmp_path)} == {"a.jpg", "b.dng", "c.HEIC"}


def test_load_known_hashes_on_a_missing_manifest_is_empty(tmp_path):
    assert load_known_hashes(tmp_path / "nope.csv") == set()


# --- the derivative ---------------------------------------------------------------

def test_stored_path_uses_local_date_under_interim():
    moment = datetime(2026, 12, 8, 21, 30, tzinfo=timezone.utc)   # 9 Dec local
    assert stored_path(moment, "own_abc123") == Path(
        "data/interim/photos/own/2026-12-09/own_abc123.jpg")


def test_render_downscales_to_the_long_edge(tmp_path):
    from PIL import Image
    source, target = tmp_path / "big.jpg", tmp_path / "out" / "small.jpg"
    _make_jpeg(source, size=(4000, 3000))
    render_derivative(source, target)
    with Image.open(target) as image:
        assert max(image.size) == MAX_EDGE_PX
        assert image.size == (MAX_EDGE_PX, 768)


def test_render_never_overwrites_an_existing_derivative(tmp_path):
    source, target = tmp_path / "a.jpg", tmp_path / "out" / "a.jpg"
    _make_jpeg(source, size=(2000, 1500))
    target.parent.mkdir(parents=True)
    target.write_bytes(b"already here")
    render_derivative(source, target)
    assert target.read_bytes() == b"already here"


def test_a_small_photo_is_not_upscaled(tmp_path):
    from PIL import Image
    source, target = tmp_path / "a.jpg", tmp_path / "out" / "a.jpg"
    _make_jpeg(source, size=(320, 240))
    render_derivative(source, target)
    with Image.open(target) as image:
        assert image.size == (320, 240)
