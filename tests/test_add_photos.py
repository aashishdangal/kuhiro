"""Ingest of handheld iPhone photos: time, sessions, dedup, schema."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.ingest.add_photos import (assign_sessions, build_rows, destination,
                                   exif_moment, find_photos, load_known_hashes,
                                   read_exif, sequence_id, sha256_file)
from src.ingest.manifest import COLUMNS, validate_row


# --- capture time -----------------------------------------------------------------

def test_explicit_exif_offset_is_used_exactly():
    """When the phone records its offset, no assumption is needed."""
    moment, assumed = exif_moment("2026:12:08 17:04:33", "+05:45")
    assert moment == datetime(2026, 12, 8, 11, 19, 33, tzinfo=timezone.utc)
    assert assumed is False


def test_a_foreign_offset_is_honoured_not_overridden_with_nepal():
    """A photo whose EXIF says +01:00 is not silently read as Nepal time."""
    moment, assumed = exif_moment("2026:12:08 17:04:33", "+01:00")
    assert moment == datetime(2026, 12, 8, 16, 4, 33, tzinfo=timezone.utc)
    assert assumed is False


def test_missing_offset_falls_back_to_nepal_and_says_so():
    moment, assumed = exif_moment("2026:12:08 17:04:33", "")
    assert moment == datetime(2026, 12, 8, 11, 19, 33, tzinfo=timezone.utc)
    assert assumed is True


def test_unparseable_offset_falls_back_rather_than_crashing():
    moment, assumed = exif_moment("2026:12:08 17:04:33", "garbage")
    assert moment == datetime(2026, 12, 8, 11, 19, 33, tzinfo=timezone.utc)
    assert assumed is True


def test_a_photo_with_no_capture_time_is_refused():
    """Without a time there is no label, so the photo must not be ingested."""
    with pytest.raises(ValueError, match="DateTimeOriginal"):
        exif_moment("", "+05:45")


# --- sessions, which are the real sample size -------------------------------------

def test_a_burst_is_one_session_and_a_later_visit_is_another():
    base = datetime(2026, 12, 8, 11, 0, tzinfo=timezone.utc)
    times = [base, base + timedelta(minutes=2), base + timedelta(minutes=19),
             base + timedelta(hours=4), base + timedelta(hours=4, minutes=3)]
    assert assign_sessions(times) == [1, 1, 1, 2, 2]


def test_sessions_follow_time_not_input_order():
    base = datetime(2026, 12, 8, 11, 0, tzinfo=timezone.utc)
    shuffled = [base + timedelta(hours=5), base, base + timedelta(minutes=1)]
    assert assign_sessions(shuffled) == [2, 1, 1]


def test_a_single_photo_is_a_session_of_one():
    assert assign_sessions([datetime(2026, 12, 8, tzinfo=timezone.utc)]) == [1]


def test_no_photos_no_sessions():
    assert assign_sessions([]) == []


def test_sequence_id_is_named_by_local_date():
    moment = datetime(2026, 12, 8, 21, 30, tzinfo=timezone.utc)  # 03:15 local, 9 Dec
    assert sequence_id("imadol", moment, 2) == "own-imadol-20261209-s2"


# --- storage layout ---------------------------------------------------------------

def test_raw_path_uses_the_local_date_and_lowercases_the_suffix():
    moment = datetime(2026, 12, 8, 21, 30, tzinfo=timezone.utc)  # 9 Dec local
    target = destination(moment, "own_abc123def456", ".HEIC")
    assert target == Path("data/raw/photos/iphone/2026-12-09/own_abc123def456.heic")


# --- end to end, through a real file with real EXIF -------------------------------

def _make_jpeg(path: Path, when: str = "2026:12:08 17:04:33",
               offset: str = "+05:45", colour: str = "gray") -> None:
    """Write a tiny JPEG carrying the EXIF tags the ingest reads."""
    from PIL import Image
    image = Image.new("RGB", (8, 8), colour)
    exif = image.getexif()
    exif[271] = "Apple"
    exif[272] = "iPhone 13"
    sub = exif.get_ifd(0x8769)
    sub[36867] = when
    if offset:
        sub[36880] = offset
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, "JPEG", exif=exif)


def test_exif_round_trips_through_a_real_file(tmp_path):
    photo = tmp_path / "IMG_0001.jpg"
    _make_jpeg(photo)
    exif = read_exif(photo)
    assert exif["datetime"] == "2026:12:08 17:04:33"
    assert exif["offset"] == "+05:45"
    assert exif["make"] == "Apple"
    assert exif["model"] == "iPhone 13"


def test_build_rows_produces_schema_valid_rows(tmp_path):
    _make_jpeg(tmp_path / "a.jpg", "2026:12:08 17:04:33")
    _make_jpeg(tmp_path / "b.jpg", "2026:12:08 17:06:10", colour="white")
    _make_jpeg(tmp_path / "c.jpg", "2026:12:08 20:40:00", colour="black")

    rows, skipped = build_rows(find_photos(tmp_path), "imadol", "skyline", set())

    assert skipped == []
    assert len(rows) == 3
    for row in rows:
        assert list(row) == COLUMNS, "row keys must match the manifest header exactly"
        assert validate_row(row) == []
        assert row["dataset"] == "own"
        assert row["source"] == "iphone"
        assert row["label_quality"] == "unlabelled"
        assert row["camera"] == "Apple iPhone 13"
        assert row["taken_at_utc"].endswith("Z")

    # Two photos two minutes apart share a session; the evening one does not.
    sessions = [row["sequence"] for row in rows]
    assert sessions[0] == sessions[1] != sessions[2]


def test_identical_images_in_one_folder_are_ingested_once(tmp_path):
    _make_jpeg(tmp_path / "first.jpg")
    _make_jpeg(tmp_path / "copy.jpg")  # byte-identical
    rows, skipped = build_rows(find_photos(tmp_path), "imadol", "skyline", set())
    assert len(rows) == 1
    assert any("already ingested" in note for note in skipped)


def test_a_photo_already_in_the_manifest_is_skipped(tmp_path):
    photo = tmp_path / "again.jpg"
    _make_jpeg(photo)
    known = {sha256_file(photo)}
    rows, skipped = build_rows([photo], "imadol", "skyline", known)
    assert rows == []
    assert any("already ingested" in note for note in skipped)


def test_a_photo_without_exif_time_is_skipped_not_guessed(tmp_path):
    from PIL import Image
    bad = tmp_path / "nodate.jpg"
    Image.new("RGB", (8, 8), "gray").save(bad, "JPEG")
    _make_jpeg(tmp_path / "good.jpg")

    rows, skipped = build_rows(find_photos(tmp_path), "imadol", "skyline", set())
    assert len(rows) == 1
    assert any("nodate.jpg" in note for note in skipped)


def test_photos_without_an_offset_are_flagged_tz_assumed(tmp_path):
    _make_jpeg(tmp_path / "nooffset.jpg", offset="")
    rows, _ = build_rows(find_photos(tmp_path), "imadol", "skyline", set())
    assert rows[0]["tz_assumed"] == "true"
    assert rows[0]["taken_at_utc"] == "2026-12-08T11:19:33Z"


def test_find_photos_recurses_and_ignores_other_files(tmp_path):
    _make_jpeg(tmp_path / "top.jpg")
    _make_jpeg(tmp_path / "sub" / "nested.JPG")
    (tmp_path / "notes.txt").write_text("not a photo")
    found = find_photos(tmp_path)
    assert len(found) == 2
    assert all(path.suffix.lower() in {".jpg"} for path in found)


def test_load_known_hashes_on_a_missing_manifest_is_empty(tmp_path):
    assert load_known_hashes(tmp_path / "nope.csv") == set()
