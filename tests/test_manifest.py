from pathlib import Path

from src.ingest.manifest import COLUMNS, validate_manifest, validate_row


def make_row(**overrides: str) -> dict[str, str]:
    row = {
        "id": "own_abc123def456",
        "path": "data/raw/photos/iphone/2026-12-01/IMG_0001.HEIC",
        "taken_at_utc": "2026-12-01T05:30:00Z",
        "tz_assumed": "false",
        "site": "imadol",
        "source": "iphone",
        "view_type": "skyline",
        "camera": "iPhone 15 Pro Max",
        "sha256": "abc123def456" + "0" * 52,
        "sequence": "",
        "dataset": "own",
        "label_quality": "unlabelled",
    }
    row.update(overrides)
    return row


def test_valid_row_has_no_problems():
    assert validate_row(make_row()) == []


def test_unknown_dataset_rejected():
    # "amos", "nps" and "flickr" were retired when the plan changed (log.md D22).
    assert any("dataset" in p for p in validate_row(make_row(dataset="amos")))


def test_unknown_label_quality_rejected():
    assert any("label_quality" in p for p in validate_row(make_row(label_quality="E")))


def test_own_photo_may_carry_a_station_tier_written_back_by_the_labeller():
    # label_quality is the manifest's one derived column: the labeller refreshes it in
    # place once a station reading is matched (src.label.match_station --write-back).
    assert validate_row(make_row(label_quality="A")) == []
    assert validate_row(make_row(label_quality="L")) == []


def test_own_photo_cannot_carry_a_pretraining_tier():
    # Tier D means a daily mean or forecast value. No station match can produce it, so
    # it must never appear on a photo we label ourselves.
    assert any("station tier" in p for p in validate_row(make_row(label_quality="D")))


def test_mapillary_photo_may_carry_a_station_tier():
    # Mapillary tiers come from the dataset build rather than ingest, but they are the
    # same A/B/C/L letters and land in the same column.
    row = make_row(id="mapillary_x", dataset="mapillary", source="mapillary",
                   sequence="seq123", label_quality="B")
    assert validate_row(row) == []


def test_mapillary_photo_is_valid_while_unlabelled():
    row = make_row(id="mapillary_x", dataset="mapillary", source="mapillary",
                   sequence="seq123", view_type="galli")
    assert validate_row(row) == []


def test_external_photo_with_tier_is_valid():
    # Tier D: a daily or forecast label, which only a pretraining set may carry.
    row = make_row(id="india_nepal_x", dataset="india_nepal", source="kaggle",
                   site="biratnagar", label_quality="D", tz_assumed="true")
    assert validate_row(row) == []


def test_non_utc_timestamp_rejected():
    assert validate_row(make_row(taken_at_utc="2026-12-01T11:15:00+05:45")) != []


def test_repo_manifest_is_valid():
    assert validate_manifest(Path("data/manifest.csv")) == []


def test_duplicate_hash_detected(tmp_path):
    p = tmp_path / "m.csv"
    row = make_row()
    line = ",".join(row[c] for c in COLUMNS)
    p.write_text(",".join(COLUMNS) + "\n" + line + "\n" + line.replace("own_abc", "own_xyz", 1) + "\n")
    assert any("duplicate file" in x for x in validate_manifest(p))
