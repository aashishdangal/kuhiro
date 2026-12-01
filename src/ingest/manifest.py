"""Schema and validation for data/manifest.csv (one row per photo).

The manifest is append-only: new photos add rows, existing rows are never rewritten.
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

MANIFEST_PATH = Path("data/manifest.csv")

COLUMNS: list[str] = [
    "id",             # unique photo id: "<dataset>_<sha256[:12]>"
    "path",           # path relative to the repo root, inside data/raw/
    "taken_at_utc",   # ISO 8601 with Z, e.g. 2026-12-01T05:30:00Z
    "tz_assumed",     # "true" if the source had no timezone and we assumed one
    "site",           # dhulikhel, imadol, biratnagar, ... (lowercase)
    "source",         # device/source: rig-android, iphone, kaggle, webcam, flickr
    "view_type",      # skyline, street, unknown
    "camera",         # camera model from EXIF, or empty
    "sha256",         # file hash, for deduplication
    "dataset",        # which dataset the photo belongs to (see DATASETS)
    "label_quality",  # tier of the label available at ingest (see LABEL_QUALITY)
]

# dataset -> role in the study. Own data is TEST; external data is TRAIN.
DATASETS: dict[str, str] = {
    "own": "test",
    "india_nepal": "train",
    "amos": "train",
    "nps": "train",
    "flickr": "train",
}

# Label quality tiers, best first.
LABEL_QUALITY: dict[str, str] = {
    "A": "co-located own sensor, humidity-corrected, reading within +-15 min",
    "B": "reference monitor <= 2 km away, hourly reading within +-1 h",
    "C": "reference monitor <= 10 km away or within +-3 h, or a city-level hourly value",
    "D": "daily average, or a modelled/forecast value (e.g. tomorrow.io)",
    "unlabelled": "no label yet (own photos before match-labels runs)",
}

VIEW_TYPES = {"skyline", "street", "unknown"}


def validate_row(row: dict[str, str]) -> list[str]:
    """Return a list of problems with one manifest row (empty list = valid)."""
    problems: list[str] = []

    missing = [c for c in COLUMNS if c not in row]
    if missing:
        return [f"missing columns: {missing}"]

    for col in ("id", "path", "taken_at_utc", "site", "source", "sha256", "dataset"):
        if not row[col].strip():
            problems.append(f"{col} is empty")

    if row["dataset"] not in DATASETS:
        problems.append(f"unknown dataset {row['dataset']!r}")
    if row["label_quality"] not in LABEL_QUALITY:
        problems.append(f"unknown label_quality {row['label_quality']!r}")
    if row["view_type"] not in VIEW_TYPES:
        problems.append(f"unknown view_type {row['view_type']!r}")
    if row["tz_assumed"] not in {"true", "false"}:
        problems.append("tz_assumed must be 'true' or 'false'")

    # Own photos get their label later, from match-labels, so the manifest says "unlabelled".
    if row["dataset"] == "own" and row["label_quality"] != "unlabelled":
        problems.append("own photos must be 'unlabelled' in the manifest")

    ts = row["taken_at_utc"]
    if ts and not ts.endswith("Z"):
        problems.append("taken_at_utc must be UTC and end with 'Z'")
    elif ts:
        try:
            datetime.fromisoformat(ts.replace("Z", "+00:00"))
        except ValueError:
            problems.append(f"taken_at_utc is not ISO 8601: {ts!r}")

    return problems


def validate_manifest(path: Path = MANIFEST_PATH) -> list[str]:
    """Check the header, every row, and that ids/hashes are unique."""
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            return [f"header is {reader.fieldnames}, expected {COLUMNS}"]

        problems: list[str] = []
        seen_ids: set[str] = set()
        seen_hashes: set[str] = set()
        for line_no, row in enumerate(reader, start=2):  # line 1 is the header
            problems += [f"line {line_no}: {p}" for p in validate_row(row)]
            if row["id"] in seen_ids:
                problems.append(f"line {line_no}: duplicate id {row['id']}")
            if row["sha256"] in seen_hashes:
                problems.append(f"line {line_no}: duplicate file (sha256) {row['sha256'][:12]}")
            seen_ids.add(row["id"])
            seen_hashes.add(row["sha256"])
    return problems


if __name__ == "__main__":
    issues = validate_manifest()
    print("manifest OK" if not issues else "\n".join(issues))
    raise SystemExit(1 if issues else 0)
