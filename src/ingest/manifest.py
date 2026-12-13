"""Schema and validation for data/manifest.csv (one row per photo).

Rows are append-only in the sense that matters: a photo's identity never changes.
New photos add rows; ids, paths, hashes and timestamps are never rewritten, and rows
are never removed or reordered.

The one exception is `label_quality`, which the labeller refreshes in place
(`src.label.match_station --write-back`). It is a *derived* column: the tier a photo
earns depends on which station readings have arrived, so it changes as the station log
grows, while everything else about the photo is fixed at ingest. The label itself and
its full provenance live in data/processed/labels_station.csv; the manifest carries only
the tier letter, as a summary.
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

MANIFEST_PATH = Path("data/manifest.csv")

COLUMNS: list[str] = [
    "id",             # unique photo id: "<dataset>_<sha256[:12]>"
    "path",           # path relative to the repo root. Usually data/raw/; for "own"
                      # photos it is the 1024 px JPEG under data/interim/photos/own/,
                      # because the 50-70 MB ProRAW originals stay in Drive (D36).
                      # The side-car data/interim/own_photo_meta.csv records the
                      # original filename, format and size so it can be found again.
    "taken_at_utc",   # ISO 8601 with Z, e.g. 2026-12-01T05:30:00Z
    "tz_assumed",     # "true" if the source had no timezone and we assumed one
    "site",           # city or place, lowercase: imadol, kathmandu, pokhara, ...
    "source",         # device/source: iphone, mapillary, webcam, station_camera, kaggle
    "view_type",      # skyline, street, unknown
    "camera",         # camera model from EXIF, or empty
    "sha256",         # file hash, for deduplication
    "sequence",       # capture sequence this photo belongs to (Mapillary sequence id,
                      # camera_id for a webcam, empty for a one-off photo). Photos in one
                      # sequence are near-duplicates: they must never straddle a split.
    "dataset",        # which dataset the photo belongs to (see DATASETS)
    "label_quality",  # tier of the label available at ingest (see LABEL_QUALITY)
]

# dataset -> role in the study (log.md D22, docs/data_collection.md).
#
# "mapillary" is the main Nepali training set, split by date and by city. "own" is the
# handful of handheld iPhone photos kept as a phone-native test subset: it is the only
# data that is actually an ordinary phone photo, which is what the paper asks about.
# "pm25vision" and "traqid" are foreign sets used for pretraining only.
DATASETS: dict[str, str] = {
    "mapillary": "train",
    "own": "test",
    "webcam": "train",          # fixed cameras, once permission is granted (plan 11.1)
    "station_camera": "train",  # weather/observatory cameras, by data request (plan 11.2)
    # Historical winter photos from Wikimedia Commons (log.md D68, D69): handheld, mostly
    # phone, valley only. Only the "probable" grade that passed the by-eye review enters
    # (src/ingest/add_web_photos.py); unverified photos never do. One uploader supplies
    # ~43% of the groups, so splits must group by photographer as well as by day.
    "commons": "train",
    "pm25vision": "pretrain",
    "traqid": "pretrain",
    "india_nepal": "pretrain",  # deduplicate first: ~125 distinct photos, forecast labels (D6)
}

# Label quality tiers, best first (docs/data_collection.md 7.5, adopted in log.md D23).
#
# These letters REPLACED an earlier A-D scheme whose tier A meant a co-located sensor we
# do not own. Any tier letter read from a file written before 2026-12-08 means something
# else; see log.md D23 before trusting it.
LABEL_QUALITY: dict[str, str] = {
    "A": "official station <= 2 km away, same clock hour",
    "B": "official station <= 5 km away, same clock hour",
    "C": "official station <= 5 km away, within +-1 h",
    "L": "low-cost sensor only, <= 5 km away, within +-1 h (reads high in humid air)",
    # The plan's tiers 7.5 only cover station-matched photos. The foreign pretraining
    # sets carry daily means or forecast values, which no A-L tier describes, so D is
    # kept for them. A tier-D photo is never used as a reported test label.
    "D": "daily mean, or a modelled/forecast value - pretraining sets only",
    "unlabelled": "no label yet (photo ingested before the labeller ran)",
}

# A station is "official" only if we have positively identified it as a government,
# embassy or reference-grade monitor. Anything unverified counts as low-cost, so an
# unchecked station can only ever earn tier L, never A-C.
STATION_TYPES = {"official", "lowcost"}

# Sightline bins, matching depth_bin in docs/data_collection.md 7.3 so the manifest and
# the dataset table speak one vocabulary. At ingest this is usually "unknown"; a depth
# model fills it in after download.
VIEW_TYPES = {"galli", "street", "open", "skyline", "unknown"}

# Datasets we label ourselves, so the manifest carries no tier at ingest: it says
# "unlabelled" until the labeller runs and writes the earned tier back. The pretraining
# sets ship their own labels and are allowed a tier straight away.
SELF_LABELLED = {"own", "mapillary", "webcam", "station_camera", "commons"}

# Tiers the labeller can assign to a photo we label ourselves. Tier D is deliberately
# absent: a daily mean or forecast value is only ever a pretraining label, so a photo we
# matched to a station must never end up carrying it.
STATION_TIERS = {"A", "B", "C", "L"}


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

    # Photos we label ourselves carry no tier at ingest ("unlabelled"); the labeller
    # writes back a station tier once a reading is matched. Anything else - above all
    # tier D, which means a daily or forecast value - cannot have come from the labeller.
    if row["dataset"] in SELF_LABELLED and row["label_quality"] not in (
        STATION_TIERS | {"unlabelled"}
    ):
        problems.append(
            f"{row['dataset']} photos may only be 'unlabelled' or a station tier "
            f"({'/'.join(sorted(STATION_TIERS))}) in the manifest, "
            f"not {row['label_quality']!r}"
        )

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
