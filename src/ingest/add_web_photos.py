"""Append reviewed Commons photos to data/manifest.csv as training data (log.md D69).

Only photos that pass BOTH gates enter:
  1. grade `probable` or `verified` (data/processed/web_winter_labels.csv). Unverified
     photos never enter the training set, whatever the review says.
  2. newest decision `keep` in data/web_photo_review.csv (src.ingest.review_photos).

The manifest is append-only: a photo already present (same id or same sha256) is skipped,
and nothing existing is touched. Every row is checked by `validate_row` before anything is
written; one bad row stops the whole batch.

Ids are `commons_<pageid>` rather than the usual `<dataset>_<sha256[:12]>`, as Mapillary
uses its own image id: the page id is what ties a row back to its Commons page, licence
and author, and it is what match_all uses to find the photo's EXIF position in
data/interim/web_photos/commons_meta.csv.

Afterwards, label them with the ordinary labeller:
    python -m src.label.match_all --config configs/label_all.yaml

Usage:
    python -m src.ingest.add_web_photos --dry-run
    python -m src.ingest.add_web_photos
"""

from __future__ import annotations

import argparse
import collections
import csv
from pathlib import Path

import yaml

from src.ingest.add_photos import append_csv, sha256_file
from src.ingest.manifest import COLUMNS, MANIFEST_PATH, validate_row
from src.ingest.review_photos import REVIEW_PATH, load_decisions

TRAINABLE_GRADES = {"verified", "probable"}
SITE = "kathmandu_valley"  # every photo is inside the valley bbox (D68); GPS drives the label


def manifest_row(label: dict[str, str], review: dict[str, str], path: Path, sha: str) -> dict[str, str]:
    camera = f"{label['camera_make']} {label['camera_model']}".strip()
    return {
        "id": label["photo_id"],
        "path": path.as_posix(),
        "taken_at_utc": label["taken_at_utc"],
        "tz_assumed": label["tz_assumed"],
        "site": SITE,
        "source": "commons",
        "view_type": review["view_type"],
        "camera": camera,
        "sha256": sha,
        # photographer + local day, exactly as the labeller groups it (label_group
        # = sequence + clock hour), so one person's day can never straddle a split.
        "sequence": label["label_group"].split("@")[0],
        "dataset": "commons",
        "label_quality": "unlabelled",   # match_all writes the earned tier back
    }


def select(labels: list[dict[str, str]], decisions: dict[str, dict[str, str]]) -> tuple[
        list[dict[str, str]], collections.Counter]:
    """Rows that pass both gates, plus a count of why the others did not."""
    kept: list[dict[str, str]] = []
    why: collections.Counter = collections.Counter()
    for label in labels:
        if label["verification"] not in TRAINABLE_GRADES:
            why["not probable/verified"] += 1
            continue
        review = decisions.get(label["photo_id"])
        if review is None:
            why["not reviewed yet"] += 1
            continue
        if review["decision"] != "keep":
            why[f"dropped in review: {review['reason'] or 'other'}"] += 1
            continue
        kept.append(label)
    return kept, why


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/collect_web_winter.yaml")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    out = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))["output"]
    images_dir = Path(out["images_dir"])

    with Path(out["labels_csv"]).open(newline="", encoding="utf-8") as f:
        labels = list(csv.DictReader(f))
    kept, why = select(labels, load_decisions(REVIEW_PATH))

    with args.manifest.open(newline="", encoding="utf-8") as f:
        existing = list(csv.DictReader(f))
    known_ids = {r["id"] for r in existing}
    known_hashes = {r["sha256"] for r in existing}
    files = {p.stem: p for p in images_dir.glob("commons_*")}
    decisions = load_decisions(REVIEW_PATH)

    rows: list[dict[str, str]] = []
    for label in kept:
        if label["photo_id"] in known_ids:
            why["already in manifest"] += 1
            continue
        path = files.get(label["photo_id"])
        if path is None:
            why["image not downloaded"] += 1
            continue
        sha = sha256_file(path)
        if sha in known_hashes:
            why["same file already in manifest"] += 1
            continue
        row = manifest_row(label, decisions[label["photo_id"]], path, sha)
        problems = validate_row(row)
        if problems:
            raise SystemExit(f"{label['photo_id']}: {problems} - nothing written")
        rows.append(row)
        known_hashes.add(sha)

    groups = len({r["sequence"] + "@" + r["taken_at_utc"][:13] for r in rows})
    print(f"to append: {len(rows)} photos (~{groups} photographer-hours)")
    for reason, n in why.most_common():
        print(f"  skipped {n:>5}  {reason}")
    if args.dry_run or not rows:
        print("dry run - manifest untouched" if args.dry_run else "nothing to append")
        return 0
    append_csv(rows, args.manifest, COLUMNS)
    print(f"appended to {args.manifest}. Next: python -m src.label.match_all "
          "--config configs/label_all.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
