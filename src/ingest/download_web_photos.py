"""Download 1024 px copies of labelled winter web photos, highest PM2.5 first.

Reads data/processed/web_winter_labels.csv (verified + probable). With
--include-unverified it reads data/processed/web_winter_unverified.csv instead and saves
into a SEPARATE folder, data/raw/photos/commons_unverified/, so the two never mix on disk.

Rules enforced here:
* Licence gate: only rows with licence_ok = true are fetched. Everything else stays a
  metadata row with its page URL; the image is never downloaded.
* data/raw is append-only: a file that exists is skipped, never overwritten (opened 'xb').
* Every download appends one line to ATTRIBUTION.jsonl beside the images: page URL,
  licence, author, credit, sha256. CC BY / BY-SA require attribution, and the paper must
  never redistribute these images - publish ids and this script instead (CLAUDE.md).
* Storage: no cap on data/ (D101); refuses only if the drive has under 10 GB free.

Usage:
    python -m src.ingest.download_web_photos --limit 20
    python -m src.ingest.download_web_photos --include-unverified --limit 20
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
import time
from pathlib import Path

import requests
import yaml

from src.ingest.fetch_commons import append_jsonl, now_utc

GB = 1024 ** 3
# D101: the 18 GB cap on data/ is removed (it was sized for a MacBook disk). The only stop left
# protects the machine, not the project: a nearly full drive can corrupt files mid-write.
MIN_FREE_BYTES = 10 * GB


def free_bytes(root: Path = Path("data")) -> int:
    """Free space on the drive that holds data/."""
    return shutil.disk_usage(root if root.exists() else Path(".")).free


def disk_too_full(root: Path = Path("data")) -> bool:
    """True (and says so) when the drive has less than MIN_FREE_BYTES free."""
    free = free_bytes(root)
    if free < MIN_FREE_BYTES:
        print(f"STOP: only {free / GB:.1f} GB free on the drive holding data/ "
              f"(minimum {MIN_FREE_BYTES / GB:.0f} GB). Nothing more fetched.")
        return True
    return False


def data_size(root: Path = Path("data")) -> int:
    total = 0
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            try:
                total += (Path(dirpath) / name).stat().st_size
            except OSError:
                pass
    return total


def downloadable(row: dict[str, str]) -> bool:
    return row.get("licence_ok") == "true" and bool(row.get("thumb_url"))


def target_path(images_dir: Path, row: dict[str, str]) -> Path:
    suffix = Path(row["thumb_url"].split("?")[0]).suffix.lower() or ".jpg"
    if suffix not in (".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"):
        suffix = ".jpg"
    return images_dir / f"{row['photo_id']}{suffix}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/collect_web_winter.yaml")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--include-unverified", action="store_true")
    parser.add_argument("--min-pm", type=float, default=None,
                        help="only rows whose label is at least this (ug/m3)")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out = config["output"]
    table = Path(out["unverified_csv"] if args.include_unverified else out["labels_csv"])
    images_dir = Path(out["unverified_images_dir"] if args.include_unverified else out["images_dir"])

    if disk_too_full():
        return 1
    print(f"data/ is {data_size() / GB:.1f} GB; {free_bytes() / GB:.0f} GB free on the drive")

    with table.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["pm25_ugm3"] and downloadable(r)]
    if args.min_pm is not None:
        rows = [r for r in rows if float(r["pm25_ugm3"]) >= args.min_pm]

    session = requests.Session()
    session.headers["User-Agent"] = config["commons"]["user_agent"]
    interval = float(config["commons"].get("min_interval_s", 1.0))
    images_dir.mkdir(parents=True, exist_ok=True)
    done = skipped = failed = 0
    for row in rows:
        if args.limit is not None and done >= args.limit:
            break
        path = target_path(images_dir, row)
        if path.exists():
            skipped += 1
            continue
        time.sleep(interval)
        try:
            response = session.get(row["thumb_url"], timeout=60)
            response.raise_for_status()
        except requests.RequestException as error:
            failed += 1
            print(f"  failed {row['photo_id']}: {error}")
            continue
        with path.open("xb") as f:  # never overwrite: data/raw is append-only
            f.write(response.content)
        append_jsonl(images_dir / "ATTRIBUTION.jsonl", {
            "photo_id": row["photo_id"], "file": path.name, "page_url": row["page_url"],
            "source_url": row["thumb_url"], "licence": row["licence"],
            "licence_url": row["licence_url"], "artist": row["artist"], "credit": row["credit"],
            "verification": row["verification"], "sha256": hashlib.sha256(response.content).hexdigest(),
            "downloaded_at_utc": now_utc(),
        })
        done += 1
    print(f"downloaded {done}, already present {skipped}, failed {failed} -> {images_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
