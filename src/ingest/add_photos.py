"""Ingest handheld iPhone photos into data/raw and data/manifest.csv.

These photos are the project's phone-native subset (dataset "own"): the only data
that is actually an ordinary phone photo, which is what the paper asks about. They
are also the only route to WINTER photographs, which log.md D30 shows the Mapillary
imagery almost entirely lacks.

What this does NOT do: assign a PM2.5 label. Ingest records when and where a photo
was taken and nothing more; `src/label/match_station.py` attaches readings later.
Every row therefore lands as label_quality "unlabelled", which the manifest schema
requires for self-labelled datasets.

Usage:
    python -m src.ingest.add_photos --source ~/Desktop/photos --site imadol \
        --view-type skyline [--dry-run]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
from datetime import datetime
from pathlib import Path

import yaml

from src.ingest.manifest import COLUMNS, MANIFEST_PATH, VIEW_TYPES, validate_row
from src.nepal_time import local_date, naive_local_to_utc

RAW_ROOT = Path("data/raw/photos/iphone")

#: Extensions we accept. HEIC is the iPhone default; JPEG appears when the phone is
#: set to "Most Compatible". Both are stored exactly as captured - conversion, if any
#: is ever needed, belongs in data/interim/.
PHOTO_SUFFIXES = {".heic", ".heif", ".jpg", ".jpeg", ".png"}

#: A new capture session starts after this long a pause. Sessions matter because
#: `label_group` = sequence + hour is the real sample size: eight frames of the same
#: skyline a minute apart are one observation, not eight, and they must never be
#: split across train and test. A one-off photo simply becomes a session of one.
SESSION_GAP_MIN = 20

# EXIF tag numbers. Spelled out rather than imported so the mapping is readable.
_DATETIME_ORIGINAL = 36867   # "2026:12:08 17:04:33", local wall clock, no zone
_OFFSET_ORIGINAL = 36880     # "+05:45", present on recent iPhones
_EXIF_IFD = 0x8769
_MAKE = 271
_MODEL = 272


def _register_heif() -> None:
    """Teach Pillow to open HEIC/HEIF. A no-op if pillow-heif is absent."""
    try:
        import pillow_heif
    except ImportError:
        return
    pillow_heif.register_heif_opener()


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """Hash a file's bytes, reading it in chunks so a large photo set stays cheap."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def read_exif(path: Path) -> dict[str, str]:
    """Pull the few EXIF fields the manifest needs. Missing fields come back empty."""
    from PIL import Image

    out = {"datetime": "", "offset": "", "make": "", "model": ""}
    with Image.open(path) as image:
        exif = image.getexif()
        if not exif:
            return out
        out["make"] = str(exif.get(_MAKE, "") or "").strip()
        out["model"] = str(exif.get(_MODEL, "") or "").strip()
        try:
            sub = exif.get_ifd(_EXIF_IFD)
        except Exception:
            sub = {}
        out["datetime"] = str(sub.get(_DATETIME_ORIGINAL, "") or "").strip()
        out["offset"] = str(sub.get(_OFFSET_ORIGINAL, "") or "").strip()
    return out


def exif_moment(datetime_text: str, offset_text: str) -> tuple[datetime, bool]:
    """Turn an EXIF capture time into UTC, and say whether a zone was assumed.

    EXIF `DateTimeOriginal` is a bare wall-clock reading with no zone, so it cannot
    be converted without knowing where the camera was. Recent iPhones also write
    `OffsetTimeOriginal`; when that is there the conversion is exact. When it is
    not, we read the clock as Nepal time and the caller records tz_assumed=true -
    which is wrong, and recorded as such, for a photo taken on a phone whose clock
    was set in another country.
    """
    if not datetime_text:
        raise ValueError("no EXIF DateTimeOriginal: cannot place the photo in time")
    wall = datetime.strptime(datetime_text, "%Y:%m:%d %H:%M:%S")

    if offset_text:
        normalised = offset_text.strip().replace(" ", "")
        try:
            aware = datetime.strptime(
                f"{datetime_text}{normalised}", "%Y:%m:%d %H:%M:%S%z"
            )
        except ValueError:
            pass  # unparseable offset: fall through to the Nepal assumption
        else:
            from datetime import timezone
            return aware.astimezone(timezone.utc), False

    return naive_local_to_utc(wall), True


def assign_sessions(moments: list[datetime], gap_min: int = SESSION_GAP_MIN) -> list[int]:
    """Group capture times into sessions, numbered from 1 in time order.

    A gap longer than `gap_min` starts a new session. Input need not be sorted; the
    returned list lines up with the input order.
    """
    order = sorted(range(len(moments)), key=lambda i: moments[i])
    session_of = [0] * len(moments)
    current = 0
    previous: datetime | None = None
    for index in order:
        moment = moments[index]
        if previous is None or (moment - previous).total_seconds() > gap_min * 60:
            current += 1
        session_of[index] = current
        previous = moment
    return session_of


def sequence_id(site: str, moment: datetime, session: int) -> str:
    """Name a capture session, e.g. own-imadol-20261208-s1."""
    return f"own-{site}-{local_date(moment).replace('-', '')}-s{session}"


def load_known_hashes(manifest: Path) -> set[str]:
    """sha256 of every photo already in the manifest, so a re-run adds nothing twice."""
    if not manifest.exists():
        return set()
    with manifest.open(newline="", encoding="utf-8") as handle:
        return {row["sha256"] for row in csv.DictReader(handle) if row.get("sha256")}


def find_photos(source: Path) -> list[Path]:
    """Every photo under `source`, recursively, in a stable order."""
    return sorted(
        path for path in source.rglob("*")
        if path.is_file() and path.suffix.lower() in PHOTO_SUFFIXES
    )


def destination(moment: datetime, photo_id: str, suffix: str) -> Path:
    """Where a photo is stored: data/raw/photos/iphone/<local date>/<id><ext>.

    Foldered by Nepal-local date, because that is the day a person at the site would
    call it. For anything captured before 05:45 local that differs from the UTC date.
    """
    return RAW_ROOT / local_date(moment) / f"{photo_id}{suffix.lower()}"


def build_rows(photos: list[Path], site: str, view_type: str,
               known: set[str]) -> tuple[list[dict[str, str]], list[str]]:
    """Read each photo and build its manifest row. Returns (rows, skip messages).

    `known` is updated in place with each hash accepted, so two copies of the same
    image inside one source folder are also caught, not just re-runs.
    """
    staged: list[tuple[Path, str, datetime, str, bool]] = []
    skipped: list[str] = []

    for path in photos:
        digest = sha256_file(path)
        if digest in known:
            skipped.append(f"{path.name}: already ingested (same sha256)")
            continue
        try:
            exif = read_exif(path)
            moment, assumed = exif_moment(exif["datetime"], exif["offset"])
        except Exception as error:  # unreadable or undateable: report, never guess
            skipped.append(f"{path.name}: {error}")
            continue
        known.add(digest)
        camera = " ".join(part for part in (exif["make"], exif["model"]) if part)
        staged.append((path, digest, moment, camera, assumed))

    sessions = assign_sessions([item[2] for item in staged])
    rows: list[dict[str, str]] = []
    for (path, digest, moment, camera, assumed), session in zip(staged, sessions):
        photo_id = f"own_{digest[:12]}"
        rows.append({
            "id": photo_id,
            "path": str(destination(moment, photo_id, path.suffix)),
            "taken_at_utc": moment.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "tz_assumed": "true" if assumed else "false",
            "site": site,
            "source": "iphone",
            "view_type": view_type,
            "camera": camera,
            "sha256": digest,
            "sequence": sequence_id(site, moment, session),
            "dataset": "own",
            "label_quality": "unlabelled",
        })
    return rows, skipped


def append_manifest(rows: list[dict[str, str]], manifest: Path) -> None:
    """Append rows, writing the header first if the manifest does not exist yet."""
    manifest.parent.mkdir(parents=True, exist_ok=True)
    fresh = not manifest.exists()
    with manifest.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        if fresh:
            writer.writeheader()
        writer.writerows(rows)


def copy_into_raw(source_of: dict[str, Path], rows: list[dict[str, str]]) -> list[str]:
    """Copy each photo to its raw path. Never overwrites: data/raw/ is append-only."""
    notes: list[str] = []
    for row in rows:
        target = Path(row["path"])
        if target.exists():
            notes.append(f"{target}: already on disk, left untouched")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_of[row["sha256"]], target)
    return notes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True,
                        help="folder holding the photos to ingest (searched recursively)")
    parser.add_argument("--site", required=True,
                        help="site key, which must exist in the label config")
    parser.add_argument("--view-type", default="unknown", choices=sorted(VIEW_TYPES),
                        help="what the photo looks at (default: unknown)")
    parser.add_argument("--config", type=Path, default=Path("configs/label_station.yaml"))
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--dry-run", action="store_true",
                        help="report what would happen; copy nothing, write nothing")
    args = parser.parse_args()

    _register_heif()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    sites = config.get("sites") or {}
    if args.site not in sites:
        print(f"unknown site {args.site!r}. {args.config} knows: "
              f"{', '.join(sorted(sites)) or '(none)'}")
        print("A photo whose site is unknown is reported as unlabelled, never guessed.")
        return 2

    if not args.source.is_dir():
        print(f"not a folder: {args.source}")
        return 2

    photos = find_photos(args.source)
    print(f"{len(photos)} photo(s) under {args.source}")
    if not photos:
        return 0

    known = load_known_hashes(args.manifest)
    rows, skipped = build_rows(photos, args.site, args.view_type, known)

    for note in skipped:
        print(f"  skipped {note}")

    if not rows:
        print("nothing new to add")
        return 0

    sequences = {row["sequence"] for row in rows}
    assumed = sum(1 for row in rows if row["tz_assumed"] == "true")
    span = (min(row['taken_at_utc'] for row in rows),
            max(row['taken_at_utc'] for row in rows))
    print(f"\n{len(rows)} new photo(s), {len(sequences)} capture session(s)")
    print(f"  captured between {span[0]} and {span[1]} (UTC)")
    print(f"  sessions: {', '.join(sorted(sequences))}")
    if assumed:
        print(f"  {assumed} photo(s) had NO EXIF timezone; read as Nepal time "
              f"(tz_assumed=true)")

    problems = [f"{row['id']}: {p}" for row in rows for p in validate_row(row)]
    if problems:
        print("\nREFUSING to write: rows fail the manifest schema")
        for problem in problems:
            print(f"  {problem}")
        return 1

    if args.dry_run:
        print("\ndry run: nothing copied, nothing written")
        return 0

    source_of = {sha256_file(path): path for path in photos}
    for note in copy_into_raw(source_of, rows):
        print(f"  {note}")
    append_manifest(rows, args.manifest)
    print(f"\nwrote {len(rows)} row(s) to {args.manifest}")
    print(f"copied photos under {RAW_ROOT}/")
    print("\nNext: python -m src.label.match_station --config configs/label_station.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
