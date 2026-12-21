"""Ingest handheld iPhone photos into the dataset.

These are the project's phone-native subset (dataset "own"): the only data that is
actually an ordinary phone photo, which is what the paper asks about, and the only
source of WINTER photographs, which log.md D30 shows the Mapillary imagery lacks.

Three decisions shape this module (log.md D36):

1. **The originals stay in Google Drive.** iPhone ProRAW DNGs are 52-67 MB each, so
   daily winter capture would add gigabytes a month (written under the old 18 GB ceiling, removed in D101). The repo keeps
   a 1024 px JPEG under data/interim/, and the side-car table records the original
   filename, format and byte count so the archive copy can always be found again.
   Nothing is written to data/raw/ except the capture log snapshot.
2. **Session identity comes from the capture log, not from this code.** The phone app
   already assigns a session_id. Inventing a parallel grouping would give one photo
   two competing identities. Photos with no log entry fall back to a time-gap rule.
3. **Bearings are recorded, never resolved.** The logged direction and the phone's
   compass disagree, and D33 showed neither beats a constant guess. Both are stored
   as given, alongside the solar azimuth and elevation, which are exact because they
   derive only from time and position. No single sun-relative variable is derived.

Usage:
    python -m src.ingest.add_photos --source <folder> \
        --log data/raw/photo_log/sessions_2026-12-08.csv --view-type skyline --dry-run
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import yaml

from src.ingest.manifest import COLUMNS, MANIFEST_PATH, VIEW_TYPES, validate_row
from src.nepal_time import local_date, naive_local_to_utc
from src.solar import (solar_azimuth_deg, solar_elevation_deg,
                       sun_relative_position, sun_stratum)

#: Where the 1024 px JPEG derivatives live. Not data/raw/: they are not what the
#: camera produced, and calling a derivative "raw" would be a lie the schema keeps.
DERIVED_ROOT = Path("data/interim/photos/own")
SIDECAR_PATH = Path("data/interim/own_photo_meta.csv")

#: Long edge of the stored JPEG, matching the plan's 1024 px rule (12.2).
MAX_EDGE_PX = 1024
JPEG_QUALITY = 92

PHOTO_SUFFIXES = {".dng", ".heic", ".heif", ".jpg", ".jpeg", ".png"}

#: Fallback session grouping, used only when a photo has no log entry.
SESSION_GAP_MIN = 20

_DATETIME_ORIGINAL, _OFFSET_ORIGINAL = 36867, 36880
_EXPOSURE, _FNUMBER, _ISO, _FOCAL = 33434, 33437, 34855, 37386
_EXIF_IFD, _GPS_IFD = 0x8769, 0x8825
_MAKE, _MODEL = 271, 272

SIDECAR_COLUMNS: list[str] = [
    "id", "sha256", "taken_at_utc", "session_id", "site", "site_source",
    "original_filename", "original_format", "original_bytes", "stored_path",
    "latitude", "longitude", "altitude_m",
    "compass_heading_deg", "direction_label",
    "sun_position_logged", "solar_azimuth_deg", "solar_elevation_deg",
    "sun_relative_computed", "sun_stratum",
    "sky_condition", "visibility_level", "farthest_landmark", "session_notes",
    "camera", "focal_length_mm", "iso", "exposure_s", "f_number",
]


def _register_heif() -> None:
    try:
        import pillow_heif
    except ImportError:
        return
    pillow_heif.register_heif_opener()


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def _as_float(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def _dms_to_degrees(triple, reference) -> float | None:
    """EXIF stores GPS as degrees/minutes/seconds plus a N/S/E/W letter."""
    try:
        degrees, minutes, seconds = (float(part) for part in triple)
    except (TypeError, ValueError):
        return None
    value = degrees + minutes / 60.0 + seconds / 3600.0
    return -value if str(reference).upper() in {"S", "W"} else value


def read_exif(path: Path) -> dict[str, object]:
    """Pull the fields the manifest and side-car need. Missing ones come back empty."""
    from PIL import Image

    out: dict[str, object] = {
        "datetime": "", "offset": "", "make": "", "model": "",
        "latitude": None, "longitude": None, "altitude_m": None, "bearing": None,
        "focal_mm": None, "iso": None, "exposure_s": None, "f_number": None,
    }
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
        out["focal_mm"] = _as_float(sub.get(_FOCAL))
        out["iso"] = _as_float(sub.get(_ISO))
        out["exposure_s"] = _as_float(sub.get(_EXPOSURE))
        out["f_number"] = _as_float(sub.get(_FNUMBER))
        try:
            gps = exif.get_ifd(_GPS_IFD)
        except Exception:
            gps = {}
        if gps:
            out["latitude"] = _dms_to_degrees(gps.get(2), gps.get(1))
            out["longitude"] = _dms_to_degrees(gps.get(4), gps.get(3))
            altitude = _as_float(gps.get(6))
            if altitude is not None and str(gps.get(5, 0)) == "1":
                altitude = -altitude          # below sea level
            out["altitude_m"] = altitude
            out["bearing"] = _as_float(gps.get(17))
    return out


def exif_moment(datetime_text: str, offset_text: str) -> tuple[datetime, bool]:
    """Turn an EXIF capture time into UTC, and say whether a zone was assumed."""
    if not datetime_text:
        raise ValueError("no EXIF DateTimeOriginal: cannot place the photo in time")
    wall = datetime.strptime(datetime_text, "%Y:%m:%d %H:%M:%S")
    if offset_text:
        try:
            aware = datetime.strptime(
                f"{datetime_text}{offset_text.strip().replace(' ', '')}",
                "%Y:%m:%d %H:%M:%S%z",
            )
        except ValueError:
            pass                               # unparseable: fall through to Nepal
        else:
            return aware.astimezone(timezone.utc), False
    return naive_local_to_utc(wall), True


def assign_sessions(moments: list[datetime], gap_min: int = SESSION_GAP_MIN) -> list[int]:
    """Group capture times into sessions numbered from 1, breaking on a long pause."""
    order = sorted(range(len(moments)), key=lambda i: moments[i])
    session_of = [0] * len(moments)
    current, previous = 0, None
    for index in order:
        moment = moments[index]
        if previous is None or (moment - previous).total_seconds() > gap_min * 60:
            current += 1
        session_of[index] = current
        previous = moment
    return session_of


def sequence_id(site: str, moment: datetime, session: int) -> str:
    return f"own-{site}-{local_date(moment).replace('-', '')}-s{session}"


def load_session_log(path: Path | None) -> dict[str, dict[str, str]]:
    """Map each image name in the capture log to its session row.

    Keyed by lowercased filename stem, because the log writes "IMG_3492" for a file
    called IMG_3492.DNG and the full "imadol_...dng" for the newer ones.
    """
    if path is None or not path.exists():
        return {}
    index: dict[str, dict[str, str]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            for name in (row.get("image_names") or "").split(","):
                name = name.strip()
                if not name:
                    continue
                index[re.sub(r"\.(dng|heic|heif|jpe?g|png)$", "", name, flags=re.I).lower()] = row
    return index


def load_known_hashes(manifest: Path) -> set[str]:
    if not manifest.exists():
        return set()
    with manifest.open(newline="", encoding="utf-8") as handle:
        return {row["sha256"] for row in csv.DictReader(handle) if row.get("sha256")}


def find_photos(source: Path) -> list[Path]:
    return sorted(
        path for path in source.rglob("*")
        if path.is_file() and path.suffix.lower() in PHOTO_SUFFIXES
    )


def stored_path(moment: datetime, photo_id: str) -> Path:
    """Where the 1024 px JPEG goes, foldered by Nepal-local capture date."""
    return DERIVED_ROOT / local_date(moment) / f"{photo_id}.jpg"


def render_derivative(source: Path, target: Path, max_edge: int = MAX_EDGE_PX) -> None:
    """Write a downscaled, upright JPEG. Never overwrites an existing file."""
    from PIL import Image, ImageOps

    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((max_edge, max_edge), Image.LANCZOS)
        image.save(target, "JPEG", quality=JPEG_QUALITY, optimize=True)


def build_records(photos: list[Path], sessions: dict[str, dict[str, str]],
                  fallback_site: str, view_type: str, known: set[str],
                  sites: dict, strata: dict | None = None
                  ) -> tuple[list[dict], list[dict], list[str]]:
    """Read each photo and build its manifest row and side-car row."""
    staged, skipped = [], []
    for path in photos:
        digest = sha256_file(path)
        if digest in known:
            skipped.append(f"{path.name}: already ingested (same sha256)")
            continue
        try:
            exif = read_exif(path)
            moment, assumed = exif_moment(str(exif["datetime"]), str(exif["offset"]))
        except Exception as error:
            skipped.append(f"{path.name}: {error}")
            continue

        logged = sessions.get(path.stem.lower(), {})
        site = (logged.get("site") or fallback_site or "").strip().lower()
        site_source = "capture log" if logged.get("site") else "--site"
        if site not in sites:
            skipped.append(
                f"{path.name}: site {site!r} is not in the label config "
                f"(known: {', '.join(sorted(sites)) or 'none'})")
            continue
        known.add(digest)
        staged.append((path, digest, moment, assumed, exif, logged, site, site_source))

    fallback = assign_sessions([item[2] for item in staged])
    rows, sidecar = [], []
    for (path, digest, moment, assumed, exif, logged, site, site_source), number in zip(
            staged, fallback):
        photo_id = f"own_{digest[:12]}"
        session = (logged.get("session_id") or "").strip() or sequence_id(site, moment, number)
        camera = " ".join(p for p in (str(exif["make"]), str(exif["model"])) if p)
        target = stored_path(moment, photo_id)

        rows.append({
            "id": photo_id,
            "path": target.as_posix(),
            "taken_at_utc": moment.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "tz_assumed": "true" if assumed else "false",
            "site": site,
            "source": "iphone",
            "view_type": view_type,
            "camera": camera,
            "sha256": digest,
            "sequence": session,
            "dataset": "own",
            "label_quality": "unlabelled",
        })

        latitude, longitude = exif["latitude"], exif["longitude"]
        azimuth = elevation = relative = None
        if latitude is not None and longitude is not None:
            azimuth = solar_azimuth_deg(moment, latitude, longitude)
            elevation = solar_elevation_deg(moment, latitude, longitude)
            if exif["bearing"] is not None:
                relative = sun_relative_position(float(exif["bearing"]), azimuth)

        def number_or_blank(value, digits=5):
            return "" if value is None else f"{float(value):.{digits}f}"

        sidecar.append({
            "id": photo_id,
            "sha256": digest,
            "taken_at_utc": moment.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "session_id": session,
            "site": site,
            "site_source": site_source,
            "original_filename": path.name,
            "original_format": path.suffix.lower().lstrip("."),
            "original_bytes": str(path.stat().st_size),
            "stored_path": target.as_posix(),
            "latitude": number_or_blank(latitude, 6),
            "longitude": number_or_blank(longitude, 6),
            "altitude_m": number_or_blank(exif["altitude_m"], 1),
            # Recorded, not trusted: D33 found the compass no better than a constant
            # guess, and the logged direction no better either.
            "compass_heading_deg": number_or_blank(exif["bearing"], 1),
            "direction_label": (logged.get("direction") or "").strip(),
            "sun_position_logged": (logged.get("sun_position") or "").strip(),
            # Exact: these need only time and position, both of which are reliable.
            "solar_azimuth_deg": number_or_blank(azimuth, 1),
            "solar_elevation_deg": number_or_blank(elevation, 2),
            "sun_relative_computed": relative or "",
            # Derived from the elevation above, which is the measurement of record.
            # Changing the thresholds is a filter, never a rewrite (D37).
            "sun_stratum": "" if elevation is None else sun_stratum(
                elevation,
                (strata or {}).get("daylight_min_deg", 5.0),
                (strata or {}).get("include_min_deg", 0.0)),
            "sky_condition": (logged.get("sky_condition") or "").strip(),
            "visibility_level": (logged.get("visibility_level") or "").strip(),
            "farthest_landmark": (logged.get("farthest_landmark") or "").strip(),
            "session_notes": (logged.get("notes") or "").strip(),
            "camera": camera,
            "focal_length_mm": number_or_blank(exif["focal_mm"], 2),
            "iso": number_or_blank(exif["iso"], 0),
            "exposure_s": number_or_blank(exif["exposure_s"], 6),
            "f_number": number_or_blank(exif["f_number"], 2),
        })
    return rows, sidecar, skipped


def append_csv(rows: list[dict], path: Path, columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        if fresh:
            writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--log", type=Path, default=None,
                        help="capture-log CSV (the Sessions sheet), for session ids "
                             "and the observations recorded at capture time")
    parser.add_argument("--site", default="",
                        help="site for photos the log does not cover")
    parser.add_argument("--view-type", default="unknown", choices=sorted(VIEW_TYPES))
    parser.add_argument("--config", type=Path, default=Path("configs/label_station.yaml"))
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--sidecar", type=Path, default=SIDECAR_PATH)
    parser.add_argument("--max-px", type=int, default=MAX_EDGE_PX)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    _register_heif()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    sites = config.get("sites") or {}
    if not args.source.is_dir():
        print(f"not a folder: {args.source}")
        return 2

    photos = find_photos(args.source)
    sessions = load_session_log(args.log)
    print(f"{len(photos)} photo(s) under {args.source}")
    if args.log:
        print(f"capture log: {len(sessions)} image name(s) across "
              f"{len({id(v) for v in sessions.values()})} session(s)")
    if not photos:
        return 0

    known = load_known_hashes(args.manifest)
    strata = config.get("own_photo_strata") or {}
    rows, sidecar, skipped = build_records(
        photos, sessions, args.site, args.view_type, known, sites, strata)
    for note in skipped:
        print(f"  skipped {note}")
    if not rows:
        print("nothing new to add")
        return 0

    groups = {row["sequence"] for row in rows}
    assumed = sum(1 for row in rows if row["tz_assumed"] == "true")
    unlogged = sum(1 for row in sidecar if row["session_id"].startswith("own-"))
    by_stratum: dict[str, list[dict]] = {}
    for meta in sidecar:
        by_stratum.setdefault(meta["sun_stratum"], []).append(meta)
    print(f"\n{len(rows)} new photo(s) in {len(groups)} session(s)")
    print(f"  {min(r['taken_at_utc'] for r in rows)} .. {max(r['taken_at_utc'] for r in rows)}")
    if assumed:
        print(f"  {assumed} had NO EXIF timezone; read as Nepal time (tz_assumed=true)")
    if unlogged:
        print(f"  {unlogged} had no capture-log entry; session inferred from time gaps")
    for name, label in (("daylight", "daylight, the headline set"),
                        ("low_sun", "low sun, reported separately"),
                        ("twilight", "twilight, kept and flagged, never mixed in")):
        group = by_stratum.get(name, [])
        if group:
            groups_here = len({row["session_id"] for row in group})
            print(f"  {len(group):>2} {name:<9} ({groups_here} session(s)) - {label}")

    problems = [f"{row['id']}: {p}" for row in rows for p in validate_row(row)]
    if problems:
        print("\nREFUSING to write: rows fail the manifest schema")
        for problem in problems:
            print(f"  {problem}")
        return 1

    if args.dry_run:
        print("\ndry run: nothing rendered, nothing written")
        return 0

    by_name = {photo.name: photo for photo in photos}
    for row, meta in zip(rows, sidecar):
        render_derivative(by_name[meta["original_filename"]], Path(row["path"]), args.max_px)
    append_csv(rows, args.manifest, COLUMNS)
    append_csv(sidecar, args.sidecar, SIDECAR_COLUMNS)
    print(f"\nwrote {len(rows)} row(s) to {args.manifest}")
    print(f"wrote {len(sidecar)} row(s) to {args.sidecar}")
    print(f"rendered {args.max_px} px JPEGs under {DERIVED_ROOT}/")
    print("\nThe originals stay in Drive; the side-car records filename, format and size.")
    print("Next: python -m src.label.match_station --config configs/label_station.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
