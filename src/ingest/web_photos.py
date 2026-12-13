"""Normalise the Commons cache into one row per file, and grade how far it can be trusted.

Input:  data/raw/web_photos/commons/files.jsonl   (from src.ingest.fetch_commons)
Output: data/interim/web_photos/commons_meta.csv  (rebuilt from the cache on every run)

## Why a verification grade at all

A web photo has two facts we cannot see for ourselves: where and when it was taken. A label
is only as good as both, and Commons supplies them with very uneven evidence:

* **Place.** A file page's coordinate is often typed in by the uploader, and is sometimes a
  city centroid - one sample had EXIF GPS at 27.7140 N while its page said 27.7172 N, the
  centre of Kathmandu. Only the camera's own EXIF GPS counts as a verified position.
  `coord_shared_count` counts files sharing a page coordinate exactly, so centroids show up.
* **Time.** EXIF `DateTimeOriginal` is the camera clock **with no time zone**. Commons
  keeps an explicit offset (`OffsetTimeOriginal`) or a GPS UTC timestamp only rarely (0 of
  40 in a sample). A phone sets its clock from the network, so a phone photo that also
  carries EXIF GPS is very probably local Nepal time; a DSLR clock is set by hand, often to a
  visitor's home zone, and nothing in the file says which.

So three grades, kept apart and never pooled:

| grade        | place         | time                                            |
|--------------|---------------|-------------------------------------------------|
| `verified`   | EXIF GPS      | explicit EXIF offset, or GPS UTC timestamp       |
| `probable`   | EXIF GPS      | phone camera clock, assumed Nepal time           |
| `unverified` | anything else | camera clock of unknown zone, page date, or none |

`tz_assumed` is "true" whenever Nepal time was assumed rather than read, matching the
manifest column of the same name. `verification_reason` says what failed.

Usage:
    python -m src.ingest.web_photos --config configs/collect_web_winter.yaml
"""

from __future__ import annotations

import argparse
import collections
import csv
import html
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from src.ingest.fetch_commons import read_jsonl
from src.nepal_time import NEPAL_OFFSET

META_COLUMNS: list[str] = [
    "photo_id", "pageid", "title", "page_url", "original_url", "thumb_url", "mime",
    "width", "height", "uploader", "upload_time_utc", "artist", "credit",
    "licence", "licence_url", "attribution_required", "usage_terms", "licence_ok",
    "page_latitude", "page_longitude", "exif_latitude", "exif_longitude",
    "coord_source", "latitude", "longitude", "coord_shared_count",
    "exif_datetime_original", "exif_offset", "gps_utc", "taken_local", "taken_at_utc",
    "tz_assumed", "time_evidence", "clock_offset_vs_gps_min",
    "camera_make", "camera_model", "is_phone",
    "verification", "verification_reason", "found_by", "sequence", "categories",
    "fetched_at_utc",
]

_EXIF_DT = re.compile(r"^\s*(\d{4})[:\-](\d{2})[:\-](\d{2})[ T](\d{2}):(\d{2})(?::(\d{2}))?")
_OFFSET = re.compile(r"^\s*([+-])(\d{2}):?(\d{2})\s*$")
_TAG = re.compile(r"<[^>]+>")


# --- small parsers ----------------------------------------------------------------


def parse_exif_datetime(value: object) -> datetime | None:
    """Parse '2019:01:05 13:20:11' (or the dashed form) into a NAIVE datetime.

    Naive on purpose: the camera clock has no zone, and pretending otherwise is the bug.
    All-zero and pre-2000 values are camera defaults, not dates, and return None.
    """
    if not isinstance(value, str):
        return None
    match = _EXIF_DT.match(value)
    if not match:
        return None
    year, month, day, hour, minute = (int(g) for g in match.groups()[:5])
    second = int(match.group(6) or 0)
    if year < 2000:
        return None
    try:
        return datetime(year, month, day, hour, minute, second)
    except ValueError:
        return None


def parse_offset(value: object) -> timedelta | None:
    """Parse an EXIF offset such as '+05:45' into a timedelta."""
    if not isinstance(value, str):
        return None
    match = _OFFSET.match(value)
    if not match:
        return None
    sign = 1 if match.group(1) == "+" else -1
    return sign * timedelta(hours=int(match.group(2)), minutes=int(match.group(3)))


def parse_gps_utc(date_stamp: object, time_stamp: object) -> datetime | None:
    """Combine GPSDateStamp + GPSTimeStamp into an aware UTC datetime, if both parse."""
    if not isinstance(date_stamp, str) or time_stamp in (None, ""):
        return None
    if isinstance(time_stamp, (list, tuple)) and len(time_stamp) == 3:
        time_stamp = ":".join(f"{int(float(x)):02d}" for x in time_stamp)
    found = parse_exif_datetime(f"{date_stamp.strip()} {str(time_stamp).strip()}")
    return found.replace(tzinfo=timezone.utc) if found else None


def strip_html(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(html.unescape(_TAG.sub(" ", value)).split())


def is_phone(make: str, model: str, phones: dict) -> bool:
    """Is this camera a phone, whose clock the network sets?"""
    make_l = (make or "").strip().lower()
    model_s = (model or "").strip()
    if not make_l:
        return False
    for prefix_make, prefixes in (phones.get("model_prefixes") or {}).items():
        if make_l.startswith(prefix_make):
            return any(model_s.startswith(p) for p in prefixes)
    if make_l.startswith("apple"):
        return model_s.lower().startswith("iphone")
    return any(make_l.startswith(m) for m in phones.get("makes") or [])


def licence_ok(short_name: str, licences: dict) -> bool:
    """May we download this file? Strict: only the listed open licences."""
    name = (short_name or "").strip()
    if not name:
        return False
    if any(bad.lower() in name.lower() for bad in licences.get("refused_substrings") or []):
        return False
    return any(name.upper().startswith(p.upper()) for p in licences.get("allowed_prefixes") or [])


def valid_coord(lat: object, lon: object) -> tuple[float, float] | None:
    try:
        lat_f, lon_f = float(lat), float(lon)
    except (TypeError, ValueError):
        return None
    if lat_f == 0.0 and lon_f == 0.0:
        return None  # the classic "no fix" value
    if not (-90 <= lat_f <= 90 and -180 <= lon_f <= 180):
        return None
    return lat_f, lon_f


# --- one file ---------------------------------------------------------------------


def grade(coord_source: str, time_evidence: str, clock_ok: bool) -> tuple[str, str]:
    """Return (verification, reason). See the module docstring for the table."""
    reasons: list[str] = []
    if coord_source != "exif_gps":
        reasons.append(f"position from {coord_source or 'nowhere'}, not EXIF GPS")
    if not clock_ok:
        reasons.append("camera clock implausible (after upload, or no date)")
    if time_evidence in ("exif_offset", "gps_utc"):
        time_grade = "verified"
    elif time_evidence == "exif_local_phone":
        time_grade = "probable"
    else:
        time_grade = "unverified"
        reasons.append({
            "exif_local_camera": "non-phone camera clock, time zone unknown",
            "page_date": "date typed on the file page, not from EXIF",
            "none": "no capture time",
        }.get(time_evidence, time_evidence))
    if reasons:
        return "unverified", "; ".join(reasons)
    return time_grade, ""


def parse_page(record: dict, config: dict) -> dict[str, str]:
    """Turn one cached page object into a meta row."""
    page = record["page"]
    info = (page.get("imageinfo") or [{}])[0]
    ext = {k: (v.get("value") if isinstance(v, dict) else v)
           for k, v in (info.get("extmetadata") or {}).items()}
    exif = {m["name"]: m.get("value") for m in (info.get("metadata") or []) if "name" in m}

    row = {col: "" for col in META_COLUMNS}
    pageid = int(page["pageid"])
    title = page.get("title", "")
    row.update({
        "photo_id": f"commons_{pageid}",
        "pageid": str(pageid),
        "title": title,
        "page_url": info.get("descriptionurl", ""),
        "original_url": info.get("url", ""),
        "thumb_url": info.get("thumburl", ""),
        "mime": info.get("mime", ""),
        "width": str(info.get("width", "")),
        "height": str(info.get("height", "")),
        "uploader": info.get("user", ""),
        "upload_time_utc": info.get("timestamp", ""),
        "artist": strip_html(ext.get("Artist")),
        "credit": strip_html(ext.get("Credit")),
        "licence": strip_html(ext.get("LicenseShortName")),
        "licence_url": strip_html(ext.get("LicenseUrl")),
        "attribution_required": strip_html(ext.get("AttributionRequired")),
        "usage_terms": strip_html(ext.get("UsageTerms")),
        "found_by": "|".join(record.get("found_by") or []),
        "categories": "|".join(c.get("title", "").removeprefix("Category:")
                               for c in page.get("categories") or []),
        "fetched_at_utc": record.get("fetched_at_utc", ""),
    })
    row["licence_ok"] = str(licence_ok(row["licence"], config["licences"])).lower()

    # --- place
    primary = next((c for c in page.get("coordinates") or [] if c.get("primary")), None)
    page_coord = (valid_coord(primary["lat"], primary["lon"]) if primary
                  else valid_coord(ext.get("GPSLatitude"), ext.get("GPSLongitude")))
    exif_coord = valid_coord(exif.get("GPSLatitude"), exif.get("GPSLongitude"))
    if page_coord:
        row["page_latitude"], row["page_longitude"] = f"{page_coord[0]:.6f}", f"{page_coord[1]:.6f}"
    if exif_coord:
        row["exif_latitude"], row["exif_longitude"] = f"{exif_coord[0]:.6f}", f"{exif_coord[1]:.6f}"
    chosen = exif_coord or page_coord
    row["coord_source"] = "exif_gps" if exif_coord else ("page" if page_coord else "")
    if chosen:
        row["latitude"], row["longitude"] = f"{chosen[0]:.6f}", f"{chosen[1]:.6f}"

    # --- camera
    make, model = str(exif.get("Make") or "").strip(), str(exif.get("Model") or "").strip()
    phone = is_phone(make, model, config["phones"])
    row.update({"camera_make": make, "camera_model": model, "is_phone": str(phone).lower()})

    # --- time
    local = parse_exif_datetime(exif.get("DateTimeOriginal"))
    offset = parse_offset(exif.get("OffsetTimeOriginal"))
    gps_utc = parse_gps_utc(exif.get("GPSDateStamp"), exif.get("GPSTimeStamp"))
    row["exif_datetime_original"] = str(exif.get("DateTimeOriginal") or "")
    row["exif_offset"] = str(exif.get("OffsetTimeOriginal") or "")
    if gps_utc:
        row["gps_utc"] = gps_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

    taken_utc: datetime | None = None
    tz_assumed = False
    if local and offset is not None:
        taken_utc = (local - offset).replace(tzinfo=timezone.utc)
        evidence = "exif_offset"
    elif gps_utc:
        taken_utc = gps_utc
        evidence = "gps_utc"
        if local:
            clock = (local.replace(tzinfo=timezone.utc) - gps_utc).total_seconds() / 60.0
            row["clock_offset_vs_gps_min"] = f"{clock:.0f}"
    elif local:
        taken_utc = (local - NEPAL_OFFSET).replace(tzinfo=timezone.utc)
        tz_assumed = True
        evidence = "exif_local_phone" if (phone and exif_coord) else "exif_local_camera"
    else:
        page_local = parse_exif_datetime(ext.get("DateTimeOriginal"))
        if page_local:
            taken_utc = (page_local - NEPAL_OFFSET).replace(tzinfo=timezone.utc)
            tz_assumed = True
            evidence = "page_date"
        else:
            evidence = "none"

    clock_ok = taken_utc is not None
    if taken_utc is not None:
        row["taken_at_utc"] = taken_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        row["taken_local"] = (taken_utc + NEPAL_OFFSET).strftime("%Y-%m-%d %H:%M:%S")
        try:
            uploaded = datetime.fromisoformat(row["upload_time_utc"].replace("Z", "+00:00"))
            # A day of slack for clock error; a photo cannot postdate its own upload.
            clock_ok = taken_utc <= uploaded + timedelta(days=1)
        except ValueError:
            pass
    row["tz_assumed"] = str(tz_assumed).lower()
    row["time_evidence"] = evidence
    row["verification"], row["verification_reason"] = grade(
        row["coord_source"], evidence, clock_ok
    )

    # One photographer on one local day: frames minutes apart are near-duplicates, and the
    # labeller turns this + clock hour into label_group, the real unit of observation.
    day = row["taken_local"][:10] or "undated"
    row["sequence"] = f"commons:{row['uploader'] or 'unknown'}:{day}"
    return row


def build(config: dict) -> list[dict[str, str]]:
    files_path = Path(config["output"]["raw_dir"]) / "files.jsonl"
    rows: dict[str, dict[str, str]] = {}
    for record in read_jsonl(files_path):
        row = parse_page(record, config)
        # Keep the latest fetch of a file if it was ever fetched twice.
        rows[row["photo_id"]] = row
    shared = collections.Counter(
        (r["page_latitude"], r["page_longitude"]) for r in rows.values() if r["page_latitude"]
    )
    for row in rows.values():
        if row["page_latitude"]:
            row["coord_shared_count"] = str(shared[(row["page_latitude"], row["page_longitude"])])
    return sorted(rows.values(), key=lambda r: int(r["pageid"]))


def write_csv(path: Path, rows: list[dict[str, str]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/collect_web_winter.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    rows = build(config)
    out = Path(config["output"]["meta_csv"])
    write_csv(out, rows, META_COLUMNS)
    grades = collections.Counter(r["verification"] for r in rows)
    print(f"{len(rows)} files -> {out}  {dict(grades)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
