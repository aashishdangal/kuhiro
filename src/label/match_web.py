"""Label winter web-archive photos with station PM2.5, and report what they add.

Input:  data/interim/web_photos/commons_meta.csv   (src.ingest.web_photos)
        the station tables the D52 labeller reads (configs/label_all.yaml)
Output: data/processed/web_winter_labels.csv       verified + probable photos
        data/processed/web_winter_unverified.csv   everything else, kept apart
        data/web_winter_report.txt                 the funnel and the counts that matter

Labels come from `src.label.match_all.label_photo` unchanged: same sources, same tiers,
same ranking, same plausibility floor and station blocklist. Nothing here invents a
second labelling rule.

Two additions only:
* `station_day_mean_ugm3` - the chosen station's mean over the photo's Nepal-local day.
  For a photo whose clock is unverified this is the more honest number: a camera set a few
  hours wrong still lands on the right day far more often than on the right hour.
* `high_pm_day` - that day mean, or the label, at or above the section 12 threshold. Rows
  are written highest PM2.5 first, so the bad days are what a reader (and the downloader)
  sees first.

Nothing is written to data/manifest.csv. Adding a `dataset` value, and deciding whether
these photos train or test, is a log.md decision (D68), not a side effect of a script.

Usage:
    python -m src.label.match_web --config configs/collect_web_winter.yaml
"""

from __future__ import annotations

import argparse
import collections
import csv
import statistics
from datetime import datetime
from pathlib import Path

import yaml

from src.label.match_all import LABEL_COLUMNS, label_photo, load_config
from src.label.sources import build_sources, nepal_local_date, parse_utc
from src.nepal_time import NEPAL_OFFSET
from src.solar import solar_elevation_deg

SOURCE_PATHS = {
    "stations": Path("data/interim/stations.csv"),
    "hourly": Path("data/interim/aq_hourly.csv"),
    "measurements": Path("data/interim/measurements.csv"),
    "doenv_stations": Path("data/interim/doenv_stations.csv"),
    "daily": Path("data/interim/aq_daily.csv"),
    "doenv_realtime": Path("data/raw/aqms/opendatanepal_realtime"),
}

OUT_COLUMNS: list[str] = [
    "photo_id", "verification", "verification_reason", "pm25_ugm3", "pm_band",
    "station_day_mean_ugm3", "high_pm_day", "label_quality", "label_resolution",
    "label_source", "station_id", "station", "station_type", "station_distance_km",
    "time_gap_min", "match_basis", "label_outlier_flag", "unlabelled_reason",
    "label_group", "taken_at_utc", "taken_local", "tz_assumed", "time_evidence",
    "latitude", "longitude", "coord_source", "coord_shared_count", "in_kathmandu_valley",
    "sun_elevation_deg", "camera_make", "camera_model", "is_phone", "found_by",
    "licence", "licence_ok", "licence_url", "attribution_required", "artist", "credit",
    "uploader", "title", "page_url", "thumb_url", "original_url", "mime", "width", "height",
]

PM_BANDS = [(35.0, "0-35"), (60.0, "35-60"), (100.0, "60-100"), (float("inf"), ">=100")]


def pm_band(value: float) -> str:
    return next(name for edge, name in PM_BANDS if value < edge)


def in_window(row: dict[str, str], selection: dict) -> tuple[bool, str]:
    """Is this file a candidate winter photo? Returns (keep, reason it was dropped)."""
    if row["mime"] not in selection["image_mimes"]:
        return False, "not a photo (mime)"
    if not row["taken_at_utc"]:
        return False, "no capture time"
    if not row["latitude"]:
        return False, "no position"
    local = parse_utc(row["taken_at_utc"]) + NEPAL_OFFSET
    if local.year < int(selection["min_year"]):
        return False, "before official hourly PM2.5"
    if local.month not in selection["winter_months"]:
        return False, "not winter"
    elevation = solar_elevation_deg(parse_utc(row["taken_at_utc"]),
                                    float(row["latitude"]), float(row["longitude"]))
    row["sun_elevation_deg"] = f"{elevation:.1f}"
    if elevation < float(selection["min_sun_elevation_deg"]):
        return False, "night or twilight (sun < 5 deg)"
    return True, ""


def station_day_mean(adapters: dict, station_id: str, taken_at: datetime) -> float | None:
    """Mean of the chosen station's hourly readings over the photo's Nepal-local day."""
    openaq = adapters.get("openaq_hourly")
    if openaq is None or station_id not in openaq.series:
        return None
    day = nepal_local_date(taken_at)
    values = [float(r["pm25"]) for hour, r in openaq.series[station_id].items()
              if nepal_local_date(parse_utc(hour)) == day and float(r["pm25"]) > 0]
    return statistics.fmean(values) if len(values) >= 12 else None  # half a day at least


def label_rows(meta: list[dict[str, str]], config: dict, label_config: dict) -> tuple[
        list[dict[str, str]], collections.Counter]:
    """Return (output rows for every in-window file, funnel counter)."""
    adapters = build_sources(label_config, SOURCE_PATHS)
    selection = config["selection"]
    high = float(selection["high_pm_ugm3"])
    funnel: collections.Counter = collections.Counter()
    out: list[dict[str, str]] = []
    for row in meta:
        funnel["files"] += 1
        keep, why = in_window(row, selection)
        if not keep:
            funnel[f"dropped: {why}"] += 1
            continue
        funnel["winter daylight photos"] += 1
        photo = {"id": row["photo_id"], "dataset": "commons", "taken_at_utc": row["taken_at_utc"],
                 "site": "", "source": "commons", "sequence": row["sequence"]}
        gps = {row["photo_id"]: (float(row["latitude"]), float(row["longitude"]))}
        label, _candidates = label_photo(photo, adapters, label_config, {}, {}, gps)
        merged = {col: "" for col in OUT_COLUMNS}
        merged.update({k: v for k, v in row.items() if k in merged})
        merged.update({k: label[k] for k in LABEL_COLUMNS if k in merged and label.get(k)})
        if label["pm25_ugm3"]:
            value = float(label["pm25_ugm3"])
            merged["pm_band"] = pm_band(value)
            day_mean = station_day_mean(adapters, label["station_id"], parse_utc(row["taken_at_utc"]))
            if day_mean is not None:
                merged["station_day_mean_ugm3"] = f"{day_mean:.1f}"
            merged["high_pm_day"] = str(value >= high or (day_mean or 0) >= high).lower()
        out.append(merged)
    out.sort(key=lambda r: (-(float(r["pm25_ugm3"]) if r["pm25_ugm3"] else -1), r["taken_at_utc"]))
    return out, funnel


# --- the report -------------------------------------------------------------------


def groups(rows: list[dict[str, str]], sub_daily_only: bool = True) -> dict[str, dict[str, str]]:
    """{label_group: its best row}. Groups, not photos, are the sample size (CLAUDE.md)."""
    found: dict[str, dict[str, str]] = {}
    for r in rows:
        if not r["pm25_ugm3"]:
            continue
        if sub_daily_only and r["label_quality"] not in ("A", "B", "C", "L"):
            continue
        found.setdefault(r["label_group"], r)
    return found


def report(rows: list[dict[str, str]], funnel: collections.Counter, meta: list[dict[str, str]]) -> str:
    lines = ["Winter web-archive photos (Wikimedia Commons) - coverage report",
             f"generated {datetime.now().strftime('%Y-%m-%d %H:%M')} by src.label.match_web", "",
             "PHOTOS ARE NOT OBSERVATIONS. The unit is label_group = photographer + local day",
             "+ clock hour. Compare groups with the existing dataset: 471 sub-daily groups,",
             "10 of them in winter, 13 at >= 100 ug/m3 (log.md D61-D66).", "",
             "1. Funnel (every file the sweep found near an official station)"]
    lines += [f"   {k:<45} {v:>7}" for k, v in sorted(funnel.items(), key=lambda kv: -kv[1])]

    all_grades = collections.Counter(m["verification"] for m in meta)
    lines += ["", "2. Verification, all files (place + time evidence)",
              *[f"   {k:<12} {v:>7}" for k, v in all_grades.most_common()]]

    lines += ["", "3. Winter daylight photos by grade"]
    for grade in ("verified", "probable", "unverified"):
        sub = [r for r in rows if r["verification"] == grade]
        labelled = [r for r in sub if r["pm25_ugm3"]]
        g = groups(sub)
        g_high = sum(1 for r in g.values() if float(r["pm25_ugm3"]) >= 100)
        lines.append(f"   {grade:<11} photos {len(sub):>5}  labelled {len(labelled):>5}  "
                     f"sub-daily groups {len(g):>4}  of which >=100 ug/m3 {g_high:>3}")

    usable = [r for r in rows if r["verification"] in ("verified", "probable")]
    g = groups(usable)
    lines += ["", "4. Verified + probable: independent sub-daily groups by PM2.5 band"]
    bands = collections.Counter(pm_band(float(r["pm25_ugm3"])) for r in g.values())
    lines += [f"   {name:<8} {bands.get(name, 0):>5}" for _e, name in PM_BANDS]
    tiers = collections.Counter(r["label_quality"] for r in g.values())
    lines += ["   by tier: " + ", ".join(f"{t} {tiers[t]}" for t in sorted(tiers))]
    years = collections.Counter(
        f"{r['taken_local'][:7]}" for r in g.values())
    lines += ["   by month: " + ", ".join(f"{k} {v}" for k, v in sorted(years.items()))]
    valley = sum(1 for r in g.values() if r["in_kathmandu_valley"] == "true")
    lines += [f"   in Kathmandu Valley bbox: {valley} of {len(g)}"]
    w = len(groups(usable, sub_daily_only=False)) - len(g)
    lines += [f"   daily-only (tier W) groups, never pooled: {w}"]

    lines += ["", "5. Unverified, labelled at DAY level (station_day_mean), for a sense of scale only"]
    unv = [r for r in rows if r["verification"] == "unverified" and r["station_day_mean_ugm3"]]
    days = {r["label_group"].split("@")[0]: r for r in unv}  # photographer + local day
    hi = sum(1 for r in days.values() if float(r["station_day_mean_ugm3"]) >= 100)
    lines.append(f"   photographer-days {len(days)}, on days averaging >= 100 ug/m3: {hi}")
    reasons = collections.Counter(r["verification_reason"].split(";")[0] for r in rows
                                  if r["verification"] == "unverified")
    lines += ["   main reason unverified:", *[f"     {v:>5}  {k}" for k, v in reasons.most_common(6)]]

    lines += ["", "6. Licences of winter daylight photos"]
    lic = collections.Counter(r["licence"] or "(none)" for r in rows)
    lines += [f"   {v:>5}  {k}" for k, v in lic.most_common(8)]
    blocked = sum(1 for r in rows if r["licence_ok"] != "true")
    lines += [f"   not downloadable under the licence gate: {blocked}"]

    cat = [r for r in rows if "category" in r["found_by"] and "geosearch" not in r["found_by"]]
    lines += ["", "7. Selection", f"   found ONLY via an appearance category: {len(cat)} "
              "(selected on the outcome - exclude from any reported evaluation)"]
    shared = sum(1 for r in rows if r["coord_source"] == "page"
                 and r["coord_shared_count"] and int(r["coord_shared_count"]) >= 10)
    lines += [f"   positioned by a page coordinate shared by >= 10 files (likely centroid): {shared}"]

    lines += ["", "8. Not yet known - check after download, before any use",
              "   * whether each photo shows sky or distance at all (temple interiors and",
              "     close-ups are common on Commons): view_type / depth_bin tagging",
              "   * identifiable people: never publish an image, publish ids + a script",
              "   * near-duplicate uploads of one shot (sha256 after download)"]
    return "\n".join(lines) + "\n"


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/collect_web_winter.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    label_config = load_config(Path(config["label_config"]))
    with Path(config["output"]["meta_csv"]).open(newline="", encoding="utf-8") as f:
        meta = list(csv.DictReader(f))

    rows, funnel = label_rows(meta, config, label_config)
    usable = [r for r in rows if r["verification"] in ("verified", "probable")]
    unverified = [r for r in rows if r["verification"] == "unverified"]
    write_csv(Path(config["output"]["labels_csv"]), usable)
    write_csv(Path(config["output"]["unverified_csv"]), unverified)
    text = report(rows, funnel, meta)
    Path(config["output"]["report"]).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
