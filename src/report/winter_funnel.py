"""Where do the winter Mapillary photos go? A drop-out report for the smog season (D85).

    python -m src.report.winter_funnel            # -> temp/winter_funnel.txt (+ printed)

6,352 Mapillary frames in Nepal were taken in Dec-Feb, but only ~150 reach a usable label.
This traces every smog-season frame through the SAME filters and the SAME labeller as
src.ingest.coverage, records the first step each one fails, and, for the steps that are
choices rather than physics (low sun, panoramas), what the frame WOULD be labelled if the
choice were relaxed. It reads only; it writes no data table and changes no filter.

Counts are given in label groups (sequence + hour), the real sample size, not frames.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from src.geo import haversine_km
from src.ingest.coverage import hour_key, local_parts, match_photo_all_sources, parse_utc
from src.solar import solar_elevation_deg

SEASON_MONTHS = {12: "Dec", 1: "Jan", 2: "Feb"}
HIGH = 100.0


def load_stations() -> list[tuple[str, float, float, str, str]]:
    """(name, lat, lon, first_hour, last_hour) for every station any source can offer."""
    out = []
    for path in (Path("data/interim/stations.csv"), Path("data/interim/doenv_stations.csv")):
        with path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                try:
                    out.append((r["name"], float(r["latitude"]), float(r["longitude"]),
                                r.get("first_hour_utc", ""), r.get("last_hour_utc", "")))
                except (KeyError, ValueError):
                    continue
    return out


def why_unlabelled(photo: dict, stations: list, radius_km: float) -> str:
    """The plainest reason no source offered a label: no station near, or none running then."""
    lat, lon = float(photo["latitude"]), float(photo["longitude"])
    near = [s for s in stations if haversine_km(lat, lon, s[1], s[2]) <= radius_km]
    if not near:
        return "no station within 5 km"
    t = photo["captured_at_utc"][:19]
    running = [s for s in near if (not s[3] or s[3][:19] <= t) and (not s[4] or t <= s[4][:19])]
    if not running:
        return "station(s) nearby, none operating yet/anymore"
    return "station nearby and operating, but no reading that hour/day"


def trace(cfg: dict, label_cfg: dict, adapters: dict, frames: list[dict], stations: list) -> list[dict]:
    """One row per frame: the step it fails first, and its label if the choices were relaxed."""
    from src.label.match_all import excluded_sets
    excluded = excluded_sets(label_cfg)
    settings = {n: (label_cfg.get("sources") or {}).get(n) or {} for n in adapters}
    min_sun, radius = cfg["exclusions"]["min_sun_elevation_deg"], cfg["stations"]["radius_km"]
    rows = []
    for p in frames:
        moment = parse_utc(p["captured_at_utc"])
        sun = solar_elevation_deg(moment, float(p["latitude"]), float(p["longitude"]))
        label = match_photo_all_sources(p, adapters, label_cfg, excluded, settings)
        pano = str(p.get("is_pano", "")).lower() == "true"
        if sun < 0:
            step = "night (sun below horizon)"
        elif pano:
            step = "panorama (choice)"
        elif sun < min_sun:
            step = f"low sun 0-{min_sun:g} deg (choice)"
        elif not label:
            step = why_unlabelled(p, stations, radius)
        else:
            step = "labelled"
        rows.append({
            "image_id": p["image_id"], "group": f"{p['sequence']}_{hour_key(moment)}",
            "month": SEASON_MONTHS[int(local_parts(moment)[0][5:7])], "step": step, "sun": round(sun, 1),
            "pm25": float(label["pm25"]) if label else None,
            "resolution": label.get("label_resolution", "") if label else "",
            "tier": label.get("label_tier", "") if label else "",
        })
    return rows


def summarise(rows: list[dict]) -> list[str]:
    """Group-level table: a group's fate is the best step any of its frames reached."""
    order = ["labelled", "panorama (choice)", "low sun 0-5 deg (choice)",
             "station nearby and operating, but no reading that hour/day",
             "station(s) nearby, none operating yet/anymore", "no station within 5 km",
             "night (sun below horizon)"]
    rank = {s: i for i, s in enumerate(order)}
    groups: dict[str, dict] = {}
    for r in rows:
        g = groups.get(r["group"])
        if g is None or rank.get(r["step"], 99) < rank.get(g["step"], 99):
            groups[r["group"]] = r
    out = [f"Smog-season (Dec-Feb) Mapillary frames: {len(rows):,} in {len(groups):,} label groups", ""]
    out.append(f"{'first step failed':62s} {'frames':>7s} {'groups':>7s}  of which labelled if relaxed")
    frame_steps = Counter(r["step"] for r in rows)
    group_steps = Counter(g["step"] for g in groups.values())
    for s in order:
        if not frame_steps.get(s):
            continue
        relaxed = [g for g in groups.values() if g["step"] == s and g["pm25"] is not None]
        extra = ""
        if "choice" in s:
            sub = [g for g in relaxed if g["resolution"] != "daily"]
            hi = [g for g in sub if g["pm25"] >= HIGH]
            extra = f"{len(relaxed)} groups ({len(sub)} sub-daily, {len(hi)} of those >= {HIGH:.0f} ug/m3)"
        out.append(f"{s:62s} {frame_steps[s]:7,d} {group_steps[s]:7,d}  {extra}")
    lab = [g for g in groups.values() if g["step"] == "labelled"]
    sub = [g for g in lab if g["resolution"] != "daily"]
    out += ["", f"Labelled groups: {len(lab)} ({len(sub)} sub-daily, {len(lab) - len(sub)} daily-only)",
            f"  sub-daily >= {HIGH:.0f} ug/m3: {sum(g['pm25'] >= HIGH for g in sub)}; "
            f"daily-only >= {HIGH:.0f}: {sum(g['pm25'] >= HIGH for g in lab if g['resolution'] == 'daily')}"]
    by_month = defaultdict(Counter)
    for g in groups.values():
        by_month[g["month"]][g["step"]] += 1
    out += ["", "Groups by month and fate:"]
    for m in ("Dec", "Jan", "Feb"):
        out.append(f"  {m}: " + ", ".join(f"{k} {v}" for k, v in by_month[m].most_common()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=Path("configs/collect_nepal.yaml"))
    ap.add_argument("--label-config", type=Path, default=Path("configs/label_all.yaml"))
    ap.add_argument("--out", type=Path, default=Path("temp/winter_funnel.txt"))
    a = ap.parse_args()
    from src.label.match_all import load_config
    from src.label.sources import build_sources
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    label_cfg = load_config(a.label_config)
    adapters = build_sources(label_cfg, {
        "stations": Path("data/interim/stations.csv"), "hourly": Path("data/interim/aq_hourly.csv"),
        "measurements": Path("data/interim/measurements.csv"), "doenv_stations": Path("data/interim/doenv_stations.csv"),
        "daily": Path("data/interim/aq_daily.csv"), "doenv_realtime": Path("data/raw/aqms/opendatanepal_realtime"),
        "doenv_hourly": Path("data/interim/aq_doenv_hourly.csv"),   # D94
    })
    with Path("data/interim/mapillary_meta.csv").open(newline="", encoding="utf-8") as f:
        frames = [p for p in csv.DictReader(f)
                  if p["captured_at_utc"] and int(local_parts(parse_utc(p["captured_at_utc"]))[0][5:7]) in SEASON_MONTHS]
    rows = trace(cfg, label_cfg, adapters, frames, load_stations())
    text = "\n".join(summarise(rows))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text + "\n", encoding="utf-8")
    with a.out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(text)


if __name__ == "__main__":
    main()
