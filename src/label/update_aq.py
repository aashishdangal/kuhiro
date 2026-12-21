"""Incremental OpenAQ update: fetch only the hours since each station's last reading (D110).

`fetch_aq` rebuilds the whole table from 2017 (about an hour), and its `--only-station` option
writes a table holding only those stations. This module tops the existing table up instead:

1. Read data/interim/aq_hourly.csv and stations.csv as they stand.
2. For every OpenAQ PM2.5 sensor at a station that reported within `active_days`, fetch from
   (that station's last hour - `overlap_hours`) to now. Dead stations are not re-asked.
3. Save each sensor's response as received to data/raw/aqms/openaq/updates/<run>/sensor_<id>.jsonl
   (a new file each run, opened with "x": data/raw/ stays append-only).
4. Clean exactly as fetch_aq does (plausibility range, sentinels, sensor averaging), let the fresh
   value win for any (station, hour) it overlaps, re-run the isolated-spike filter on the result and
   rewrite the two interim tables (regenerable; the previous table is copied to temp/ first).

Stations OpenAQ lists that the table does not know are reported, not added: they need the place
and type classification only the full fetch does.

Usage (key from the environment, never a file):
    python -m src.label.update_aq --config configs/collect_nepal.yaml [--dry-run]
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from src.label.fetch_aq import (HOURLY_COLUMNS, HOURLY_PATH, STATION_COLUMNS, STATIONS_PATH,
                                RateLimiter, _reading_hour, average_station_hours,
                                drop_isolated_spikes, fetch_locations, fetch_sensor_hours,
                                pm25_sensors, summarise_coverage, usable_pm25, write_csv)

UPDATES_DIR = Path("data/raw/aqms/openaq/updates")
BACKUP_DIR = Path("temp/aq_backup")
HOUR_FMT = "%Y-%m-%dT%H:00:00Z"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def last_hours(hourly: list[dict[str, str]]) -> dict[str, str]:
    last: dict[str, str] = {}
    for row in hourly:
        if row["hour_utc"] > last.get(row["station_id"], ""):
            last[row["station_id"]] = row["hour_utc"]
    return last


def fetch_from(last_hour: str, now: datetime, active_days: int, overlap_hours: int) -> datetime | None:
    """Start of the window to re-ask, or None for a station silent longer than active_days."""
    last = datetime.strptime(last_hour, HOUR_FMT).replace(tzinfo=timezone.utc)
    if now - last > timedelta(days=active_days):
        return None
    return last - timedelta(hours=overlap_hours)


def merge(old: list[dict[str, str]], new: list[dict[str, str]]) -> tuple[list[dict[str, str]], int, int]:
    """Old rows plus new; a fresh value replaces an old one for the same (station, hour)."""
    fresh = {(r["station_id"], r["hour_utc"]): r for r in new}
    kept = [r for r in old if (r["station_id"], r["hour_utc"]) not in fresh]
    replaced = len(old) - len(kept)
    rows = sorted(kept + list(fresh.values()), key=lambda r: (r["station_id"], r["hour_utc"]))
    return rows, len(fresh) - replaced, replaced


def new_spikes_only(rows: list[dict[str, str]], fresh: set[tuple[str, str]], s: dict
                    ) -> tuple[list[dict[str, str]], list[dict]]:
    """Run the D43 spike filter with full context, but only let it remove FRESH hours.

    Old hours were already judged when the table was built; re-judging them after neighbours
    changed would silently alter labels that nothing in this update touched.
    """
    _, spikes = drop_isolated_spikes(rows, s["spike_floor_pm25"], s["spike_ratio"], s["spike_gap_hours"])
    drop = {(x["station_id"], x["hour_utc"]) for x in spikes} & fresh
    return ([r for r in rows if (r["station_id"], r["hour_utc"]) not in drop],
            [x for x in spikes if (x["station_id"], x["hour_utc"]) in drop])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=Path("configs/collect_nepal.yaml"))
    ap.add_argument("--active-days", type=int, default=60)
    ap.add_argument("--overlap-hours", type=int, default=48)
    ap.add_argument("--dry-run", action="store_true", help="plan only: no request, nothing written")
    a = ap.parse_args()
    config = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    s = config["stations"]
    now = datetime.now(timezone.utc)

    hourly, stations = read_csv(HOURLY_PATH), read_csv(STATIONS_PATH)
    last = last_hours(hourly)
    known = {st["station_id"] for st in stations}
    limiter = RateLimiter(s["requests_per_minute"])
    sensors = pm25_sensors(fetch_locations(config, limiter))
    unknown = sorted({x["station_id"] for x in sensors} - known)
    plan = []
    for x in sensors:
        if x["station_id"] not in last:
            continue
        start = fetch_from(last[x["station_id"]], now, a.active_days, a.overlap_hours)
        if start is not None:
            plan.append((x, start))
    print(f"{len(sensors)} OpenAQ PM2.5 sensors; {len(plan)} at stations active in the last "
          f"{a.active_days} days will be topped up; {len(unknown)} listed station(s) not in the table")
    if plan:
        print(f"  earliest window start {min(p[1] for p in plan):%Y-%m-%d %H:00}Z, now {now:%Y-%m-%d %H:%M}Z")
    if a.dry_run:
        return 0

    run_dir = UPDATES_DIR / now.strftime("%Y%m%dT%H%MZ")
    run_dir.mkdir(parents=True, exist_ok=False)
    raw_rows = []
    for n, (x, start) in enumerate(plan, 1):
        got = fetch_sensor_hours(x["sensor_id"], start, now, config, limiter)
        with (run_dir / f"sensor_{x['sensor_id']}.jsonl").open("x", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in got)
        for r in got:
            hour, value = _reading_hour(r), usable_pm25(r.get("value"), s["min_pm25"], s["max_pm25"])
            if hour and value is not None:
                raw_rows.append({"station_id": x["station_id"], "hour_utc": hour,
                                 "pm25": f"{value:.2f}", "source": "openaq"})
        if n % 20 == 0:
            print(f"  [{n}/{len(plan)}] sensors fetched")
    (run_dir / "run.json").write_text(json.dumps({"run_utc": now.isoformat(), "sensors": len(plan),
        "active_days": a.active_days, "overlap_hours": a.overlap_hours}, indent=1), encoding="utf-8")

    new = average_station_hours(raw_rows)
    merged, added, replaced = merge(hourly, new)
    merged, spikes = new_spikes_only(merged, {(r["station_id"], r["hour_utc"]) for r in new}, s)
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    for p in (HOURLY_PATH, STATIONS_PATH):
        shutil.copy(p, BACKUP_DIR / f"{p.stem}_before_{now:%Y%m%dT%H%MZ}.csv")
    coverage = summarise_coverage(merged)
    for st in stations:
        st.update(coverage.get(st["station_id"], {"first_hour_utc": "", "last_hour_utc": "", "n_hours": "0"}))
    write_csv(STATIONS_PATH, STATION_COLUMNS, stations)
    write_csv(HOURLY_PATH, HOURLY_COLUMNS, merged)
    print(f"raw responses: {run_dir}")
    print(f"station-hours: {len(hourly)} -> {len(merged)}  (+{added} new, {replaced} re-fetched overlap, "
          f"{len(spikes)} isolated spikes dropped among the fresh hours)")
    print(f"latest hour now {max(r['hour_utc'] for r in merged)}; previous tables copied to {BACKUP_DIR}")
    if unknown:
        print(f"  {len(unknown)} new station(s) need the full fetch_aq to be classified: {', '.join(unknown[:8])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
