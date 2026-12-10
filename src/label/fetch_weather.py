"""Fetch hourly weather for every photo in the project, from the Open-Meteo archive.

What this is for
----------------
Weather is an explicit factor in this project, not noise (CLAUDE.md). Humidity is the
reason: a high-RH morning looks hazy on camera while the air is clean, so a model given
only pixels will read water as pollution. The weather-only XGBoost baseline also cannot be
run at all without this table, and CLAUDE.md requires every result to be reported next to
it - "a model that doesn't beat them isn't a result".

What the data IS, stated plainly because the paper has to say it
---------------------------------------------------------------
ERA5 / ERA5-Land REANALYSIS, served by archive-api.open-meteo.com. A reanalysis is a
weather model run backwards over history with observations assimilated into it: it is an
estimate on a ~11 km grid, not a measurement at the camera. In the Kathmandu bowl that
matters - a grid cell this size cannot resolve the valley floor against its rim.

One cache, both datasets
------------------------
The cache is keyed by GRID CELL and DATE RANGE, never by photo. ERA5-Land's own cell is
~11 km, so every photo inside one cell gets the identical series; our 109 handheld photos
need 5 cells and the 230,074 Mapillary frames need 39. Fetching per photo would be 230k
requests for 44 distinct answers.

That is also why this is being built before the Mapillary images are downloaded rather
than after: the fetch is driven by coordinates in the metadata tables, so the Mapillary
years are covered now, and when the images land the matcher joins against a cache that
already exists. Re-running costs only the (cell, days) not already held.

Append-only, as data/raw/ must be
---------------------------------
Nothing here is ever overwritten. Each fetched range becomes a new CSV, and
`coverage.jsonl` records which cell and which days it holds, with the model name and the
fetch time. Re-running subtracts what is covered from what is needed and fetches only the
remainder, so an interrupted run resumes.

ERA5 is finalised with a ~5 day lag, so recent days cannot be fetched yet. Those are
reported as PENDING and deliberately not written, because caching a hole would make a
later run skip them.

Boundary-layer height is NOT here, and that is a real gap: see configs/weather.yaml.

Usage:
    python -m src.label.fetch_weather --config configs/weather.yaml --dry-run
    python -m src.label.fetch_weather --config configs/weather.yaml --source own
    python -m src.label.fetch_weather --config configs/weather.yaml --limit-requests 5
    python -m src.label.fetch_weather --config configs/weather.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path("configs/weather.yaml")
CACHE_DIR = Path("data/raw/weather/openmeteo")
COVERAGE_INDEX = "coverage.jsonl"

# Columns every cached CSV carries. The weather variables follow, in config order, so the
# header is self-describing and the variable list can grow without breaking old files.
BASE_COLUMNS = [
    "cell_lat",
    "cell_lon",
    "grid_lat",
    "grid_lon",
    "elevation_m",
    "time_utc",
]
TRAILING_COLUMNS = ["model", "fetched_at_utc"]


# --------------------------------------------------------------------------------------
# config


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    with path.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    for key in ("api_url", "grid_resolution_deg", "hourly_variables", "point_sources"):
        if key not in config:
            raise ValueError(f"{path}: missing required key {key!r}")
    return config


# --------------------------------------------------------------------------------------
# grid


def cell_of(latitude: float, longitude: float, resolution: float) -> tuple[float, float]:
    """Round a coordinate onto the request grid.

    Rounded to the resolution's own decimals so the cell is a clean label like (27.7, 85.3)
    rather than 27.700000000000003, which would otherwise create duplicate cache keys for
    the same place.
    """
    decimals = max(0, len(str(resolution).split(".")[-1])) if "." in str(resolution) else 0
    return (
        round(round(latitude / resolution) * resolution, decimals),
        round(round(longitude / resolution) * resolution, decimals),
    )


def cell_dir_name(cell: tuple[float, float]) -> str:
    """A filesystem-safe, sortable directory name for one cell."""
    lat, lon = cell
    return f"lat{lat:+08.3f}_lon{lon:+09.3f}".replace("+", "p").replace("-", "m")


# --------------------------------------------------------------------------------------
# what the photos need


@dataclass
class Need:
    """The days one grid cell needs, and which photos asked for them."""

    cell: tuple[float, float]
    days: set[date] = field(default_factory=set)
    photos: int = 0
    sources: set[str] = field(default_factory=set)


def read_points(
    name: str,
    spec: dict,
    resolution: float,
    pad_days: int,
    bbox: list[float] | None = None,
) -> tuple[dict[tuple[float, float], Need], int, int, int]:
    """Collect the (cell, day) pairs one metadata table asks for.

    Returns the needs, rows read, rows skipped for want of usable coordinates or a
    timestamp, and rows rejected as outside Nepal. A photo with no usable position gets NO
    weather rather than weather from a guessed place - the same rule D53 applied to labels.
    """
    path = Path(spec["path"])
    needs: dict[tuple[float, float], Need] = {}
    rows = skipped = off_map = 0
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows += 1
            lat_text = (row.get("latitude") or "").strip()
            lon_text = (row.get("longitude") or "").strip()
            stamp = (row.get(spec["time_column"]) or "").strip()
            if not lat_text or not lon_text or not stamp:
                skipped += 1
                continue
            try:
                latitude, longitude = float(lat_text), float(lon_text)
                day = datetime.fromisoformat(stamp.replace("Z", "+00:00")).date()
            except ValueError:
                skipped += 1
                continue
            if bbox and not (
                bbox[0] <= longitude <= bbox[2] and bbox[1] <= latitude <= bbox[3]
            ):
                off_map += 1
                continue
            cell = cell_of(latitude, longitude, resolution)
            need = needs.setdefault(cell, Need(cell=cell))
            need.photos += 1
            need.sources.add(name)
            for offset in range(-pad_days, pad_days + 1):
                need.days.add(day + timedelta(days=offset))
    return needs, rows, skipped, off_map


def merge_needs(
    into: dict[tuple[float, float], Need], extra: dict[tuple[float, float], Need]
) -> None:
    for cell, need in extra.items():
        target = into.setdefault(cell, Need(cell=cell))
        target.days |= need.days
        target.photos += need.photos
        target.sources |= need.sources


def to_ranges(days: set[date], merge_gap_days: int) -> list[tuple[date, date]]:
    """Collapse a set of days into as few contiguous request ranges as possible.

    Days separated by no more than merge_gap_days are requested together: a handful of
    surplus hours is far cheaper than an extra round trip.
    """
    ranges: list[tuple[date, date]] = []
    for day in sorted(days):
        if ranges and (day - ranges[-1][1]).days <= merge_gap_days + 1:
            ranges[-1] = (ranges[-1][0], max(ranges[-1][1], day))
        else:
            ranges.append((day, day))
    return ranges


# --------------------------------------------------------------------------------------
# the cache


def read_coverage(cache_dir: Path) -> dict[tuple[float, float], set[date]]:
    """Which days the cache already holds, per cell, from coverage.jsonl."""
    held: dict[tuple[float, float], set[date]] = {}
    index = cache_dir / COVERAGE_INDEX
    if not index.exists():
        return held
    with index.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            cell = (entry["cell_lat"], entry["cell_lon"])
            start = date.fromisoformat(entry["start_date"])
            end = date.fromisoformat(entry["end_date"])
            days = held.setdefault(cell, set())
            for offset in range((end - start).days + 1):
                days.add(start + timedelta(days=offset))
    return held


def next_free_path(cell_dir: Path, start: date, end: date) -> Path:
    """A path that does not exist yet: data/raw/ is append-only, so never overwrite."""
    base = f"{start.isoformat()}_{end.isoformat()}"
    candidate = cell_dir / f"{base}.csv"
    suffix = 2
    while candidate.exists():
        candidate = cell_dir / f"{base}_r{suffix}.csv"
        suffix += 1
    return candidate


# --------------------------------------------------------------------------------------
# the fetch


def fetch_range(
    config: dict, cell: tuple[float, float], start: date, end: date
) -> tuple[list[dict[str, str]], dict]:
    """Fetch one cell over one date range and return its rows plus response metadata."""
    variables = list(config["hourly_variables"])
    request_config = config.get("request", {})
    params = {
        "latitude": cell[0],
        "longitude": cell[1],
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": ",".join(variables),
        # GMT, explicitly. Nepal is UTC+05:45 and the 45 minutes is the project's
        # classic bug (CLAUDE.md); nothing is converted until display time.
        "timezone": "GMT",
    }
    url = f"{config['api_url']}?{urllib.parse.urlencode(params)}"
    timeout = request_config.get("timeout_seconds", 120)
    retries = request_config.get("max_retries", 4)
    backoff = request_config.get("backoff_seconds", 10)

    body: dict | None = None
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                body = json.load(response)
            break
        except urllib.error.HTTPError as error:
            detail = ""
            try:
                detail = json.load(error).get("reason", "")
            except Exception:
                pass
            # 400 means the request itself is wrong: retrying cannot help.
            if error.code == 400:
                raise RuntimeError(f"{cell} {start}..{end}: rejected - {detail}") from error
            if attempt == retries:
                raise RuntimeError(
                    f"{cell} {start}..{end}: HTTP {error.code} after {retries} tries - {detail}"
                ) from error
            wait = backoff * attempt
            print(f"    HTTP {error.code} ({detail or 'no detail'}); retrying in {wait}s")
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
            if attempt == retries:
                raise RuntimeError(f"{cell} {start}..{end}: {error}") from error
            wait = backoff * attempt
            print(f"    {error}; retrying in {wait}s")
            time.sleep(wait)

    if body is None or "hourly" not in body:
        raise RuntimeError(f"{cell} {start}..{end}: unexpected response {body}")

    hourly = body["hourly"]
    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    model = ",".join(config.get("models", [])) or "era5_best_match"
    rows: list[dict[str, str]] = []
    for index, stamp in enumerate(hourly["time"]):
        row = {
            "cell_lat": str(cell[0]),
            "cell_lon": str(cell[1]),
            # The grid point the API actually served, which is not the point we asked
            # for. The matcher turns this into weather_cell_distance_km per photo.
            "grid_lat": str(body.get("latitude", "")),
            "grid_lon": str(body.get("longitude", "")),
            "elevation_m": str(body.get("elevation", "")),
            "time_utc": f"{stamp}:00Z" if len(stamp) == 16 else stamp,
            "model": model,
            "fetched_at_utc": fetched_at,
        }
        for variable in variables:
            value = hourly.get(variable, [None] * len(hourly["time"]))[index]
            row[variable] = "" if value is None else str(value)  # missing stays missing
        rows.append(row)
    meta = {
        "grid_lat": body.get("latitude"),
        "grid_lon": body.get("longitude"),
        "elevation_m": body.get("elevation"),
        "model": model,
        "fetched_at_utc": fetched_at,
        "null_fraction": {
            variable: round(
                sum(1 for v in hourly.get(variable, []) if v is None)
                / max(1, len(hourly["time"])),
                4,
            )
            for variable in variables
        },
    }
    return rows, meta


def write_range(
    cache_dir: Path,
    cell: tuple[float, float],
    start: date,
    end: date,
    rows: list[dict[str, str]],
    meta: dict,
    variables: list[str],
) -> Path:
    """Write one fetched range as a new file and record it in coverage.jsonl."""
    cell_dir = cache_dir / cell_dir_name(cell)
    cell_dir.mkdir(parents=True, exist_ok=True)
    out_path = next_free_path(cell_dir, start, end)
    columns = BASE_COLUMNS + variables + TRAILING_COLUMNS
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    entry = {
        "cell_lat": cell[0],
        "cell_lon": cell[1],
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "path": str(out_path),
        "n_rows": len(rows),
        "variables": variables,
        **{k: v for k, v in meta.items() if k != "null_fraction"},
        "null_fraction": meta["null_fraction"],
    }
    with (cache_dir / COVERAGE_INDEX).open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return out_path


# --------------------------------------------------------------------------------------
# the run


def plan(config: dict, sources: list[str] | None, cache_dir: Path) -> dict:
    """Work out what is needed, what is held, what is pending, and what to fetch."""
    resolution = float(config["grid_resolution_deg"])
    pad_days = int(config.get("pad_days", 1))
    merge_gap = int(config.get("merge_gap_days", 7))
    lag_days = int(config.get("archive_lag_days", 6))
    cutoff = datetime.now(timezone.utc).date() - timedelta(days=lag_days)

    needs: dict[tuple[float, float], Need] = {}
    read_report: list[str] = []
    for name, spec in config["point_sources"].items():
        if sources and name not in sources:
            continue
        path = Path(spec["path"])
        if not path.exists():
            read_report.append(f"  {name}: {path} not present yet - skipped")
            continue
        found, rows, skipped, off_map = read_points(
            name, spec, resolution, pad_days, config.get("nepal_bbox")
        )
        merge_needs(needs, found)
        notes = []
        if skipped:
            notes.append(f"{skipped} without usable coordinates or time")
        if off_map:
            notes.append(f"{off_map} REJECTED as outside Nepal")
        note = f" ({'; '.join(notes)})" if notes else ""
        read_report.append(f"  {name}: {rows} rows, {len(found)} cells{note}")

    held = read_coverage(cache_dir)
    todo: list[tuple[tuple[float, float], date, date]] = []
    pending_days = 0
    needed_days = covered_days = 0
    for cell in sorted(needs):
        need = needs[cell]
        needed_days += len(need.days)
        future = {day for day in need.days if day > cutoff}
        pending_days += len(future)
        missing = need.days - held.get(cell, set()) - future
        covered_days += len(need.days & held.get(cell, set()))
        for start, end in to_ranges(missing, merge_gap):
            todo.append((cell, start, end))
    return {
        "needs": needs,
        "read_report": read_report,
        "todo": todo,
        "cutoff": cutoff,
        "needed_days": needed_days,
        "covered_days": covered_days,
        "pending_days": pending_days,
    }


def run(
    config: dict,
    sources: list[str] | None = None,
    cache_dir: Path = CACHE_DIR,
    dry_run: bool = False,
    limit_requests: int | None = None,
) -> int:
    variables = list(config["hourly_variables"])
    result = plan(config, sources, cache_dir)
    todo = result["todo"]

    print("Weather cache plan (Open-Meteo archive, ERA5/ERA5-Land reanalysis)")
    print(f"  grid: {config['grid_resolution_deg']} deg, pad {config.get('pad_days', 1)} day(s)")
    for line in result["read_report"]:
        print(line)
    print(f"  cells needed:       {len(result['needs'])}")
    print(f"  cell-days needed:   {result['needed_days']}")
    print(f"  already cached:     {result['covered_days']}")
    print(
        f"  pending (ERA5 lag): {result['pending_days']}"
        f"  (nothing after {result['cutoff']} is final yet; re-run later)"
    )
    print(f"  requests to make:   {len(todo)}")
    if dry_run:
        for cell, start, end in todo[:20]:
            print(f"    {cell}  {start} .. {end}  ({(end - start).days + 1} days)")
        if len(todo) > 20:
            print(f"    ... and {len(todo) - 20} more")
        return 0

    if limit_requests is not None:
        todo = todo[:limit_requests]
        print(f"  --limit-requests: doing the first {len(todo)}")

    pause = config.get("request", {}).get("pause_seconds", 1.5)
    written = failed = 0
    rows_total = 0
    for index, (cell, start, end) in enumerate(todo, start=1):
        label = f"[{index}/{len(todo)}] {cell} {start}..{end}"
        try:
            rows, meta = fetch_range(config, cell, start, end)
        except RuntimeError as error:
            print(f"  {label}: FAILED - {error}")
            failed += 1
            continue
        path = write_range(cache_dir, cell, start, end, rows, meta, variables)
        written += 1
        rows_total += len(rows)
        empty = [v for v, fraction in meta["null_fraction"].items() if fraction > 0.5]
        note = f"  WARNING mostly null: {', '.join(empty)}" if empty else ""
        print(f"  {label}: {len(rows)} hours -> {path}{note}")
        if index < len(todo):
            time.sleep(pause)

    print(f"\nWrote {written} range file(s), {rows_total} hourly rows. {failed} failed.")
    print(f"Cache index: {cache_dir / COVERAGE_INDEX}")
    if result["pending_days"]:
        print(
            f"{result['pending_days']} cell-day(s) are newer than the ERA5 cutoff and were "
            "not written - re-run this after the reanalysis catches up."
        )
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument(
        "--source",
        action="append",
        default=None,
        help="limit to one point source (own, mapillary); repeatable",
    )
    parser.add_argument("--dry-run", action="store_true", help="plan only, fetch nothing")
    parser.add_argument(
        "--limit-requests", type=int, default=None, help="trial run: do only the first N"
    )
    args = parser.parse_args()
    config = load_config(args.config)
    return run(
        config,
        sources=args.source,
        cache_dir=args.cache_dir,
        dry_run=args.dry_run,
        limit_requests=args.limit_requests,
    )


if __name__ == "__main__":
    sys.exit(main())
