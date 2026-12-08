"""Fetch Mapillary image METADATA around Nepali air-quality stations.

Implements docs/data_collection.md section 4. **No images are downloaded here**,
and none may be downloaded until the coverage report has been reviewed
(plan 12.2 rule 1).

How it works:
  1. Read the station table, keep stations with coordinates.
  2. Put a 5 km box around each, cut every box into grid cells snapped to a
     global lattice, and de-duplicate: overlapping stations share cells, so no
     patch of ground is ever queried twice.
  3. Query each cell. If the API returns a full page it truncated the results,
     so split the cell into four and retry, down to about 150 m.
  4. Append every finished cell to a JSONL cache, and skip cached cells on the
     next run, so an interrupted fetch resumes instead of restarting.

Outputs:
    data/raw/mapillary/cells.jsonl   append-only cache, one line per cell
    data/interim/mapillary_meta.csv  one row per image

Usage:
    export MAPILLARY_TOKEN=...
    python -m src.ingest.fetch_mapillary --config configs/collect_nepal.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from src.geo import Bbox, box_around, cell_key, cell_width_m, grid_cells, split_cell

# The cache is versioned. v1 (cells.jsonl) was written while the credential was
# the client secret instead of the access token, so every cell in it is recorded
# as empty when the ground is not (log.md D28, D29). data/raw/ is append-only, so
# that file stays exactly as the API answered - it is simply never read again.
CELL_CACHE = Path("data/raw/mapillary/cells-v2.jsonl")
SUPERSEDED_CACHES = [Path("data/raw/mapillary/cells.jsonl")]
META_PATH = Path("data/interim/mapillary_meta.csv")
STATIONS_PATH = Path("data/interim/stations.csv")
DEFAULT_CONFIG = Path("configs/collect_nepal.yaml")

META_COLUMNS = [
    "image_id", "sequence", "captured_at_utc", "latitude", "longitude",
    "geometry_source", "is_pano", "compass_angle", "make", "model", "width", "height",
]


# --------------------------------------------------------------------------
# Pure helpers
# --------------------------------------------------------------------------

def search_cells(stations: list[dict[str, str]], radius_km: float, step_deg: float) -> list[Bbox]:
    """Every distinct grid cell within `radius_km` of any station (plan 4).

    De-duplication replaces the plan's "merge overlapping squares": because
    grid_cells snaps to a global lattice, two stations 1 km apart generate the
    *same* cell objects where they overlap, so a set is enough. Simpler than
    polygon merging and exactly as effective at not querying ground twice.
    """
    seen: dict[str, Bbox] = {}
    for station in stations:
        try:
            latitude = float(station["latitude"])
            longitude = float(station["longitude"])
        except (KeyError, ValueError):
            continue                     # a station with no position cannot be searched
        for cell in grid_cells(box_around(latitude, longitude, radius_km), step_deg):
            seen.setdefault(cell_key(cell), cell)
    return [seen[key] for key in sorted(seen)]


def captured_at_to_utc(captured_at: int | str) -> str:
    """Mapillary's captured_at is UTC milliseconds since the epoch (plan 4)."""
    ms = int(captured_at)
    moment = datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def image_row(image: dict) -> dict[str, str] | None:
    """Flatten one API image object into a CSV row.

    `computed_geometry` is Mapillary's refined position and is preferred;
    `geometry` is the raw one and is the fallback (plan 4). Which was used is
    recorded, because the raw position can be tens of metres out and distance
    to the station decides the label.
    """
    geometry = image.get("computed_geometry") or {}
    source = "computed"
    if not geometry.get("coordinates"):
        geometry = image.get("geometry") or {}
        source = "raw"
    coordinates = geometry.get("coordinates") or []
    if len(coordinates) != 2 or not image.get("captured_at") or not image.get("id"):
        return None                      # no position or no time: unusable, drop it
    longitude, latitude = coordinates    # GeoJSON is (lon, lat), not (lat, lon)
    return {
        "image_id": str(image["id"]),
        "sequence": str(image.get("sequence") or ""),
        "captured_at_utc": captured_at_to_utc(image["captured_at"]),
        "latitude": f"{float(latitude):.6f}",
        "longitude": f"{float(longitude):.6f}",
        "geometry_source": source,
        "is_pano": "true" if image.get("is_pano") else "false",
        "compass_angle": ("" if image.get("computed_compass_angle") is None
                          else f"{float(image['computed_compass_angle']):.1f}"),
        "make": str(image.get("make") or ""),
        "model": str(image.get("model") or ""),
        "width": str(image.get("width") or ""),
        "height": str(image.get("height") or ""),
    }


def load_cache(path: Path) -> tuple[set[str], list[dict[str, str]]]:
    """Return (keys of finished cells, image rows) from the JSONL cache."""
    done: set[str] = set()
    rows: list[dict[str, str]] = []
    if not path.exists():
        return done, rows
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue                 # a half-written final line from a killed run
            done.add(record["cell"])
            rows.extend(record.get("images", []))
    return done, rows


def dedupe_images(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """One row per image_id. Cells overlap at their edges, so repeats happen."""
    seen: dict[str, dict[str, str]] = {}
    for row in rows:
        seen.setdefault(row["image_id"], row)
    return [seen[key] for key in sorted(seen)]


# --------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------

def _token() -> str:
    token = os.environ.get("MAPILLARY_TOKEN", "").strip()
    if not token:
        raise SystemExit(
            "MAPILLARY_TOKEN is not set. Put it in .env and export it; it is never "
            "written to a file by this script."
        )
    return token


def fetch_cell(cell: Bbox, config: dict, attempts: int = 5) -> list[dict]:
    """Query one bbox and return the raw image objects."""
    import requests

    settings = config["mapillary"]
    params = {
        "fields": ",".join(settings["fields"]),
        "bbox": ",".join(f"{v:.6f}" for v in cell),
        "limit": settings["page_limit"],
    }
    start, end = config["dates"]["start"], config["dates"]["end"]
    if start:
        params["start_captured_at"] = f"{start}T00:00:00Z"
    if end:
        params["end_captured_at"] = f"{end}T23:59:59Z"

    for attempt in range(attempts):
        response = requests.get(
            f"{settings['graph_base']}/images",
            params=params,
            headers={"Authorization": f"OAuth {_token()}"},
            timeout=120,
        )
        if response.status_code == 429 or response.status_code >= 500:
            wait = 2 ** attempt
            print(f"      HTTP {response.status_code}, retrying in {wait}s")
            time.sleep(wait)
            continue
        response.raise_for_status()
        return response.json().get("data", [])
    raise RuntimeError(f"giving up on cell {cell_key(cell)} after {attempts} attempts")


def fetch_recursive(cell: Bbox, config: dict, depth: int = 0) -> list[dict]:
    """Fetch a cell, splitting it into four if the API truncated the results."""
    settings = config["mapillary"]
    images = fetch_cell(cell, config)
    if len(images) < settings["page_limit"]:
        return images
    width = cell_width_m(cell)
    if width <= settings["min_cell_m"]:
        print(f"      WARNING: cell still full at {width:.0f} m "
              f"({cell_key(cell)}); some images are missing")
        return images
    print(f"      full page at {width:.0f} m, splitting into 4")
    out: list[dict] = []
    for quarter in split_cell(cell):
        out.extend(fetch_recursive(quarter, config, depth + 1))
    return out


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

def check_token(config: dict) -> int:
    """Report whether the token works, WITHOUT printing any part of its value.

    Mapillary's dashboard shows a client id, a client secret and a client token,
    and all three are "MLY|" strings. Sending the secret makes tile requests
    succeed while the Graph API returns HTTP 200 with an empty list - which is
    indistinguishable from "this area has no photos" unless you test an area that
    definitely does.
    """
    import requests

    token = _token()
    parts = token.split("|")
    print("token shape (no value shown):")
    print(f"  starts with 'MLY|' : {token.startswith('MLY|')}")
    print(f"  pipe-separated parts: {len(parts)}")
    print(f"  part lengths        : {[len(part) for part in parts]}")
    print()

    headers = {"Authorization": f"OAuth {token}"}
    base = config["mapillary"]["graph_base"]

    # A small bbox over central Berlin, which has dense Mapillary coverage.
    # If this returns 0, the problem is the credential, not the area.
    dense = "13.3700,52.5000,13.3800,52.5100"
    graph = requests.get(f"{base}/images",
                         params={"fields": "id", "bbox": dense, "limit": 5},
                         headers=headers, timeout=60)
    count = len(graph.json().get("data", [])) if graph.status_code == 200 else None
    print(f"Graph API /images over dense Berlin bbox: HTTP {graph.status_code}, "
          f"images {count}")
    if graph.status_code != 200:
        print(f"  body {graph.text[:200]}")

    # Tiles use the same credential. The secret authorises tiles but not Graph
    # search, so "tiles OK + graph empty" identifies the wrong value.
    tiles = requests.get(
        "https://tiles.mapillary.com/maps/vtp/mly1_public/2/14/12048/6260",
        params={"access_token": token}, timeout=60)
    print(f"Tiles API: HTTP {tiles.status_code}, {len(tiles.content)} bytes")
    print()

    if count == 0 and tiles.status_code == 200:
        print("DIAGNOSIS: tiles authorise but Graph search returns nothing over an area")
        print("that definitely has imagery. That is the signature of the CLIENT SECRET")
        print("(or client id) being used in place of the CLIENT TOKEN.")
        print("Fix: Mapillary dashboard -> your application -> copy the *client token*")
        print("into MAPILLARY_TOKEN in .env.")
    elif count and count > 0:
        print("DIAGNOSIS: the credential works. An empty result for a Nepali cell is")
        print("then a real finding about coverage, not a bug.")
    else:
        print("DIAGNOSIS: inconclusive - see the status codes above.")
    return 0


def probe(config: dict, bbox_text: str) -> int:
    """Try one bbox several ways and report what comes back.

    Exists because a request that returns an empty list looks exactly like an
    area with no photos. This separates the two: if "no date filter" returns
    images and "ISO dates" does not, the date parameters are the problem, not
    Nepal.
    """
    import requests

    settings = config["mapillary"]
    bbox = ",".join(part.strip() for part in bbox_text.split(","))
    headers = {"Authorization": f"OAuth {_token()}"}
    base = {"fields": ",".join(settings["fields"]), "bbox": bbox, "limit": 10}
    start, end = config["dates"]["start"], config["dates"]["end"]
    end_or_now = end or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    epoch_ms = int(datetime.fromisoformat(start).replace(tzinfo=timezone.utc).timestamp() * 1000)
    end_ms = int(datetime.fromisoformat(end_or_now).replace(tzinfo=timezone.utc).timestamp() * 1000)

    variants = {
        "no date filter": {},
        "ISO with Z (what the fetcher sends)": {
            "start_captured_at": f"{start}T00:00:00Z",
            "end_captured_at": f"{end_or_now}T23:59:59Z",
        },
        "ISO date only": {"start_captured_at": start, "end_captured_at": end_or_now},
        "epoch milliseconds": {"start_captured_at": str(epoch_ms),
                               "end_captured_at": str(end_ms)},
        "minimal fields only": {"fields": "id,captured_at"},
    }
    print(f"probing bbox {bbox}\n")
    for label, extra in variants.items():
        params = {**base, **extra}
        response = requests.get(f"{settings['graph_base']}/images", params=params,
                                headers=headers, timeout=60)
        shown = {k: v for k, v in params.items() if k != "fields"}
        print(f"  {label}")
        print(f"    params {shown}")
        print(f"    HTTP {response.status_code}")
        if response.status_code != 200:
            print(f"    body {response.text[:300]}")
            continue
        payload = response.json()
        data = payload.get("data", [])
        print(f"    keys {list(payload)}  images {len(data)}")
        if data:
            first = data[0]
            print(f"    first id={first.get('id')} captured_at={first.get('captured_at')} "
                  f"seq={str(first.get('sequence'))[:12]}")
        print()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--stations", type=Path, default=STATIONS_PATH)
    parser.add_argument("--cache", type=Path, default=CELL_CACHE)
    parser.add_argument("--out", type=Path, default=META_PATH)
    parser.add_argument("--limit-cells", type=int, default=0,
                        help="fetch only this many cells, spread evenly over the whole "
                             "search area (for a trial run)")
    parser.add_argument("--check-token", action="store_true",
                        help="test the credential against an area known to have "
                             "imagery; prints no part of the token itself")
    parser.add_argument("--probe", metavar="MINLON,MINLAT,MAXLON,MAXLAT",
                        help="diagnose one bbox several ways and exit")
    parser.add_argument("--city", action="append", default=[],
                        help="only search around stations in this city (repeatable). "
                             "Cities come from data/interim/stations.csv.")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.check_token:
        return check_token(config)
    if args.probe:
        return probe(config, args.probe)
    if not args.stations.exists():
        raise SystemExit(f"{args.stations} not found - run src.label.fetch_aq first")
    with args.stations.open(newline="", encoding="utf-8") as f:
        stations = list(csv.DictReader(f))

    if args.city:
        wanted = {c.strip().lower() for c in args.city}
        stations = [s for s in stations if (s.get("city") or "").lower() in wanted]
        print(f"  limited to {len(stations)} stations in {', '.join(sorted(wanted))}")
        if not stations:
            raise SystemExit("no station matched those cities - check stations.csv")

    for superseded in SUPERSEDED_CACHES:
        if superseded.exists() and superseded != args.cache:
            stale, _ = load_cache(superseded)
            print(f"  ignoring {superseded} ({len(stale)} cells): written with a "
                  f"credential that returned empty results for every bbox (log.md D28)")

    cells = search_cells(stations, config["stations"]["radius_km"],
                         config["mapillary"]["grid_step_deg"])
    done, cached_rows = load_cache(args.cache)
    todo = [cell for cell in cells if cell_key(cell) not in done]
    print(f"{len(stations)} stations -> {len(cells)} grid cells "
          f"({len(done)} already cached, {len(todo)} to fetch)")
    if args.limit_cells and args.limit_cells < len(todo):
        # Spread the sample over the whole area. Taking the first N would take them
        # in sorted order, which means the far west - the emptiest part of Nepal -
        # and a trial that samples only the emptiest corner tells you nothing.
        step = len(todo) / args.limit_cells
        todo = [todo[int(i * step)] for i in range(args.limit_cells)]
        print(f"  trial run: {len(todo)} cells, spread across the search area")

    args.cache.parent.mkdir(parents=True, exist_ok=True)
    new_rows: list[dict[str, str]] = []
    with args.cache.open("a", encoding="utf-8") as cache:   # append only: never rewritten
        for n, cell in enumerate(todo, start=1):
            images = fetch_recursive(cell, config)
            rows = [row for row in (image_row(image) for image in images) if row]
            cache.write(json.dumps({"cell": cell_key(cell), "images": rows}) + "\n")
            cache.flush()
            new_rows.extend(rows)
            print(f"  [{n}/{len(todo)}] {cell_key(cell)}  {len(rows)} images")

    rows = dedupe_images(cached_rows + new_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=META_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    sequences = {row["sequence"] for row in rows if row["sequence"]}
    panos = sum(1 for row in rows if row["is_pano"] == "true")
    print(f"\nWrote {args.out}: {len(rows)} images, {len(sequences)} sequences, "
          f"{panos} panoramas")
    if rows:
        times = sorted(row["captured_at_utc"] for row in rows)
        print(f"  captured between {times[0]} and {times[-1]}")
    print("\nNO images downloaded. Next: python -m src.ingest.coverage")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
