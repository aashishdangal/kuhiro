"""Fetch Wikimedia Commons metadata for geotagged photos near Kathmandu Valley stations.

Metadata only; images are fetched later by `src.ingest.download_web_photos`, after the
report has been read (the same rule as plan 12.2 for Mapillary).

Two raw caches, both append-only JSON lines under `data/raw/web_photos/commons/`:
  search.jsonl  one line per geosearch tile (or category), with every hit as received
  files.jsonl   one line per file: the API's page object (imageinfo + EXIF + categories)
Both are resumable: a tile or file already present is skipped, and nothing in them is
ever rewritten. A re-run only appends what is missing.

Tiling: Commons' geosearch returns at most 500 files per query, and central Kathmandu
fills that at a 5 km radius. The area is covered by a grid of circles whose spacing is
radius * sqrt(2), which leaves no gaps; a circle that comes back full is split into four
children of half the radius, down to `min_radius_m`. A still-full smallest circle is
recorded as truncated, and the report says how many there were.

Usage:
    python -m src.ingest.fetch_commons --config configs/collect_web_winter.yaml
    python -m src.ingest.fetch_commons --config configs/collect_web_winter.yaml --limit-tiles 5
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import requests
import yaml

from src.geo import haversine_km, km_to_deg_lat, km_to_deg_lon

SQRT2 = math.sqrt(2.0)


# --- geometry ---------------------------------------------------------------------


def load_centres(tables: list[str], bbox: list[float]) -> list[tuple[str, float, float]]:
    """Return (station_id, lat, lon) for every OFFICIAL station inside the valley bbox."""
    west, south, east, north = bbox
    centres: list[tuple[str, float, float]] = []
    for table in tables:
        path = Path(table)
        if not path.exists():
            continue
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if (row.get("station_type") or "").strip() != "official":
                    continue
                try:
                    lat, lon = float(row["latitude"]), float(row["longitude"])
                except (KeyError, TypeError, ValueError):
                    continue
                if west <= lon <= east and south <= lat <= north:
                    centres.append((row["station_id"], lat, lon))
    return centres


def grid_points(
    centres: list[tuple[str, float, float]], area_km: float, radius_m: float
) -> list[tuple[float, float]]:
    """Grid of circle centres, spacing radius*sqrt(2), covering every station's area.

    A point is kept only if its circle can touch some station's `area_km` circle.
    """
    if not centres:
        return []
    radius_km = radius_m / 1000.0
    spacing_km = radius_km * SQRT2
    lats = [c[1] for c in centres]
    lons = [c[2] for c in centres]
    mid_lat = sum(lats) / len(lats)
    pad = area_km + radius_km
    south = min(lats) - km_to_deg_lat(pad)
    north = max(lats) + km_to_deg_lat(pad)
    west = min(lons) - km_to_deg_lon(pad, mid_lat)
    east = max(lons) + km_to_deg_lon(pad, mid_lat)
    d_lat = km_to_deg_lat(spacing_km)
    d_lon = km_to_deg_lon(spacing_km, mid_lat)

    points: list[tuple[float, float]] = []
    lat = south
    while lat <= north:
        lon = west
        while lon <= east:
            if any(haversine_km(lat, lon, c[1], c[2]) <= area_km + radius_km for c in centres):
                points.append((round(lat, 6), round(lon, 6)))
            lon += d_lon
        lat += d_lat
    return points


def child_points(lat: float, lon: float, radius_m: float) -> list[tuple[float, float, float]]:
    """Split one circle into four of half the radius that still cover its square.

    The parent covers a square of side radius*sqrt(2) around itself (that is what the grid
    spacing guarantees). Its four quarter-squares have side radius*sqrt(2)/2, and a circle
    of radius/2 centred on each quarter covers it exactly.
    """
    child_radius = radius_m / 2.0
    offset_km = (radius_m / 1000.0) * SQRT2 / 4.0
    d_lat = km_to_deg_lat(offset_km)
    d_lon = km_to_deg_lon(offset_km, lat)
    return [
        (round(lat + s_lat * d_lat, 6), round(lon + s_lon * d_lon, 6), child_radius)
        for s_lat in (-1, 1) for s_lon in (-1, 1)
    ]


def tile_key(lat: float, lon: float, radius_m: float) -> str:
    return f"geo:{lat:.6f},{lon:.6f},r{radius_m:g}"


# --- the API client ---------------------------------------------------------------


class CommonsClient:
    """A polite Commons API client: one request per `min_interval_s`, honours 429."""

    def __init__(self, settings: dict, session: requests.Session | None = None) -> None:
        self.api = settings["api"]
        self.interval = float(settings.get("min_interval_s", 1.0))
        self.retries = int(settings.get("max_retries", 6))
        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = settings["user_agent"]
        self._last = 0.0

    def call(self, params: dict, post: bool = False) -> dict:
        params = {**params, "format": "json", "formatversion": 2}
        for attempt in range(self.retries):
            wait = self.interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                if post:
                    response = self.session.post(self.api, data=params, timeout=90)
                else:
                    response = self.session.get(self.api, params=params, timeout=90)
            except requests.RequestException:
                time.sleep(5 * (attempt + 1))
                continue
            if response.status_code == 200 and response.text.lstrip().startswith("{"):
                body = response.json()
                if "error" in body:
                    raise RuntimeError(f"Commons API error: {body['error']}")
                return body
            retry_after = response.headers.get("retry-after")
            delay = float(retry_after) if retry_after and retry_after.isdigit() else 5 * (attempt + 1)
            time.sleep(min(delay, 120))
        raise RuntimeError(f"Commons API kept failing for {params.get('list') or params.get('prop')}")

    def geosearch(self, lat: float, lon: float, radius_m: float, limit: int) -> list[dict]:
        body = self.call({
            "action": "query", "list": "geosearch", "gscoord": f"{lat}|{lon}",
            "gsradius": int(round(radius_m)), "gslimit": limit, "gsnamespace": 6,
        })
        return body.get("query", {}).get("geosearch", [])

    def category_members(self, category: str) -> list[dict]:
        members: list[dict] = []
        params = {"action": "query", "list": "categorymembers", "cmtitle": category,
                  "cmtype": "file", "cmlimit": 500}
        while True:
            body = self.call(params)
            members += body.get("query", {}).get("categorymembers", [])
            cont = body.get("continue")
            if not cont:
                return members
            params = {**params, **cont}

    def imageinfo(self, pageids: list[int], thumb_width: int) -> list[dict]:
        body = self.call({
            "action": "query", "pageids": "|".join(str(p) for p in pageids),
            "prop": "imageinfo|categories|coordinates", "cllimit": "max", "coprop": "type|dim",
            "colimit": "max", "coprimary": "all",
            "iiprop": "url|size|mime|timestamp|user|extmetadata|metadata",
            "iiurlwidth": thumb_width,
        }, post=True)
        return body.get("query", {}).get("pages", [])


# --- caches -----------------------------------------------------------------------


def read_jsonl(path: Path) -> Iterator[dict]:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def append_jsonl(path: Path, record: dict) -> None:
    """Append one record. Never rewrites existing lines (data/raw is append-only)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --- the run ----------------------------------------------------------------------


def sweep(
    client: CommonsClient, settings: dict, centres: list[tuple[str, float, float]],
    area_km: float, search_path: Path, limit_tiles: int | None = None,
) -> dict[str, int]:
    """Run the adaptive geosearch over the area; return counts for the log line."""
    done = {r["key"]: r.get("full", False) for r in read_jsonl(search_path)}
    limit = int(settings.get("geosearch_limit", 500))
    min_radius = float(settings.get("min_radius_m", 125))
    queue = [(lat, lon, float(settings["initial_radius_m"]))
             for lat, lon in grid_points(centres, area_km, settings["initial_radius_m"])]
    stats = {"queried": 0, "skipped": 0, "split": 0, "truncated": 0}
    while queue:
        lat, lon, radius = queue.pop(0)
        key = tile_key(lat, lon, radius)
        if key in done:
            # A cached full tile still needs its children visited (resume mid-split).
            stats["skipped"] += 1
            if done[key] and radius / 2 >= min_radius:
                queue += child_points(lat, lon, radius)
            continue
        if limit_tiles is not None and stats["queried"] >= limit_tiles:
            break
        hits = client.geosearch(lat, lon, radius, limit)
        full = len(hits) >= limit
        truncated = full and radius / 2 < min_radius
        append_jsonl(search_path, {
            "key": key, "kind": "geosearch", "lat": lat, "lon": lon, "radius_m": radius,
            "n": len(hits), "full": full, "truncated": truncated,
            "fetched_at_utc": now_utc(), "hits": hits,
        })
        done[key] = full
        stats["queried"] += 1
        if full and not truncated:
            stats["split"] += 1
            queue += child_points(lat, lon, radius)
        elif truncated:
            stats["truncated"] += 1
    return stats


def fetch_categories(client: CommonsClient, settings: dict, search_path: Path) -> int:
    done = {r["key"] for r in read_jsonl(search_path)}
    n = 0
    for category in settings.get("categories") or []:
        key = f"cat:{category}"
        if key in done:
            continue
        members = client.category_members(category)
        append_jsonl(search_path, {"key": key, "kind": "category", "category": category,
                                   "n": len(members), "fetched_at_utc": now_utc(),
                                   "hits": members})
        n += 1
    return n


def wanted_pageids(
    search_path: Path, centres: list[tuple[str, float, float]], area_km: float, margin_km: float = 1.0
) -> dict[int, set[str]]:
    """{pageid: found_by} for every hit near a station, plus every category member.

    Geosearch hits outside every station's circle (+ a margin, because EXIF GPS can differ
    from the page coordinate) are not worth an imageinfo call.
    """
    wanted: dict[int, set[str]] = {}
    for record in read_jsonl(search_path):
        for hit in record["hits"]:
            if record["kind"] == "geosearch":
                near = any(haversine_km(hit["lat"], hit["lon"], c[1], c[2]) <= area_km + margin_km
                           for c in centres)
                if not near:
                    continue
                wanted.setdefault(int(hit["pageid"]), set()).add("geosearch")
            else:
                wanted.setdefault(int(hit["pageid"]), set()).add("category")
    return wanted


def fetch_files(
    client: CommonsClient, settings: dict, wanted: dict[int, set[str]], files_path: Path
) -> int:
    have = {int(r["pageid"]) for r in read_jsonl(files_path)}
    todo = sorted(p for p in wanted if p not in have)
    batch = int(settings.get("imageinfo_batch", 25))
    width = int(settings.get("thumb_width", 1024))
    written = 0
    for start in range(0, len(todo), batch):
        chunk = todo[start:start + batch]
        for page in client.imageinfo(chunk, width):
            if "pageid" not in page:
                continue
            append_jsonl(files_path, {
                "pageid": page["pageid"], "found_by": sorted(wanted.get(page["pageid"], [])),
                "fetched_at_utc": now_utc(), "page": page,
            })
            written += 1
        if (start // batch) % 20 == 0:
            print(f"  imageinfo {min(start + batch, len(todo))}/{len(todo)}", flush=True)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/collect_web_winter.yaml")
    parser.add_argument("--limit-tiles", type=int, default=None,
                        help="query at most this many new tiles (trial run)")
    parser.add_argument("--skip-files", action="store_true", help="geosearch only")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    settings = config["commons"]
    raw_dir = Path(config["output"]["raw_dir"])
    search_path, files_path = raw_dir / "search.jsonl", raw_dir / "files.jsonl"
    area_km = float(config["search"]["radius_km"])
    centres = load_centres(config["search"]["station_tables"],
                           config["search"]["kathmandu_valley_bbox"])
    print(f"{len(centres)} official stations as search centres: "
          + ", ".join(c[0] for c in centres))

    client = CommonsClient(settings)
    stats = sweep(client, settings, centres, area_km, search_path, args.limit_tiles)
    print(f"geosearch: {stats}")
    print(f"categories fetched: {fetch_categories(client, settings, search_path)}")
    if args.skip_files:
        return 0
    wanted = wanted_pageids(search_path, centres, area_km)
    print(f"{len(wanted)} files near a station or in a category")
    print(f"imageinfo written: {fetch_files(client, settings, wanted, files_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
