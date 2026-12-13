"""Download Mapillary images for the labelled candidates (plan 8, D72).

    export MAPILLARY_TOKEN=...
    python -m src.ingest.download_mapillary --limit 50          # trial
    python -m src.ingest.download_mapillary                     # tiers A-L, resumable
    python -m src.ingest.download_mapillary --include-daily     # also tier W (D71 ablation)

Rules it enforces:
* Reads data/processed/coverage_candidates.csv: only photos that survived the plan 7.1/7.2
  exclusions and thinning are downloaded.
* Highest PM2.5 first, so an interrupted run still holds the scarce bad-air frames (D72).
* 1024 px only (plan 12.2 rule 2). Thumbnail URLs expire, so a fresh `thumb_1024_url` is
  requested from graph.mapillary.com/{id} right before each download (plan 8).
* data/raw is append-only: a file that exists is skipped, new files are opened 'xb'. A broken
  image is never written at all (it is checked in memory first) and is recorded in
  rejected.jsonl, so nothing ever has to be deleted (plan 12.2 rule 4).
* Storage: checked before every batch; warn above 16 GB, stop at 18 GB (plan 12.2 rule 7).
* Licence: Mapillary imagery is CC-BY-SA 4.0; one ATTRIBUTION.jsonl line per image.
* The token comes from the environment only and is never printed or written.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

from src.ingest.download_web_photos import CEILING_BYTES, GB, WARN_BYTES, data_size
from src.ingest.fetch_commons import append_jsonl, now_utc
from src.ingest.fetch_mapillary import _token

CANDIDATES = Path("data/processed/coverage_candidates.csv")
IMAGES_DIR = Path("data/raw/photos/mapillary")
SUB_DAILY = ["A", "B", "C", "L"]
LICENCE = "CC-BY-SA 4.0 (Mapillary)"
MIN_EDGE = 256          # a 1024 px thumbnail smaller than this is broken
_lock = threading.Lock()


def image_path(images_dir: Path, sequence: str, image_id: str) -> Path:
    return images_dir / sequence / f"{image_id}.jpg"


def plan(candidates: pd.DataFrame, tiers: list[str], city: str | None, images_dir: Path,
         limit: int | None) -> pd.DataFrame:
    """The images still to fetch, highest PM2.5 first, ties kept together by label group."""
    todo = candidates[candidates.label_tier.isin(tiers)].copy()
    if city:
        todo = todo[todo.city == city]
    todo["pm"] = pd.to_numeric(todo.pm25, errors="coerce")
    todo = todo.sort_values(["pm", "label_group", "image_id"], ascending=[False, True, True])
    have = todo.apply(lambda r: image_path(images_dir, r.sequence, r.image_id).exists(), axis=1)
    todo = todo[~have] if len(todo) else todo
    return todo.head(limit) if limit else todo


def check_image(content: bytes) -> str:
    """'' if the bytes are a readable image of a sensible size, else the reason."""
    from PIL import Image
    try:
        with Image.open(io.BytesIO(content)) as im:
            im.verify()
        with Image.open(io.BytesIO(content)) as im:
            if max(im.size) < MIN_EDGE:
                return f"too small ({im.size[0]}x{im.size[1]})"
    except Exception as error:  # noqa: BLE001 - any decoder failure means broken
        return f"unreadable ({type(error).__name__})"
    return ""


def get(session, url: str, attempts: int = 5, **kwargs):
    for attempt in range(attempts):
        try:
            response = session.get(url, timeout=60, **kwargs)
        except Exception:  # noqa: BLE001 - network errors are retried
            response = None
        if response is not None and response.status_code < 500 and response.status_code != 429:
            return response
        time.sleep(2 ** attempt)
    return response


def fetch_one(session, graph_base: str, row, images_dir: Path) -> str:
    """Download one image. Returns 'ok', 'exists' or 'rejected: <why>'."""
    path = image_path(images_dir, row.sequence, row.image_id)
    if path.exists():
        return "exists"
    meta = get(session, f"{graph_base}/{row.image_id}", params={"fields": "thumb_1024_url"},
               headers={"Authorization": f"OAuth {_token()}"})
    url = meta.json().get("thumb_1024_url") if meta is not None and meta.status_code == 200 else None
    why = "no thumb_1024_url" if not url else ""
    if url:
        image = get(session, url)
        if image is None or image.status_code != 200:
            why = f"thumbnail HTTP {getattr(image, 'status_code', 'error')}"
        else:
            why = check_image(image.content)
    if why:
        with _lock:
            append_jsonl(images_dir / "rejected.jsonl", {
                "image_id": row.image_id, "sequence": row.sequence, "reason": why,
                "at_utc": now_utc()})
        return f"rejected: {why.split(' (')[0]}"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as f:  # data/raw is append-only
            f.write(image.content)
    except FileExistsError:
        return "exists"
    with _lock:
        append_jsonl(images_dir / "ATTRIBUTION.jsonl", {
            "image_id": row.image_id, "sequence": row.sequence, "file": path.as_posix(),
            "page_url": f"https://www.mapillary.com/app/?pKey={row.image_id}",
            "licence": LICENCE, "sha256": hashlib.sha256(image.content).hexdigest(),
            "downloaded_at_utc": now_utc()})
    return "ok"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/collect_nepal.yaml")
    parser.add_argument("--include-daily", action="store_true", help="also tier W (D71)")
    parser.add_argument("--city", help="only this city, e.g. kathmandu_valley")
    parser.add_argument("--limit", type=int, help="at most this many images")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--batch", type=int, default=200, help="storage re-check interval")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    import requests
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    graph_base = config["mapillary"]["graph_base"]
    tiers = SUB_DAILY + (["W"] if args.include_daily else [])
    candidates = pd.read_csv(CANDIDATES, dtype=str)
    todo = plan(candidates, tiers, args.city, IMAGES_DIR, args.limit)
    print(f"{len(todo):,} images to fetch (tiers {''.join(tiers)}, "
          f"{todo.label_group.nunique():,} label groups, "
          f"{int((todo.pm >= 100).sum()):,} at >= 100 ug/m3)")
    if args.dry_run or todo.empty:
        return 0
    _token()  # fail before starting if the token is missing

    counts: dict[str, int] = {}
    session = requests.Session()
    session.headers["User-Agent"] = "kuhiro-air-quality-research/0.1 (non-commercial academic research)"
    rows = list(todo.itertuples(index=False))
    started = time.time()
    for start in range(0, len(rows), args.batch):
        size = data_size()
        if size >= CEILING_BYTES:
            print(f"STOP: data/ is {size / GB:.1f} GB, at the 18 GB ceiling (plan 12). Nothing more fetched.")
            break
        if size >= WARN_BYTES:
            print(f"WARNING: data/ is {size / GB:.1f} GB, above the 16 GB warning line")
        batch = rows[start:start + args.batch]
        with ThreadPoolExecutor(args.workers) as pool:
            for result in pool.map(lambda r: fetch_one(session, graph_base, r, IMAGES_DIR), batch):
                counts[result] = counts.get(result, 0) + 1
        done = start + len(batch)
        rate = done / max(time.time() - started, 1)
        print(f"  {done:,}/{len(rows):,}  {counts}  ~{(len(rows) - done) / rate / 60:.0f} min left",
              flush=True)
    print(f"done: {counts}; data/ is {data_size() / GB:.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
