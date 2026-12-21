"""Download NASA FIRMS active-fire detections around Nepal for the photo dates (D106).

Why: two thirds of our bad-air groups fall in fire seasons (March-April, November) and there the
model under-predicts by ~40 ug/m3 on average (D105 follow-up). Weather cannot see smoke; FIRMS can.

What it fetches:
* The FIRMS area API, one request per <= 5 days (the API maximum), over one bounding box that
  covers Nepal plus the upwind Indo-Gangetic plain (configs/fires.yaml).
* Only the dates needed: every day that holds a photo, plus `lookback_days` before it (features
  use past fires only), merged into ranges and cut into 5-day requests.
* Source per request: the standard-processing archive (`*_SP`) where it covers the dates, else
  near-real-time (`*_NRT`), read from the API's own data-availability table.

Rules it keeps:
* data/raw is append-only: each request is saved as received, as its own CSV (an empty result is
  saved too, so it is never fetched again), and indexed in coverage.jsonl. Re-running fetches only
  what is missing.
* The MAP_KEY comes from the environment (FIRMS_MAP_KEY) only. It is part of every URL, so URLs
  are never printed and any error text has the key masked.

Run (the key is loaded from the environment by the user, never read from a file by this code):
    python -m src.label.fetch_fires --config configs/fires.yaml --dry-run
    python -m src.label.fetch_fires --config configs/fires.yaml
"""
from __future__ import annotations

import argparse
import io
import json
import os
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import yaml

API = "https://firms.modaps.eosdis.nasa.gov/api"
MAX_DAYS = 5                      # FIRMS area API: DAY_RANGE 1..5


def needed_days(photo_days: list[date], lookback_days: int) -> list[date]:
    """Every photo day plus the `lookback_days` before it, sorted, unique."""
    out = set()
    for d in photo_days:
        for k in range(lookback_days + 1):
            out.add(d - timedelta(days=k))
    return sorted(out)


def chunks(days: list[date], max_days: int = MAX_DAYS) -> list[tuple[date, int]]:
    """Cut sorted days into (start, n_days) requests of at most `max_days` consecutive days.

    A request covers start .. start + n - 1, so a gap in the days starts a new request rather
    than fetching days nobody needs.
    """
    out: list[tuple[date, int]] = []
    for d in days:
        if out:
            start, n = out[-1]
            if d == start + timedelta(days=n) and n < max_days:
                out[-1] = (start, n + 1)
                continue
            if d < start + timedelta(days=n):
                continue                                   # already covered
        out.append((d, 1))
    return out


def mask(text: str, key: str) -> str:
    return text.replace(key, "***") if key else text


def get(session, url: str, key: str, attempts: int = 4, backoff: float = 10.0) -> str:
    for i in range(attempts):
        try:
            r = session.get(url, timeout=120)
            if r.status_code == 200:
                return r.text
            msg = f"HTTP {r.status_code}: {mask(r.text[:200], key)}"
        except Exception as e:                             # noqa: BLE001 - masked and retried
            msg = mask(f"{type(e).__name__}: {e}", key)
        print(f"    attempt {i + 1} failed ({msg}); retrying")
        time.sleep(backoff * (i + 1))
    raise SystemExit("FIRMS request kept failing; nothing more fetched. Re-run to resume.")


def availability(session, key: str, sensor: str) -> dict[str, tuple[date, date]]:
    """{source: (min_date, max_date)} from the API's own availability table."""
    text = get(session, f"{API}/data_availability/csv/{key}/{sensor}", key)
    df = pd.read_csv(io.StringIO(text))
    cols = {c.lower(): c for c in df.columns}
    src, lo, hi = cols.get("data_id"), cols.get("min_date"), cols.get("max_date")
    if not (src and lo and hi):
        raise SystemExit(f"unexpected availability columns: {list(df.columns)}")
    return {r[src]: (date.fromisoformat(str(r[lo])[:10]), date.fromisoformat(str(r[hi])[:10]))
            for _, r in df.iterrows()}


def pick_source(start: date, n: int, sensor: str, avail: dict[str, tuple[date, date]]) -> str | None:
    """Standard processing if it covers the whole request, else NRT if that does, else None."""
    end = start + timedelta(days=n - 1)
    for kind in ("SP", "NRT"):
        name = f"{sensor}_{kind}"
        if name in avail and avail[name][0] <= start and end <= avail[name][1]:
            return name
    return None


def load_index(index: Path) -> set[tuple[str, str, int]]:
    done = set()
    if index.exists():
        for line in index.read_text(encoding="utf-8").splitlines():
            if line.strip():
                e = json.loads(line)
                done.add((e["sensor"], e["start"], e["days"]))
    return done


def photo_days(cfg: dict) -> list[date]:
    from src.models.pool import load_pool
    return sorted({d for d in load_pool().day.dropna()})


def run(cfg: dict, dry_run: bool) -> None:
    out_dir = Path(cfg["output_dir"])
    index = out_dir / "coverage.jsonl"
    sensor = cfg["sensor"]
    days = needed_days(photo_days(cfg), cfg["lookback_days"])
    reqs = chunks(days)
    done = load_index(index)
    todo = [(s, n) for s, n in reqs if (sensor, s.isoformat(), n) not in done]
    area = ",".join(str(v) for v in cfg["area_wsen"])
    print(f"FIRMS {sensor}, area {area}: {len(days)} days needed, {len(reqs)} requests, "
          f"{len(reqs) - len(todo)} cached, {len(todo)} to fetch")
    if dry_run or not todo:
        return
    key = os.environ.get("FIRMS_MAP_KEY", "").strip()
    if not key:
        raise SystemExit("FIRMS_MAP_KEY is not set in the environment.")
    import requests
    session = requests.Session()
    session.headers["User-Agent"] = "air-quality-research/0.1 (non-commercial academic research)"
    avail = availability(session, key, "ALL")
    print("  availability:", {k: f"{v[0]}..{v[1]}" for k, v in avail.items() if k.startswith(sensor)})
    out_dir.mkdir(parents=True, exist_ok=True)
    skipped = 0
    for i, (start, n) in enumerate(todo, 1):
        source = pick_source(start, n, sensor, avail)
        if source is None:
            skipped += 1
            continue                                       # not processed yet: re-run later
        path = out_dir / source / f"{start.isoformat()}_{n}d.csv"
        if path.exists():                                  # saved before a crash, never indexed
            text = path.read_text(encoding="utf-8")
        else:
            text = get(session, f"{API}/area/csv/{key}/{source}/{area}/{n}/{start.isoformat()}", key)
            if not text.lstrip().lower().startswith("latitude"):
                raise SystemExit(f"unexpected FIRMS reply for {start}: {mask(text[:200], key)}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8", newline="") as f:   # append-only: never overwrite
                f.write(text)
        rows = max(0, text.count("\n") - 1)
        with index.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"sensor": sensor, "source": source, "start": start.isoformat(), "days": n,
                                "area_wsen": cfg["area_wsen"], "rows": rows, "path": str(path),
                                "fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}) + "\n")
        if i % 25 == 0 or i == len(todo):
            print(f"  [{i}/{len(todo)}] {start} +{n}d {source}: {rows} detections")
        time.sleep(cfg.get("pause_seconds", 0.5))
    if skipped:
        print(f"  {skipped} request(s) not yet covered by SP or NRT; re-run later")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/fires.yaml")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    run(yaml.safe_load(Path(a.config).read_text(encoding="utf-8")), a.dry_run)


if __name__ == "__main__":
    main()
