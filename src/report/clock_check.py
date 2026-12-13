"""Are the winter "night" Mapillary photos really night, or daytime photos with a wrong clock? (D85)

    set -a; source .env; set +a                     # MAPILLARY_TOKEN, never printed
    python -m src.report.clock_check                # -> temp/clock_check/sheet.jpg + brightness.csv

The winter drop-out report (src.report.winter_funnel) found 3,295 of 6,352 Dec-Feb frames
rejected as night, bunched at 18-21 h Nepal time. If a camera clock was set to local time
but stored as UTC, the true time is the stamp minus 5:45, and 2,922 of them would be daylight.

This fetches TWO 256 px thumbnails per suspect sequence (plus daytime controls), measures
brightness, and builds a contact sheet for checking by eye. A real 18:30 December photo
is dark; a mis-stamped noon photo is bright. Thumbnails go to temp/ (gitignored), are never
redistributed, and are only for this check. Nothing in data/ is written or changed.
"""
from __future__ import annotations

import csv
import io
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image, ImageDraw, ImageOps

OUT = Path("temp/clock_check")
GRAPH = "https://graph.mapillary.com"
PER_SEQUENCE = 2
N_CONTROLS = 8


def pick(funnel: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Two evenly spaced frames per suspect sequence, plus labelled daytime controls."""
    f = funnel.merge(meta[["image_id", "sequence", "captured_at_utc", "make", "model"]], on="image_id")
    f["npt_hour"] = (pd.to_datetime(f.captured_at_utc, utc=True) + pd.Timedelta(minutes=345)).dt.hour
    rows = []
    for seq, s in f[f.step.str.startswith("night")].groupby("sequence"):
        s = s.sort_values("captured_at_utc")
        idx = np.linspace(0, len(s) - 1, PER_SEQUENCE).round().astype(int)
        rows.append(s.iloc[sorted(set(idx))].assign(kind="suspect"))
    day = f[f.step == "labelled"].sort_values("captured_at_utc")
    if len(day):
        idx = np.linspace(0, len(day) - 1, min(N_CONTROLS, len(day))).round().astype(int)
        rows.append(day.iloc[sorted(set(idx))].assign(kind="control (daytime, labelled)"))
    return pd.concat(rows, ignore_index=True)


def fetch(session: requests.Session, image_id: str, token: str) -> Image.Image | None:
    r = session.get(f"{GRAPH}/{image_id}", params={"fields": "thumb_256_url", "access_token": token}, timeout=30)
    url = r.json().get("thumb_256_url") if r.status_code == 200 else None
    if not url:
        return None
    img = session.get(url, timeout=60)
    if img.status_code != 200:
        return None
    return ImageOps.exif_transpose(Image.open(io.BytesIO(img.content))).convert("RGB")


def sheet(items: list[tuple[Image.Image, str]], cols: int = 6, w: int = 256, h: int = 192) -> Image.Image:
    rows = (len(items) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * w, rows * (h + 34)), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for i, (im, caption) in enumerate(items):
        x, y = (i % cols) * w, (i // cols) * (h + 34)
        canvas.paste(ImageOps.fit(im, (w, h)), (x, y))
        draw.text((x + 4, y + h + 2), caption, fill=(0, 0, 0))
    return canvas


def main() -> None:
    token = os.environ.get("MAPILLARY_TOKEN", "").strip()
    if not token:
        raise SystemExit("MAPILLARY_TOKEN is not set. Run: set -a; source .env; set +a")
    funnel = pd.read_csv("temp/winter_funnel.csv", dtype={"image_id": str})
    meta = pd.read_csv("data/interim/mapillary_meta.csv", low_memory=False, dtype={"image_id": str})
    picks = pick(funnel, meta)
    OUT.mkdir(parents=True, exist_ok=True)
    session, items, out_rows = requests.Session(), [], []
    for r in picks.itertuples(index=False):
        im = fetch(session, r.image_id, token)
        time.sleep(0.3)
        if im is None:
            continue
        lum = float(np.asarray(im.convert("L"), dtype=np.float32).mean())
        tag = "S" if r.kind == "suspect" else "C"
        items.append((im, f"{tag} {r.npt_hour:02d}h NPT sun {r.sun:+.0f}  L{lum:.0f}"))
        out_rows.append({"image_id": r.image_id, "sequence": r.sequence, "kind": r.kind, "npt_hour": r.npt_hour,
                         "sun_deg": r.sun, "mean_luminance": round(lum, 1), "camera": f"{r.make} {r.model}"})
    if not out_rows:
        raise SystemExit("no thumbnails fetched; check the token")
    sheet(items).save(OUT / "sheet.jpg", quality=85)
    with (OUT / "brightness.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    b = pd.DataFrame(out_rows)
    print(b.groupby("kind").mean_luminance.describe()[["count", "min", "50%", "max"]].round(1).to_string())
    print(f"\nwrote {OUT / 'sheet.jpg'} ({len(items)} thumbnails) and brightness.csv")


if __name__ == "__main__":
    main()
