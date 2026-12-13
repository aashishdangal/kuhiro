"""Index the external pretraining sets (D81): labels in ug/m3, exclusions recorded, never trained-on raw.

Role (CLAUDE.md data roles): pretraining ONLY, never a reported test set, label tier D.

pm25vision   Mapillary photos worldwide, WAQI daily PM2.5 **AQI** (US scale) -> inverted to
             ug/m3 with src/label/epa_pm25 (legacy table, as for aqicn, D18). Excluded:
             photos inside Nepal, and any image id in our own pool (our Mapillary frames are
             validation data; pretraining on them would leak).
dhaka        Smartphone photos in Dhaka, US-consulate NowCast PM2.5 in ug/m3 (a 12 h weighted
             average: smoother than hourly; stated wherever used). Raw conc. has -999 codes,
             so NowCast is the label. Indexed only when --dhaka-images points at an unpacked copy.

Images are read from data/raw/external/ and never copied or modified.
Run:  python -m src.ingest.prepare_external [--dhaka-images <unpacked dir>]   # -> data/interim/external/index.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

from src.label.epa_pm25 import AQI_MAX, pm25_from_aqi
from src.models.pool import load_pool

RAW = Path("data/raw/external")
OUT = Path("data/interim/external/index.csv")
NEPAL_BBOX = (79.9, 26.0, 88.5, 30.6)          # west, south, east, north (configs/weather.yaml)
COLUMNS = ["dataset", "image_id", "source_split", "file", "row", "captured", "latitude",
           "longitude", "label_raw", "label_unit", "pm25_ugm3", "excluded_reason"]


def pm25vision(own_ids: set[str]) -> pd.DataFrame:
    frames = []
    for split in ("train", "test"):
        f = RAW / "pm25vision" / f"{split}.parquet"
        if not f.exists():
            continue
        d = pq.read_table(f, columns=["image_id", "captured_at", "latitude", "longitude", "pm25"]).to_pandas()
        d["source_split"], d["file"], d["row"] = split, str(f), np.arange(len(d))
        frames.append(d)
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    d = pd.concat(frames, ignore_index=True)
    d["image_id"] = d.image_id.astype(str)
    aqi = d.pm25.clip(upper=AQI_MAX)
    out = pd.DataFrame({
        "dataset": "pm25vision", "image_id": d.image_id, "source_split": d.source_split, "file": d.file,
        "row": d.row, "captured": d.captured_at, "latitude": d.latitude, "longitude": d.longitude,
        "label_raw": d.pm25, "label_unit": "us_aqi_daily", "pm25_ugm3": [round(pm25_from_aqi(a), 1) for a in aqi],
        "excluded_reason": "",
    })
    w, s, e, n = NEPAL_BBOX
    in_nepal = out.longitude.between(w, e) & out.latitude.between(s, n)
    out.loc[in_nepal, "excluded_reason"] = "inside Nepal (our study area)"
    out.loc[out.image_id.isin(own_ids), "excluded_reason"] = "image id in our own pool (leakage)"
    dup = out.duplicated("image_id", keep="first") & (out.excluded_reason == "")
    out.loc[dup, "excluded_reason"] = "duplicate image id"
    out.loc[d.pm25 > AQI_MAX, "excluded_reason"] = out.loc[d.pm25 > AQI_MAX, "excluded_reason"].replace("", "AQI above 500 (beyond the scale)")
    return out


def _decodes(path: Path) -> bool:
    """True if the whole image decodes; a truncated JPEG would crash the cache build."""
    try:
        with Image.open(path) as im:
            im.load()
        return True
    except OSError:
        return False


def dhaka(img_dir: Path | None) -> pd.DataFrame:
    """Index the Dhaka photos from an unpacked copy of data/raw/external/dhaka_smartphone/dataset.rar.

    The archive stays in data/raw; it is unpacked OUTSIDE data/ (4.6 GB would pass the 18 GB
    ceiling). Only the 224 px cache built from it is kept, in data/interim/cache/.
    """
    labels = RAW / "dhaka_smartphone" / "dataset.xlsx"
    if img_dir is None or not labels.exists() or not Path(img_dir).exists():
        return pd.DataFrame(columns=COLUMNS)
    x = pd.read_excel(labels)
    files = {p.stem: p for p in img_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
    rows = []
    for r in x.itertuples(index=False):
        num = str(int(r[0]))
        path = files.get(num)
        conc = float(r[5]) if pd.notna(r[5]) else float("nan")
        reason = "" if path is not None else "image file not found"
        if not reason and not conc > 0:
            reason = "no NowCast concentration"
        if not reason and not _decodes(path):
            reason = "image file does not decode (truncated in the source)"
        rows.append({"dataset": "dhaka", "image_id": f"dhaka_{num}", "source_split": "", "file": str(path or ""),
                     "row": -1, "captured": f"{r[1]} {r[2]}", "latitude": float("nan"), "longitude": float("nan"),
                     "label_raw": conc, "label_unit": "ugm3_nowcast", "pm25_ugm3": conc, "excluded_reason": reason})
    return pd.DataFrame(rows, columns=COLUMNS)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Index the external pretraining sets.")
    ap.add_argument("--dhaka-images", type=Path, default=None,
                    help="folder holding the unpacked Dhaka dataset.rar (outside data/)")
    a = ap.parse_args()
    own_ids = set(load_pool().image_id.astype(str))
    idx = pd.concat([pm25vision(own_ids), dhaka(a.dhaka_images)], ignore_index=True)[COLUMNS]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    idx.to_csv(OUT, index=False)
    for ds, d in idx.groupby("dataset"):
        ok = d[d.excluded_reason == ""]
        print(f"{ds}: {len(d):,} rows, usable {len(ok):,}; excluded {d.excluded_reason[d.excluded_reason != ''].value_counts().to_dict()}")
        print(f"   PM2.5 ug/m3 usable: median {ok.pm25_ugm3.median():.1f}, >=100: {(ok.pm25_ugm3 >= 100).sum():,}, max {ok.pm25_ugm3.max():.0f}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
