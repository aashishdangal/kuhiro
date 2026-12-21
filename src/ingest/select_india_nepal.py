"""Pick a few distinct frames per Biratnagar moment from the India/Nepal Kaggle set (D104).

The set is video frames: 2,171 Biratnagar images carry only 10 labels (city + date + hour),
~200 near-identical frames each (D103). For warm-up training each MOMENT is one observation,
so per moment this keeps `frames_per_moment` frames that are

1. not byte-identical (md5),
2. sharp: at or above the moment's median sharpness (variance of a Laplacian filter; video
   stills are often motion-blurred),
3. as different from each other as possible: greedy farthest-point selection on a 64-bit
   difference hash (dHash), starting from the sharpest frame.

Each kept frame gets weight 1 / (frames kept for its moment), so a moment counts once in
training however many frames represent it. The archive in data/raw is only read; the chosen
frames are written to data/interim/external/india_nepal/biratnagar/ with a selection table.

Labels: tomorrow.io via the dataset authors, unverified (D6, D103) - tier D, warm-up only.
Hours have no stated timezone; they are kept as given (`captured_local_raw`).

Run:  python -m src.ingest.select_india_nepal --config configs/select_india_nepal.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

PREFIX = "Air Pollution Image Dataset/Air Pollution Image Dataset/Combined_Dataset/"
LAPLACIAN = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)


def sharpness(gray: np.ndarray) -> float:
    """Variance of the Laplacian: high for crisp edges, low for blur. `gray` is float 2-D."""
    h, w = gray.shape
    out = np.zeros((h - 2, w - 2), dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            if LAPLACIAN[dy, dx]:
                out += LAPLACIAN[dy, dx] * gray[dy:dy + h - 2, dx:dx + w - 2]
    return float(out.var())


def dhash(gray_img: Image.Image) -> np.ndarray:
    """64 bits: is each pixel brighter than its right neighbour, on a 9x8 thumbnail."""
    a = np.asarray(gray_img.resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).ravel()


def farthest_points(hashes: np.ndarray, order: list[int], k: int) -> list[int]:
    """Greedy max-min Hamming selection; `order[0]` (the sharpest) is taken first."""
    chosen = [order[0]]
    while len(chosen) < min(k, len(order)):
        dist = np.array([min(int((hashes[i] != hashes[j]).sum()) for j in chosen) for i in order])
        dist[[order.index(c) for c in chosen]] = -1
        chosen.append(order[int(dist.argmax())])
    return chosen


def load_table(z: zipfile.ZipFile, city: str) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(z.read(PREFIX + "IND_and_Nep_AQI_Dataset.csv")))
    df = df.rename(columns={"PM2.5": "pm25"})
    df["Filename"] = df.Filename.str.strip()
    df["city"] = df.Location.str.split(",").str[0].str.strip()
    df = df[df.city == city].copy()
    df["hour_raw"] = df.Hour.astype(str).str.strip()
    df["captured_local_raw"] = (df.Year.astype(str) + "-" + df.Month.astype(str).str.zfill(2) + "-"
                                + df.Day.astype(str).str.zfill(2) + " " + df.hour_raw)
    df["moment"] = city.lower() + "_" + df.captured_local_raw.str.replace(r"[ :]", "-", regex=True)
    return df


def select(cfg: dict) -> pd.DataFrame:
    z = zipfile.ZipFile(cfg["archive"])
    members = {n.split("/")[-1].strip(): n for n in z.namelist()
               if n.startswith(PREFIX + "All_img/") and n.lower().endswith(".jpg")}
    df = load_table(z, cfg["city"])
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for moment, m in df.groupby("moment"):
        seen, frames = set(), []
        for r in m.itertuples():
            raw = z.read(members[r.Filename])
            md5 = hashlib.md5(raw).hexdigest()
            if md5 in seen:
                continue
            seen.add(md5)
            gray = Image.open(io.BytesIO(raw)).convert("L")
            frames.append({"r": r, "raw": raw, "md5": md5, "sharp": sharpness(np.asarray(gray, dtype=np.float32)),
                           "hash": dhash(gray)})
        cut = float(np.median([f["sharp"] for f in frames]))
        sharp = sorted((f for f in frames if f["sharp"] >= cut), key=lambda f: -f["sharp"])
        hashes = np.array([f["hash"] for f in sharp])
        picked = farthest_points(hashes, list(range(len(sharp))), cfg["frames_per_moment"])
        for rank, i in enumerate(picked):
            f = sharp[i]
            r = f["r"]
            image_id = f"india_nepal_{moment}_{rank}"
            path = out_dir / f"{image_id}.jpg"
            if not path.exists():
                path.write_bytes(f["raw"])                   # the original bytes, not re-encoded
            others = [int((f["hash"] != sharp[j]["hash"]).sum()) for j in picked if j != i]
            rows.append({"dataset": "india_nepal", "image_id": image_id, "moment": moment,
                         "source_file": r.Filename, "file": str(path), "md5": f["md5"],
                         "captured_local_raw": r.captured_local_raw, "pm25_ugm3": float(r.pm25),
                         "aqi": int(r.AQI), "aqi_class": r.AQI_Class,
                         "frames_in_moment": len(m), "distinct_files": len(frames),
                         "sharpness": round(f["sharp"], 1), "sharpness_cut": round(cut, 1),
                         "min_hamming_to_others": min(others) if others else None,
                         "weight": 1.0 / len(picked), "label_tier": "D",
                         "label_source": "tomorrow.io via Rouniyar et al. 2023 (unverified)"})
    return pd.DataFrame(rows)


def contact_sheet(sel: pd.DataFrame, path: Path, thumb: int = 112) -> None:
    """One row per moment, its chosen frames left to right - for the by-eye check."""
    moments = sorted(sel.moment.unique())
    k = int(sel.groupby("moment").size().max())
    sheet = Image.new("RGB", (k * thumb, len(moments) * thumb), "white")
    for y, mo in enumerate(moments):
        for x, f in enumerate(sel[sel.moment == mo].file):
            sheet.paste(Image.open(f).convert("RGB").resize((thumb, thumb)), (x * thumb, y * thumb))
    sheet.save(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/select_india_nepal.yaml")
    ap.add_argument("--sheet", type=Path, help="also write a contact sheet PNG here")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    sel = select(cfg)
    Path(cfg["selection_csv"]).parent.mkdir(parents=True, exist_ok=True)
    sel.to_csv(cfg["selection_csv"], index=False)
    per = sel.groupby("moment").agg(pm25=("pm25_ugm3", "first"), frames=("frames_in_moment", "first"),
                                    kept=("image_id", "size"), min_ham=("min_hamming_to_others", "min"))
    print(per.to_string())
    print(f"{sel.moment.nunique()} moments, {len(sel)} frames kept -> {cfg['selection_csv']}")
    if a.sheet:
        contact_sheet(sel, a.sheet)
        print("contact sheet:", a.sheet)


if __name__ == "__main__":
    main()
