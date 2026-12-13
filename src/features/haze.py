"""Hand-crafted haze features, one row per image (step 1 of the first photo model; D77).

Why these numbers: haze (PM2.5 scattering light) does four visible things to a photo.
  1. It adds a grey-white veil ("airlight"), so the darkest pixels are no longer dark.
     -> dark channel (He et al. 2009) and the transmission estimated from it.
  2. It flattens contrast and washes out colour.      -> RMS contrast, saturation, range.
  3. It turns blue sky white-grey.                     -> sky brightness / blueness / saturation.
  4. It erases detail more the farther away it is.     -> gradient strength, top vs bottom.
In a street photo the top of the frame is usually farther away than the bottom, so a
top/bottom ratio is a crude stand-in for "detail lost with distance".

These are hand-made measurements: explainable, cheap, and the baseline a CNN must beat.
They also respond to lighting (sun angle, cloud), which is why weather and sun elevation
sit next to them in the model rather than being left for the features to absorb.

Run:  python -m src.features.haze --config configs/haze_features.yaml [--limit N]
Reads images only (data/raw is never written); writes data/interim/haze_features.csv.
Own photos get features too, because the test set needs them; they are never trained on.
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageOps
from scipy.ndimage import minimum_filter, sobel

FEATURE_COLUMNS = [
    "lum_mean", "lum_p05", "lum_p95", "dynamic_range", "rms_contrast",
    "sat_mean", "sat_top", "dcp_mean", "dcp_top", "dcp_p90",
    "trans_mean", "trans_top", "airlight_lum",
    "sky_frac", "sky_lum", "sky_blueness", "sky_sat",
    "grad_mean", "grad_top", "grad_bottom", "grad_top_bottom_ratio",
    "blue_green_ratio", "red_green_ratio",
]
ID_COLUMNS = ["image_id", "dataset", "path"]


def load_rgb(path: Path, size: int) -> np.ndarray:
    """RGB float array in [0, 1], upright (EXIF rotation applied), long side = size."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((size, size))
        return np.asarray(im, dtype=np.float32) / 255.0


def dark_channel(rgb: np.ndarray, patch: int) -> np.ndarray:
    """Per pixel: the darkest colour channel in a patch around it. Haze lifts it from ~0."""
    return minimum_filter(rgb.min(axis=2), size=patch)


def features(rgb: np.ndarray, p: dict) -> dict[str, float]:
    h, w, _ = rgb.shape
    top = slice(0, max(1, int(h * p["top_fraction"])))
    bottom = slice(h - max(1, int(h * p["top_fraction"])), h)
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    cmax, cmin = rgb.max(axis=2), rgb.min(axis=2)
    sat = np.where(cmax > 0, (cmax - cmin) / np.maximum(cmax, 1e-6), 0.0)

    # 1. Dark channel and transmission. Airlight A = colour of the haziest pixels (top 0.1%
    #    of the dark channel); transmission t = 1 - omega * dark(I / A): 1 = clear, 0 = veil.
    dcp = dark_channel(rgb, p["dark_patch"])
    n = max(1, dcp.size // 1000)
    brightest = np.argpartition(dcp.ravel(), -n)[-n:]
    airlight = np.maximum(rgb.reshape(-1, 3)[brightest].mean(axis=0), 1e-3)
    trans = 1.0 - p["omega"] * dark_channel(rgb / airlight, p["dark_patch"])

    # 3. Sky: upper rows only, bright, and either greyish or bluer than red.
    sky_zone = np.zeros_like(lum, dtype=bool)
    sky_zone[: max(1, int(h * p["sky_rows"]))] = True
    sky = sky_zone & (lum > 0.40) & ((sat < 0.35) | (rgb[..., 2] > rgb[..., 0] + 0.04))
    sky_frac = float(sky.mean())
    has_sky = sky_frac >= p["min_sky_frac"]
    r_sky, b_sky = rgb[..., 0][sky], rgb[..., 2][sky]

    # 4. Detail: Sobel gradient magnitude, divided by mean brightness so a dim photo is not
    #    mistaken for a hazy one.
    grad = np.hypot(sobel(lum, axis=0), sobel(lum, axis=1)) / max(float(lum.mean()), 1e-3)
    g_top, g_bottom = float(grad[top].mean()), float(grad[bottom].mean())

    p05, p95 = np.percentile(lum, [5, 95])
    nan = float("nan")
    return {
        "lum_mean": float(lum.mean()), "lum_p05": float(p05), "lum_p95": float(p95),
        "dynamic_range": float(p95 - p05),
        "rms_contrast": float(lum.std() / max(float(lum.mean()), 1e-3)),
        "sat_mean": float(sat.mean()), "sat_top": float(sat[top].mean()),
        "dcp_mean": float(dcp.mean()), "dcp_top": float(dcp[top].mean()),
        "dcp_p90": float(np.percentile(dcp, 90)),
        "trans_mean": float(trans.mean()), "trans_top": float(trans[top].mean()),
        "airlight_lum": float(0.299 * airlight[0] + 0.587 * airlight[1] + 0.114 * airlight[2]),
        "sky_frac": sky_frac,
        "sky_lum": float(lum[sky].mean()) if has_sky else nan,
        "sky_blueness": float(((b_sky - r_sky) / (b_sky + r_sky + 1e-3)).mean()) if has_sky else nan,
        "sky_sat": float(sat[sky].mean()) if has_sky else nan,
        "grad_mean": float(grad.mean()), "grad_top": g_top, "grad_bottom": g_bottom,
        "grad_top_bottom_ratio": g_top / max(g_bottom, 1e-6),
        "blue_green_ratio": float(rgb[..., 2].mean() / max(float(rgb[..., 1].mean()), 1e-3)),
        "red_green_ratio": float(rgb[..., 0].mean() / max(float(rgb[..., 1].mean()), 1e-3)),
    }


def image_list(cfg: dict) -> pd.DataFrame:
    """Every image that may be used: usable Mapillary frames, kept Commons/news, own (test)."""
    s = cfg["sources"]
    q = pd.read_csv(s["mapillary"]["quality"], dtype=str)
    q = q[q.quality_ok.str.lower() == "true"]
    root = Path(s["mapillary"]["images_dir"])
    mapi = pd.DataFrame({"image_id": q.image_id, "dataset": "mapillary",
                         "path": [str(root / seq / f"{i}.jpg") for seq, i in zip(q.sequence, q.image_id)]})
    man = pd.read_csv(s["commons"]["manifest"], dtype=str)
    man = man[man.dataset.isin(["commons", "own"])]
    man = pd.DataFrame({"image_id": man.id, "dataset": man.dataset, "path": man.path})
    news = pd.read_csv(s["news"]["table"], dtype=str)
    rev = pd.read_csv(s["news"]["review"], dtype=str).drop_duplicates("photo_id", keep="last")
    news = news.merge(rev.loc[rev.decision == "keep", ["photo_id"]], on="photo_id")
    news = news[(news.file_photo.str.lower() != "true") & news.file.notna()]
    news = pd.DataFrame({"image_id": news.photo_id, "dataset": "news", "path": news.file})
    return pd.concat([mapi, man, news], ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Hand-crafted haze features per image.")
    ap.add_argument("--config", default="configs/haze_features.yaml")
    ap.add_argument("--limit", type=int, help="first N images only, for a trial run")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    p = cfg["params"]
    todo = image_list(cfg)
    exists = todo.path.map(lambda x: Path(x).exists())
    if (~exists).any():
        print(f"missing on disk, skipped: {int((~exists).sum())}", todo[~exists].dataset.value_counts().to_dict())
    todo = todo[exists]
    if a.limit:
        todo = todo.head(a.limit)
    print(f"measuring {len(todo):,} images:", todo.dataset.value_counts().to_dict())

    def one(row) -> dict | None:
        try:
            return {"image_id": row.image_id, "dataset": row.dataset, "path": row.path,
                    **features(load_rgb(Path(row.path), p["size"]), p)}
        except (OSError, ValueError) as err:
            print("failed:", row.path, err)
            return None

    with ThreadPoolExecutor(cfg.get("workers", 8)) as pool:
        rows = [r for r in pool.map(one, todo.itertuples(index=False)) if r]
    out = Path(cfg["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ID_COLUMNS + FEATURE_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"wrote {out} ({len(rows):,} rows)")


if __name__ == "__main__":
    main()
