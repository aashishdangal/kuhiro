"""Image-quality check for downloaded photos (plan 7.1.4, 7.1.5; D74).

    python -m src.features.image_quality --config configs/image_quality.yaml

Measures every Mapillary image on disk and writes data/interim/image_quality.csv, one row per
image, with the measurements, a `quality_flags` list and `quality_ok`. Nothing in data/raw is
touched: the plan's "delete failed images" (12.2 rule 4) conflicts with the append-only hard
rule, and the hard rule wins, so bad images are FLAGGED and skipped downstream, never removed.

Automatic flags (thresholds in the config, chosen by looking at known-bad frames):
  dark          mostly black                 overexposed  mostly white
  blank         almost no contrast           blurry       low variance of the Laplacian
  colour_fault  magenta/green channel cast (caught all 77 known magenta frames, no others)
Per-image flags from review by eye (data/image_quality_review.csv): rotated, no_scene
  (ground only), indoor, aircraft_window, obstructed, blank. Rotation is NOT detected
  automatically: a blue-sky edge test found 5 of 11 known rotated sequences and raised 97
  false alarms, so `side_sky_margin` is kept only as a column that nominated frames for review.
  Frames never reviewed are not known to be upright; the review covered every frame of the
  41 sequences that looked wrong at mount tagging plus all 120 test candidates.
Rain behind glass (7.1.5): windscreen sequence + precipitation > 0 at the photo hour, when
  data/processed/weather.csv has the photo.
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

MEASURE_COLUMNS = ["mean_lum", "frac_dark", "frac_bright", "contrast", "blur_var",
                   "colour_cast", "side_sky_margin"]


def measure(path: Path, size: int = 512) -> dict[str, float]:
    """Cheap global statistics on a downscaled copy (the file itself is only read)."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((size, size))
        rgb = np.asarray(im, dtype=np.float32)
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    # Variance of a 4-neighbour Laplacian: low = little fine detail = blurry.
    lap = (-4 * lum[1:-1, 1:-1] + lum[:-2, 1:-1] + lum[2:, 1:-1] + lum[1:-1, :-2] + lum[1:-1, 2:])
    r, g, b = rgb[..., 0].mean(), rgb[..., 1].mean(), rgb[..., 2].mean()
    # Rotation: blue sky belongs at the top. Share of "blue sky" pixels (bright, blue clearly
    # above red) in each 15% edge strip; a positive margin means a side or the bottom holds
    # more sky than the top. Bright grey road is not blue, which fooled a brightness test.
    h, w = lum.shape
    k = max(2, int(0.15 * min(h, w)))
    sky = (lum > 90) & (rgb[..., 2] - rgb[..., 0] > 18) & (rgb[..., 2] >= rgb[..., 1])
    top = float(sky[:k].mean())
    sides = max(float(sky[:, :k].mean()), float(sky[:, -k:].mean()), float(sky[-k:].mean()))
    return {"mean_lum": float(lum.mean()), "frac_dark": float((lum < 20).mean()),
            "frac_bright": float((lum > 240).mean()), "contrast": float(lum.std()),
            "blur_var": float(lap.var()), "colour_cast": float((r + b) / 2 - g),
            "side_sky_margin": sides - top}


def auto_flags(m: dict[str, float], t: dict) -> list[str]:
    flags = []
    if m["frac_dark"] >= t["dark_frac"]:
        flags.append("dark")
    if m["frac_bright"] >= t["bright_frac"]:
        flags.append("overexposed")
    if m["contrast"] <= t["min_contrast"]:
        flags.append("blank")
    if m["blur_var"] <= t["min_blur_var"]:
        flags.append("blurry")
    if abs(m["colour_cast"]) >= t["max_abs_colour_cast"]:
        flags.append("colour_fault")
    return flags


def wet_images(weather_path: Path) -> set[str]:
    """Image ids whose matched weather hour has precipitation > 0 (plan 7.1.5).

    Mapillary photo_ids in weather.csv are the bare image id; the windscreen condition is
    applied by the caller from the sequence tags.
    """
    if not weather_path.exists():
        return set()
    weather = pd.read_csv(weather_path, dtype=str, usecols=["photo_id", "precipitation"])
    return set(weather.loc[pd.to_numeric(weather["precipitation"], errors="coerce") > 0, "photo_id"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/image_quality.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    images_dir = Path(config["images_dir"])
    candidates = pd.read_csv(config["candidates"], dtype=str)
    rows = [r for r in candidates.itertuples(index=False)
            if (images_dir / r.sequence / f"{r.image_id}.jpg").exists()]
    print(f"measuring {len(rows):,} images")
    with ThreadPoolExecutor(8) as pool:
        measured = list(pool.map(lambda r: measure(images_dir / r.sequence / f"{r.image_id}.jpg"), rows))

    manual: dict[str, list[str]] = {}
    review_path = Path(config["review"])
    if review_path.exists():
        review = pd.read_csv(review_path, dtype=str)
        for row in review[review["flag"] != "ok"].itertuples(index=False):
            manual.setdefault(row.image_id, []).append(row.flag)
    tags_path = Path(config["sequence_tags"])
    glass = set()
    if tags_path.exists():
        tags = pd.read_csv(tags_path, dtype=str).drop_duplicates("sequence", keep="last")
        glass = set(tags.loc[tags["mount"] == "windscreen", "sequence"])
    wet = wet_images(Path(config["weather"]))

    thresholds = config["thresholds"]
    out = Path(config["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "sequence", *MEASURE_COLUMNS,
                                               "quality_flags", "quality_ok"])
        writer.writeheader()
        for r, m in zip(rows, measured):
            flags = auto_flags(m, thresholds) + manual.get(r.image_id, [])
            if r.image_id in wet and r.sequence in glass:
                flags.append("rain_behind_glass")
            flags = sorted(set(flags))
            for flag in flags:
                counts[flag] = counts.get(flag, 0) + 1
            writer.writerow({"image_id": r.image_id, "sequence": r.sequence,
                             **{k: f"{v:.4f}" for k, v in m.items()},
                             "quality_flags": ";".join(flags), "quality_ok": str(not flags).lower()})
    print(f"wrote {out}; flags: {dict(sorted(counts.items(), key=lambda kv: -kv[1]))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
