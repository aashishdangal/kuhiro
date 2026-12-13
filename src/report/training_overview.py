"""Visual overview of the training pool (D75) and the own test set.

Writes one self-contained HTML page of counts and distributions, never images:
    python -m src.report.training_overview            # -> temp/training_overview.html

Units are label groups (sequence/photographer + hour, or day for day-level labels), the
real sample size per CLAUDE.md. Sources:
  mapillary  downloaded frames that pass the image-quality check (D74), sub-daily tiers
  commons    reviewed-and-kept Commons photos (D69), labelled by match_all
  news       reviewed-and-kept news photos (D70), not file photos, day-level label:
             AirNow day mean, else the valley low-cost median
  own        handheld iPhone photos: the TEST set (D75)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.models.pool import SUB_DAILY, load_pool

VALLEY = (85.20, 27.60, 85.45, 27.80)
BANDS = [(0, 12, "0–12"), (12, 35.5, "12–35"), (35.5, 55.5, "35–55"),
         (55.5, 150.5, "55–150"), (150.5, 250.5, "150–250"), (250.5, 1e9, "250+")]


def band(pm: float) -> str:
    return next(label for lo, hi, label in BANDS if lo <= pm < hi)


def summarise(df: pd.DataFrame) -> dict:
    """Collapse photos to label groups and compute every panel's numbers."""
    g = df.groupby(["source", "group"]).agg(
        pm25=("pm25", "first"), tier=("tier", "first"), local=("local", "first"),
        lat=("lat", "mean"), lon=("lon", "mean"), mount=("mount", "first"),
        photos=("pm25", "size")).reset_index()
    g["band"] = g.pm25.map(band)
    g["month"] = g.local.dt.strftime("%Y-%m")
    g["hour"] = g.local.dt.hour.where(g.tier.isin(SUB_DAILY))
    out: dict = {"sources": {}}
    for src, s in g.groupby("source"):
        in_box = s.lon.between(VALLEY[0], VALLEY[2]) & s.lat.between(VALLEY[1], VALLEY[3])
        out["sources"][src] = {
            "groups": len(s), "photos": int(s.photos.sum()),
            "sub_daily": int(s.tier.isin(SUB_DAILY).sum()),
            "high": int((s.pm25 >= 100).sum()),
            "median_pm25": round(float(s.pm25.median()), 1),
            "bands": {b[2]: int((s.band == b[2]).sum()) for b in BANDS},
            "months": s.month.value_counts().sort_index().to_dict(),
            "hours": {int(h): int(n) for h, n in s.hour.dropna().value_counts().items()},
            "tiers": {t: int((s.tier == t).sum()) for t in ["A", "B", "C", "L", "W"]},
            "mount": s["mount"].value_counts().to_dict(),
            "points": [[round(x, 4), round(y, 4), round(p, 1)]
                       for x, y, p in s.loc[in_box, ["lon", "lat", "pm25"]].itertuples(index=False)],
            "outside_valley": int((s.lon.notna() & ~in_box).sum()),
            "no_position": int(s.lon.isna().sum()),
            "first": str(s.local.min().date()), "last": str(s.local.max().date()),
        }
    out["bands"] = [b[2] for b in BANDS]
    out["valley"] = VALLEY
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="temp/training_overview.html")
    a = ap.parse_args()
    root = Path(a.data)
    df = load_pool(root)
    data = summarise(df)
    template = (Path(__file__).parent / "training_overview.html").read_text(encoding="utf-8")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(template.replace("/*DATA*/null", json.dumps(data)), encoding="utf-8")
    for src, s in data["sources"].items():
        print(f"{src:10s} groups {s['groups']:4d}  photos {s['photos']:5d}  sub-daily {s['sub_daily']:4d}"
              f"  >=100 {s['high']:3d}  median {s['median_pm25']}")
    print("wrote", out)


if __name__ == "__main__":
    main()
