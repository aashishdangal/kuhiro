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
from datetime import timedelta
from pathlib import Path

import pandas as pd

NPT = timedelta(hours=5, minutes=45)
VALLEY = (85.20, 27.60, 85.45, 27.80)
BANDS = [(0, 12, "0–12"), (12, 35.5, "12–35"), (35.5, 55.5, "35–55"),
         (55.5, 150.5, "55–150"), (150.5, 250.5, "150–250"), (250.5, 1e9, "250+")]
SUB_DAILY = set("ABCL")


def band(pm: float) -> str:
    return next(label for lo, hi, label in BANDS if lo <= pm < hi)


def _local(ts: pd.Series) -> pd.Series:
    return pd.to_datetime(ts, utc=True, errors="coerce").dt.tz_localize(None) + NPT


def mapillary(root: Path) -> pd.DataFrame:
    c = pd.read_csv(root / "processed/coverage_candidates.csv", dtype=str)
    q = pd.read_csv(root / "interim/image_quality.csv", dtype=str)
    q = q[q.quality_ok.str.lower() == "true"]
    t = pd.read_csv(root / "sequence_tags.csv", dtype=str).drop_duplicates("sequence", keep="last")
    d = c.merge(q[["image_id"]], on="image_id").merge(t[["sequence", "mount"]], on="sequence", how="left")
    d = d[d.label_tier.isin(SUB_DAILY)]
    return pd.DataFrame({
        "source": "mapillary", "group": d.label_group, "pm25": d.pm25.astype(float),
        "tier": d.label_tier, "local": _local(d.captured_at_utc),
        "lat": d.latitude.astype(float), "lon": d.longitude.astype(float),
        "mount": d["mount"].fillna("untagged"), "city": d.city})


def labelled(root: Path, dataset: str) -> pd.DataFrame:
    d = pd.read_csv(root / "processed/labels.csv", dtype=str)
    d = d[(d.dataset == dataset) & d.pm25_ugm3.notna()]
    return pd.DataFrame({
        "source": dataset, "group": d.label_group, "pm25": d.pm25_ugm3.astype(float),
        "tier": d.label_quality, "local": _local(d.taken_at_utc),
        "lat": pd.to_numeric(d.latitude, errors="coerce"),
        "lon": pd.to_numeric(d.longitude, errors="coerce"),
        "mount": "handheld", "city": d.site})


def news(root: Path) -> pd.DataFrame:
    n = pd.read_csv(root / "processed/news_photos.csv", dtype=str)
    r = pd.read_csv(root / "news_photo_review.csv", dtype=str).drop_duplicates("photo_id", keep="last")
    d = n.merge(r.loc[r.decision == "keep", ["photo_id"]], on="photo_id")
    d = d[d.file_photo.str.lower() != "true"]
    pm = pd.to_numeric(d.pm25_article_day, errors="coerce").fillna(
        pd.to_numeric(d.pm25_lowcost_median, errors="coerce"))
    d = d.assign(pm25=pm).dropna(subset=["pm25"])
    return pd.DataFrame({
        "source": "news", "group": "news_" + d.article_date, "pm25": d.pm25,
        "tier": "W", "local": pd.to_datetime(d.article_date, errors="coerce"),
        "lat": float("nan"), "lon": float("nan"), "mount": "unknown", "city": "kathmandu_valley"})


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
    df = pd.concat([mapillary(root), labelled(root, "commons"), news(root), labelled(root, "own")],
                   ignore_index=True)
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
