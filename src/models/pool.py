"""The photo pool shared by reports, splits and models: one row per photo (D75).

Training sources:
  mapillary  downloaded frames that pass the image-quality check (D74), sub-daily tiers
  commons    reviewed-and-kept Commons photos (D69), labelled by match_all
  news       reviewed-and-kept news photos (D70), not file photos, day-level label:
             AirNow day mean, else the valley low-cost median
Test source:
  own        handheld iPhone photos (D75), never trained on
`group` is the label group (sequence/photographer + hour; news: one per day), the unit of
every count, split and metric.
"""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pandas as pd

NPT = timedelta(hours=5, minutes=45)
SUB_DAILY = set("ABCL")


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
        "source": "mapillary", "image_id": d.image_id, "group": d.label_group, "pm25": d.pm25.astype(float),
        "tier": d.label_tier, "local": _local(d.captured_at_utc),
        "lat": d.latitude.astype(float), "lon": d.longitude.astype(float),
        "mount": d["mount"].fillna("untagged"), "city": d.city})


def labelled(root: Path, dataset: str) -> pd.DataFrame:
    d = pd.read_csv(root / "processed/labels.csv", dtype=str)
    d = d[(d.dataset == dataset) & d.pm25_ugm3.notna()]
    return pd.DataFrame({
        "source": dataset, "image_id": d.photo_id, "group": d.label_group, "pm25": d.pm25_ugm3.astype(float),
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
        "source": "news", "image_id": d.photo_id, "group": "news_" + d.article_date, "pm25": d.pm25,
        "tier": "W", "local": pd.to_datetime(d.article_date, errors="coerce"),
        "lat": float("nan"), "lon": float("nan"), "mount": "unknown", "city": "kathmandu_valley"})


def load_pool(root: Path = Path("data")) -> pd.DataFrame:
    """All four sources, one row per photo, with `image_id` and Nepal-local `day`."""
    df = pd.concat([mapillary(root), labelled(root, "commons"), news(root), labelled(root, "own")],
                   ignore_index=True)
    df["day"] = df.local.dt.date
    return df
