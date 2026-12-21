"""Multi-station blended labels: a distance-weighted mean of every station in range (D113).

The labeller (match_all / coverage) gives each photo ONE station's reading. One faulty sensor or a
local spike then becomes the label. This builds a parallel label from all of them; the chosen labels
are never changed. Rules, fixed in configs/blend_labels.yaml before the first run:

  * Photos: every sub-daily (tier A/B/C/L) photo in the training pool (mapillary, own, commons).
    Daily (W) and news labels have no hourly station set and keep their own value.
  * Stations: every OpenAQ / DoENV hourly station within `radius_km` with a reading covering the
    photo's moment, after the project's exclusions (src.label.station_hours).
  * Outliers: with >= `min_for_outlier_check` stations, drop a reading more than `outlier_ratio`x
    above or below the median of the set (a faulty sensor and a local spike look alike; neither
    describes the haze across a skyline).
  * Weights: 1 / max(distance, `min_km`)^2 - near stations dominate, far ones still count.
  * Two blends: `pm25_blend` from the readings as reported; `pm25_blend_cal` with low-cost readings
    corrected to official monitors first (D112 fit).

Output: data/processed/labels_blend.csv, one row per photo, linked to the pool by (source, image_id).

Run:  python -m src.label.blend_labels --config configs/blend_labels.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.label.station_hours import km, load_readings, load_stations, reading_key
from src.models.pool import NPT, load_pool


def photos_in_scope() -> pd.DataFrame:
    p = load_pool()
    p = p[p.source.isin(["mapillary", "own", "commons"]) & p.tier.isin(list("ABCL"))].dropna(subset=["lat", "lon"])
    moment = (pd.to_datetime(p.local) - NPT).dt.tz_localize("UTC")
    return p.assign(moment=moment)[["source", "image_id", "group", "lat", "lon", "moment", "pm25"]].reset_index(drop=True)


def candidates(photos: pd.DataFrame, stations: pd.DataFrame, readings: pd.DataFrame, radius_km: float) -> pd.DataFrame:
    d = km(photos.lat.to_numpy()[:, None], photos.lon.to_numpy()[:, None],
           stations.latitude.to_numpy()[None, :], stations.longitude.to_numpy()[None, :])
    i, j = np.nonzero(d <= radius_km)
    pairs = pd.DataFrame({"row": i, "station_id": stations.station_id.to_numpy()[j],
                          "kind": stations.kind.to_numpy()[j], "station_type": stations.station_type.to_numpy()[j],
                          "km": d[i, j]})
    pairs["moment"] = photos.moment.to_numpy()[pairs.row]
    out = []
    for kind, g in pairs.groupby("kind"):
        g = g.assign(hour=reading_key(pd.to_datetime(g.moment, utc=True), kind))
        out.append(g.merge(readings[readings.kind == kind][["station_id", "hour", "pm25"]], on=["station_id", "hour"]))
    return pd.concat(out, ignore_index=True)


def blend_one(c: pd.DataFrame, cfg: dict, fit: dict) -> dict:
    keep = c
    if len(c) >= cfg["min_for_outlier_check"]:
        med = c.pm25.median()
        keep = c[(c.pm25 <= med * cfg["outlier_ratio"]) & (c.pm25 >= med / cfg["outlier_ratio"])]
    w = 1.0 / np.maximum(keep.km.to_numpy(), cfg["min_km"]) ** 2
    raw = keep.pm25.to_numpy()
    cal = np.where(keep.station_type == "lowcost", fit["k"] * raw ** fit["b"], raw)
    return {"pm25_blend": round(float((w * raw).sum() / w.sum()), 2),
            "pm25_blend_cal": round(float((w * cal).sum() / w.sum()), 2),
            "n_stations": len(keep), "n_dropped": len(c) - len(keep),
            "n_official": int((keep.station_type == "official").sum()),
            "nearest_km": round(float(keep.km.min()), 3),
            "blend_spread_ugm3": round(float(raw.max() - raw.min()), 2)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=Path("configs/blend_labels.yaml"))
    cfg = yaml.safe_load(ap.parse_args().config.read_text(encoding="utf-8"))
    fit = json.loads(Path(cfg["lowcost_calibration"]).read_text(encoding="utf-8"))
    photos = photos_in_scope()
    c = candidates(photos, load_stations(), load_readings(), cfg["radius_km"])
    rows = [{"source": photos.source[r], "image_id": photos.image_id[r], **blend_one(g, cfg, fit)}
            for r, g in c.groupby("row")]
    out = pd.DataFrame(rows)
    Path(cfg["output"]).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(cfg["output"], index=False)
    m = photos.merge(out, on=["source", "image_id"], how="left")
    print(f"{len(photos)} photos in scope; {len(out)} blended ({len(photos) - len(out)} had no station hour in range)")
    print(f"  stations per photo: median {out.n_stations.median():.0f}, max {out.n_stations.max()}; "
          f"photos with an outlier dropped: {(out.n_dropped > 0).sum()}")
    r = (m.pm25_blend / m.pm25).dropna()
    print(f"  blend / chosen label: median {r.median():.2f}, IQR {r.quantile(.25):.2f}-{r.quantile(.75):.2f}; "
          f"|diff| > 20 ug/m3 for {int(((m.pm25_blend - m.pm25).abs() > 20).sum())} photos")
    print("wrote", cfg["output"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
