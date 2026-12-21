"""Fire features per label group from NASA FIRMS VIIRS detections (D106).

For each group: how many vegetation fires were detected within R km of the photo in the W hours
BEFORE it, and their summed fire radiative power (FRP, MW, a proxy for how much is burning).
R in {25, 100, 300} km, W in {24, 72, 168} h.

Rules:
* Past only: a detection counts if its overpass time is strictly before the group's anchor hour
  (the photo's matched weather hour; for day-mean news groups, the end of the local day).
* Vegetation fires only (`type` 0). Static land sources (`type` 2: kilns, industry, flares) are
  persistent at fixed places, so a count of them near the photo mostly says WHERE the photo is,
  which D76 bans as an input; they are counted separately (`static_count_*`) for analysis only.
  Offshore (`type` 3) is dropped.
* Near-real-time files have no `type`; a detection on a 0.01-degree cell that the standard
  archive ever marked static is taken as static, otherwise vegetation.
* Low-confidence detections (`confidence` == 'l', ~14%) are dropped.
* Times: `acq_date` + `acq_time` (HHMM) are UTC.
* A group whose 168 h window is not fully covered by downloaded requests gets NaN (never 0):
  "no file" is not "no fires".

Run:  python -m src.features.fire_features --config configs/fire_features.yaml
"""
from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

RADII_KM = (25, 100, 300)
WINDOWS_H = (24, 72, 168)
EARTH_KM = 6371.0
FEATURES = [f"fire_{s}_{r}km_{w}h" for s in ("count", "frp") for r in RADII_KM for w in WINDOWS_H]
STATIC = [f"static_count_{r}km_168h" for r in RADII_KM]


def load_detections(raw_dir: Path) -> tuple[pd.DataFrame, set[date]]:
    """All downloaded detections (UTC time, lat, lon, frp, type) and the set of days covered."""
    index = raw_dir / "coverage.jsonl"
    entries = [json.loads(line) for line in index.read_text(encoding="utf-8").splitlines() if line.strip()]
    covered: set[date] = set()
    frames = []
    for e in entries:
        start = date.fromisoformat(e["start"])
        covered |= {start + timedelta(days=k) for k in range(e["days"])}
        df = pd.read_csv(e["path"])
        if "type" not in df:                     # NRT files carry no type; inferred below
            df["type"] = np.nan
        frames.append(df[["latitude", "longitude", "acq_date", "acq_time", "confidence", "frp", "type"]])
    d = pd.concat(frames, ignore_index=True).drop_duplicates()
    for c in ("latitude", "longitude", "frp", "acq_time"):   # empty files read as text
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["latitude", "longitude", "acq_time"])
    # NRT detections: static (2) if they sit on a 0.01-degree cell the SP archive ever marked static,
    # else vegetation (0). Static sources are fixed places, so the archive's list transfers.
    cell = (d.latitude.round(2).astype(str) + "," + d.longitude.round(2).astype(str))
    static_cells = set(cell[d["type"] == 2])
    missing = d["type"].isna()
    d.loc[missing, "type"] = np.where(cell[missing].isin(static_cells), 2, 0)
    hhmm = d.acq_time.astype(int).astype(str).str.zfill(4)
    d["t"] = pd.to_datetime(d.acq_date + " " + hhmm.str[:2] + ":" + hhmm.str[2:], utc=True)
    d = d[d.confidence.astype(str) != "l"]
    d = d[d["type"].isin([0, 2])]
    return d.sort_values("t").reset_index(drop=True)[["t", "latitude", "longitude", "frp", "type"]], covered


def haversine_km(lat0: float, lon0: float, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    p0, p, dl = np.radians(lat0), np.radians(lat), np.radians(lon - lon0)
    a = np.sin((p - p0) / 2) ** 2 + np.cos(p0) * np.cos(p) * np.sin(dl / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(a))


def features_at(det: pd.DataFrame, times: np.ndarray, lat: float, lon: float, anchor: pd.Timestamp,
                covered: set[date]) -> dict[str, float]:
    """Fire counts and FRP sums before `anchor`; NaN if the 168 h window is not fully downloaded."""
    start = anchor - pd.Timedelta(hours=max(WINDOWS_H))
    days = {(start + pd.Timedelta(days=k)).date() for k in range(8)} | {anchor.date()}
    if not days <= covered:
        return {k: np.nan for k in FEATURES + STATIC}
    lo, hi = np.searchsorted(times, start.to_datetime64(), "left"), np.searchsorted(times, anchor.to_datetime64(), "left")
    w = det.iloc[lo:hi]
    dist = haversine_km(lat, lon, w.latitude.to_numpy(), w.longitude.to_numpy())
    age_h = (anchor - w.t).dt.total_seconds().to_numpy() / 3600
    veg = (w["type"] == 0).to_numpy()
    frp = w.frp.to_numpy()
    out: dict[str, float] = {}
    for r in RADII_KM:
        near = dist <= r
        for h in WINDOWS_H:
            m = near & veg & (age_h <= h)
            out[f"fire_count_{r}km_{h}h"] = float(m.sum())
            out[f"fire_frp_{r}km_{h}h"] = float(frp[m].sum())
        out[f"static_count_{r}km_168h"] = float((near & ~veg).sum())
    return out


def group_fire_table(cfg: dict, base: dict) -> pd.DataFrame:
    from src.models.improve_levers import group_anchors
    from src.models.photo_baselines import build_table
    g = build_table(base)
    a = group_anchors(base, g)
    det, covered = load_detections(Path(cfg["raw_dir"]))
    times = det.t.to_numpy().astype("datetime64[ns]")
    rows = []
    for r in a.itertuples():
        if pd.isna(r.anchor):
            continue
        anchor = pd.Timestamp(r.anchor).tz_convert("UTC") if pd.Timestamp(r.anchor).tzinfo else pd.Timestamp(r.anchor, tz="UTC")
        rows.append({"source": r.source, "group": r.group, "anchor_utc": anchor.isoformat(),
                     **features_at(det, times, r.weather_cell_lat, r.weather_cell_lon, anchor, covered)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/fire_features.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    base = yaml.safe_load(Path(cfg["baselines_config"]).read_text(encoding="utf-8"))
    t = group_fire_table(cfg, base)
    Path(cfg["output_csv"]).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(cfg["output_csv"], index=False)
    print(f"{len(t)} groups, {int(t[FEATURES[0]].notna().sum())} with full fire coverage -> {cfg['output_csv']}")
    print(t[["fire_count_100km_72h", "fire_count_300km_72h", "fire_frp_300km_72h"]].describe().round(1).to_string())


if __name__ == "__main__":
    main()
