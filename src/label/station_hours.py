"""All hourly PM2.5 station readings in one table, with the project's exclusions applied (D113).

Used by the low-cost calibration (D112) and the multi-station blend (D113) so both see exactly the
stations and hours the labeller would accept:

  * OpenAQ hourly means (data/interim/aq_hourly.csv): the hour STARTS at `hour_utc`.
  * DoENV hourly (data/interim/aq_doenv_hourly.csv): the hour runs :15 -> :15 UTC (start_utc); it is
    keyed here by `hour_utc` = floor(start_utc), so a moment t falls in key floor(t - 15 min).
  * `excluded_stations` and dated `excluded_windows` from configs/label_station.yaml (D51/D58/D95).
  * The D52 plausibility floor: a reading of exactly 0 is not clean air.
"""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.label.match_all import excluded_sets, excluded_windows, load_config

DOENV_OFFSET = pd.Timedelta(minutes=15)


def km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(h))


def load_stations(root: Path = Path("data")) -> pd.DataFrame:
    st = pd.read_csv(root / "interim/stations.csv", dtype={"station_id": str})
    ds = pd.read_csv(root / "interim/doenv_stations.csv", dtype=str)
    lat = next(c for c in ds.columns if "lat" in c.lower())
    lon = next(c for c in ds.columns if "lon" in c.lower())
    doenv = ds.rename(columns={lat: "latitude", lon: "longitude"}).assign(
        station_type="official", kind="doenv_hourly")[["station_id", "latitude", "longitude", "station_type", "kind"]]
    oaq = st.assign(kind="openaq_hourly")[["station_id", "latitude", "longitude", "station_type", "kind"]]
    out = pd.concat([oaq, doenv], ignore_index=True)
    out[["latitude", "longitude"]] = out[["latitude", "longitude"]].astype(float)
    return out.dropna(subset=["latitude", "longitude"])


def load_readings(config: dict | None = None, root: Path = Path("data")) -> pd.DataFrame:
    """station_id, hour (UTC start of the reading), pm25, kind - exclusions removed."""
    config = config or load_config()
    o = pd.read_csv(root / "interim/aq_hourly.csv", dtype={"station_id": str}, usecols=["station_id", "hour_utc", "pm25"])
    o = o.assign(kind="openaq_hourly", start=pd.to_datetime(o.hour_utc, utc=True))
    d = pd.read_csv(root / "interim/aq_doenv_hourly.csv", dtype={"station_id": str},
                    usecols=["station_id", "hour_utc", "start_utc", "pm25"])
    d = d.assign(kind="doenv_hourly", start=pd.to_datetime(d.start_utc, utc=True))
    r = pd.concat([o, d[o.columns]], ignore_index=True)
    r = r[r.pm25 > 0]
    ids, _ = excluded_sets(config)
    r = r[~r.station_id.isin(ids)]
    for sid, start, end in excluded_windows(config):
        end_ts = pd.Timestamp(end) if end else pd.Timestamp.max.tz_localize("UTC")
        hit = (r.station_id == sid) & (r.start + timedelta(hours=1) > pd.Timestamp(start)) & (r.start < end_ts)
        r = r[~hit]
    r["hour"] = pd.to_datetime(r.hour_utc, utc=True)
    return r[["station_id", "hour", "pm25", "kind"]].drop_duplicates(["station_id", "hour", "kind"])


def reading_key(moment: pd.Series, kind: str) -> pd.Series:
    """The `hour` key of the reading that covers each UTC moment, for one source kind."""
    return (moment - DOENV_OFFSET).dt.floor("h") if kind == "doenv_hourly" else moment.dt.floor("h")
