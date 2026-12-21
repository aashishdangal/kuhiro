"""Do AirGradient low-cost sensors over-read in humid air, relative to official monitors nearby? (D111)

Pairs: every low-cost station within MAX_KM of an official monitor (AirNow on OpenAQ, DoENV hourly),
same UTC hour, both > 5 ug/m3. Humidity: Open-Meteo ERA5 relative_humidity_2m at the valley floor
(one point; reanalysis), fetched once to data/raw/weather/humidity_check/ (append-only).
"""
import json, urllib.request
from pathlib import Path
import numpy as np, pandas as pd

MAX_KM = 3.0
RAW = Path("data/raw/weather/humidity_check"); RAW.mkdir(parents=True, exist_ok=True)
f = RAW / "valley_27.70_85.32_rh_2017-01-01_2026-12-14.json"
if not f.exists():
    url = ("https://archive-api.open-meteo.com/v1/archive?latitude=27.70&longitude=85.32&start_date=2017-01-01"
           "&end_date=2026-12-14&hourly=relative_humidity_2m,temperature_2m&timezone=GMT")
    body = urllib.request.urlopen(url, timeout=300).read()
    f.open("xb").write(body)
j = json.loads(f.read_text())
rh = pd.Series(j["hourly"]["relative_humidity_2m"], index=pd.to_datetime(j["hourly"]["time"], utc=True), name="rh")

st = pd.read_csv("data/interim/stations.csv", dtype={"station_id": str})
h = pd.read_csv("data/interim/aq_hourly.csv", dtype={"station_id": str}, usecols=["station_id", "hour_utc", "pm25"])
ds = pd.read_csv("data/interim/doenv_stations.csv", dtype=str)
dh = pd.read_csv("data/interim/aq_doenv_hourly.csv", dtype={"station_id": str}, usecols=["station_id", "hour_utc", "pm25"])
print(ds.columns.tolist())
lat_c = [c for c in ds.columns if "lat" in c.lower()][0]; lon_c = [c for c in ds.columns if "lon" in c.lower()][0]
off = pd.concat([st[st.station_type == "official"][["station_id", "name", "latitude", "longitude"]],
                 ds.rename(columns={lat_c: "latitude", lon_c: "longitude"}).assign(
                     name=lambda d: d.get("station_name", d.station_id))[["station_id", "name", "latitude", "longitude"]]])
off[["latitude", "longitude"]] = off[["latitude", "longitude"]].astype(float)
low = st[st.station_type == "lowcost"]


def km(a, b, c, d):
    a, b, c, d = map(np.radians, (a, b, c, d))
    return 6371 * 2 * np.arcsin(np.sqrt(np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2))


series = pd.concat([h, dh]); series["hour"] = pd.to_datetime(series.hour_utc, utc=True)
series = series[series.pm25 > 5]
pairs = []
for _, L in low.iterrows():
    for _, O in off.iterrows():
        dist = km(L.latitude, L.longitude, O.latitude, O.longitude)
        if dist <= MAX_KM:
            a = series[series.station_id == L.station_id].set_index("hour").pm25
            b = series[series.station_id == O.station_id].set_index("hour").pm25
            m = pd.concat([a.rename("low"), b.rename("off")], axis=1, join="inner")
            m = m[~m.index.duplicated()]
            if len(m) >= 100:
                pairs.append(m.assign(pair=f"{L['name'][:28]} vs {str(O['name'])[:22]}", km=round(dist, 2)))
p = pd.concat(pairs).join(rh, how="inner")
p["ratio"] = p.low / p.off
print(f"{p.pair.nunique()} pairs, {len(p)} matched hours")
print(p.groupby(["pair", "km"]).agg(hours=("ratio", "size"), median_ratio=("ratio", "median"),
      first=("low", lambda s: s.index.min().date()), last=("low", lambda s: s.index.max().date())).to_string())
bins = pd.cut(p.rh, [0, 50, 60, 70, 80, 90, 95, 101])
t = p.groupby(bins, observed=True).agg(hours=("ratio", "size"), median_ratio=("ratio", "median"),
      q25=("ratio", lambda s: s.quantile(.25)), q75=("ratio", lambda s: s.quantile(.75)))
print(t.round(2).to_string())
per = p.groupby(["pair", bins], observed=True).ratio.median().unstack().round(2)
print(per.to_string())
p.to_csv("experiments/20261221-humidity-bias/pairs.csv")
