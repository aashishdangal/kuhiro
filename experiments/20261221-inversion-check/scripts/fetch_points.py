"""Fetch hourly 2 m temperature at valley-rim hilltops and the valley floor (D107 check).

ERA5-Land (0.1 deg) from the Open-Meteo archive, elevation downscaling OFF (elevation=nan), so the
values are the model's own grid temperatures. Saved as received under data/raw/weather/inversion_points/
(append-only: an existing file is never refetched or overwritten).
"""
import json
import time
import urllib.request
from pathlib import Path

POINTS = {  # name: (lat, lon), approximate summits / floor
    "valley_floor_kathmandu": (27.700, 85.320),
    "phulchowki": (27.570, 85.400),
    "shivapuri": (27.810, 85.385),
    "nagarkot": (27.715, 85.520),
    "chandragiri": (27.670, 85.200),
}
OUT = Path("data/raw/weather/inversion_points")
OUT.mkdir(parents=True, exist_ok=True)
for name, (lat, lon) in POINTS.items():
    for model in ("era5_land", "era5"):
        path = OUT / f"{name}_{model}_2016-12-01_2026-12-10.json"
        if path.exists():
            continue
        url = ("https://archive-api.open-meteo.com/v1/archive?"
               f"latitude={lat}&longitude={lon}&start_date=2016-12-01&end_date=2026-12-10"
               f"&hourly=temperature_2m&timezone=GMT&elevation=nan&models={model}")
        with urllib.request.urlopen(url, timeout=300) as r:
            body = r.read()
        with path.open("xb") as f:
            f.write(body)
        meta = json.loads(body)
        print(name, model, "grid", meta.get("latitude"), meta.get("longitude"), "elev", meta.get("elevation"),
              "hours", len(meta["hourly"]["time"]))
        time.sleep(2)
