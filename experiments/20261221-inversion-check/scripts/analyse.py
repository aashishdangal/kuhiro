"""Does ridge-minus-valley temperature explain winter PM2.5 or the weather model's winter error? (D107)"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

RAW = Path("data/raw/weather/inversion_points")


def series(name, model):
    j = json.loads((RAW / f"{name}_{model}_2016-12-01_2026-12-10.json").read_text())
    return pd.Series(j["hourly"]["temperature_2m"], index=pd.to_datetime(j["hourly"]["time"], utc=True))


o = pd.read_csv("experiments/20261221-improve-levers/oof_official_layout.csv", dtype={"group": str}, parse_dates=["day"])
fire = pd.read_csv("data/interim/fire_features.csv", dtype={"group": str})[["source", "group", "anchor_utc"]]
o = o.merge(fire, on=["source", "group"])
o["anchor"] = pd.to_datetime(o.anchor_utc, utc=True).dt.floor("h")
w = pd.read_csv("data/processed/weather.csv", dtype={"photo_id": str}, usecols=["photo_id", "weather_cell_lat", "weather_cell_lon", "temp_range_24h_c"])
from src.models.pool import load_pool
pool = load_pool()[["image_id", "source", "group"]]
cells = pool.merge(w.rename(columns={"photo_id": "image_id"}), on="image_id").groupby(["source", "group"]).first().reset_index()
o = o.merge(cells[["source", "group", "weather_cell_lat", "weather_cell_lon", "temp_range_24h_c"]], on=["source", "group"], how="left")
valley = o.weather_cell_lat.between(27.60, 27.80) & o.weather_cell_lon.between(85.20, 85.45) | (o.source == "news")
o = o[valley].copy()
o["month"] = o.day.dt.month
o["resid_weather"] = o.pm25 - o.weather_xgb
o["resid_ens"] = o.pm25 - o.ens_weather_cnn

out = {}
for model in ("era5_land", "era5"):
    floor = series("valley_floor_kathmandu", model)
    for ridge in ("phulchowki", "shivapuri", "nagarkot", "chandragiri"):
        d = series(ridge, model) - floor
        d72 = d.rolling(72, min_periods=60).mean()
        dmax = d.rolling(24, min_periods=20).max()          # strongest inversion in the last night
        for label, s in (("now", d), ("mean72h", d72), ("max24h", dmax)):
            o[f"x"] = s.reindex(o.anchor).to_numpy()
            for season, m in (("winter Dec-Feb", o.month.isin([12, 1, 2])), ("all valley", o.month > 0)):
                v = o[m].dropna(subset=["x"])
                key = f"{model} {ridge} {label} | {season}"
                out[key] = {"n": len(v),
                            "rho_pm": round(spearmanr(v.x, v.pm25).statistic, 3),
                            "rho_weather_error": round(spearmanr(v.x, v.resid_weather).statistic, 3),
                            "rho_ens_error": round(spearmanr(v.x, v.resid_ens).statistic, 3),
                            "rho_temp_range": round(spearmanr(v.x, v.temp_range_24h_c).statistic, 3)}
Path("experiments/20261221-inversion-check/check.json").write_text(json.dumps(out, indent=1))
t = pd.DataFrame(out).T
print(t[t.index.str.contains("winter")].sort_values("rho_weather_error", key=abs, ascending=False).head(12).to_string())
print(t[t.index.str.contains("all valley") & t.index.str.contains("phulchowki")].to_string())
