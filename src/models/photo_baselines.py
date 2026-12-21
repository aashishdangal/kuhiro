"""Step 3: do haze features add anything beyond weather and time? (D79)

Four models, same rows, same month-block folds (D78), out-of-fold predictions only:
  month_hour_mean   mean log PM2.5 for the (month, hour) cell, falling back to month, then all
  weather_xgb       weather + cyclic month/hour                  <- the bar to beat
  haze_only_xgb     haze features alone                          (photo only: no weather, no time; D99)
  haze_time_xgb     haze features + cyclic month/hour            (ablation: no weather)
  haze_weather_xgb  haze features + weather + cyclic month/hour  <- the photo model
Target ln(1 + PM2.5); predictions are back-transformed with Duan's smearing factor (mean of
exp(training residual)) fitted per fold, and every metric is in ug/m3.

One row per label group: haze features are the MEDIAN over the group's photos (robust to one
odd frame), weather the MEAN (inputs may be averaged; labels never are). News groups have no
hour and no position: their weather is the local-day mean at the valley-centre cell, matching
their day-mean label, and their hour features are missing (XGBoost handles missing values).

Groups without weather are dropped for every model alike, so the comparison is fair.
The own test set is not touched here (step 4).

Run:  python -m src.models.photo_baselines --config configs/photo_baselines.yaml
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from xgboost import XGBRegressor

from src.features.haze import FEATURE_COLUMNS as HAZE
from src.label.match_weather import load_cache
from src.models.dataset import WEATHER_FEATURES
from src.models.feature_policy import check_features
from src.models.pool import NPT, load_pool
from src.models.splits import train_mask

TIME = ["month_sin", "month_cos", "hour_sin", "hour_cos"]
MODELS = {
    "weather_xgb": WEATHER_FEATURES + TIME,
    "haze_only_xgb": HAZE,
    "haze_time_xgb": HAZE + TIME,
    "haze_weather_xgb": HAZE + WEATHER_FEATURES + TIME,
}
for _features in MODELS.values():
    check_features(_features)
BASELINE = "weather_xgb"


def local_day_hours(day) -> list[datetime]:
    """The whole UTC hours whose Nepal-local time falls on `day` (24 of them).

    Cached weather is keyed by whole UTC hours, but Nepal midnight is 18:15 UTC (the
    45-minute trap): stepping from local midnight converted to UTC would hit 18:15, 19:15...
    and match nothing.
    """
    start = (datetime(day.year, day.month, day.day, tzinfo=timezone.utc) - NPT).replace(minute=0)
    span = (start + timedelta(hours=i) for i in range(26))
    return [h for h in span if (h + NPT).date() == day]


def news_day_weather(cache_dir: Path, cell: tuple[float, float], days: list) -> pd.DataFrame:
    """Local-day weather at one cell: means of hourly values, plus the 24 h derived columns."""
    cache, _ = load_cache(cache_dir)
    series = cache.get(tuple(cell), {})
    rows = []
    for day in days:
        hours = [series[h] for h in local_day_hours(day) if h in series]
        if len(hours) < 20:
            continue                                        # incomplete day: no row, never imputed
        h = pd.DataFrame(hours).apply(pd.to_numeric, errors="coerce")
        row = {c: h[c].mean() for c in h.columns if c in WEATHER_FEATURES}
        row["dew_point_depression_c"] = (h.temperature_2m - h.dew_point_2m).mean()
        row["wind_speed_mean_24h_kmh"] = h.wind_speed_10m.mean()
        row["temp_range_24h_c"] = h.temperature_2m.max() - h.temperature_2m.min()
        row["precip_sum_24h_mm"] = h.precipitation.sum()
        rows.append({"day": day, **row})
    return pd.DataFrame(rows)


def build_table(cfg: dict) -> pd.DataFrame:
    """One row per label group with label, split role/fold, haze medians and weather means."""
    pool = load_pool()
    haze = pd.read_csv(cfg["haze_features"], dtype={"image_id": str})[["image_id"] + HAZE]
    w = pd.read_csv(cfg["weather"], dtype={"photo_id": str, "no_weather_reason": str})
    w = w[w.no_weather_reason.isna()][["photo_id"] + WEATHER_FEATURES].rename(columns={"photo_id": "image_id"})
    photos = pool.merge(haze, on="image_id", how="left").merge(w, on="image_id", how="left")

    agg = {c: "median" for c in HAZE} | {c: "mean" for c in WEATHER_FEATURES}
    agg |= {"day": "first", "local": "first", "pm25": "first", "tier": "first", "mount": "first"}
    g = photos.groupby(["source", "group"], as_index=False).agg(agg)

    news = g.source == "news"
    if news.any():
        nw = news_day_weather(Path(cfg["weather_cache"]), cfg["news_weather_cell"], sorted(g.loc[news, "day"].unique()))
        filled = g.loc[news, ["day"]].merge(nw, on="day", how="left")
        g.loc[news, WEATHER_FEATURES] = filled[WEATHER_FEATURES].to_numpy()

    month = g.local.dt.month
    hour = g.local.dt.hour.where(~news)                      # news has a date only
    g["month"], g["hour"] = month, hour
    g["month_sin"], g["month_cos"] = np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)
    g["hour_sin"], g["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    g["log_pm25"] = np.log1p(g.pm25)

    split = pd.read_csv(cfg["split"], dtype={"group": str})[["source", "group", "role", "fold"]]
    g = g.merge(split, on=["source", "group"], how="left")
    g["day"] = pd.to_datetime(g.day).dt.date
    return g


def month_hour_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Mean log target per (month, hour); fall back to month, then the overall mean."""
    overall = train.log_pm25.mean()
    by_month = train.groupby("month").log_pm25.mean()
    by_mh = train.groupby(["month", "hour"]).log_pm25.mean()
    out = []
    for m, h in zip(test.month, test.hour):
        if not math.isnan(h) and (m, h) in by_mh.index:
            out.append(by_mh[(m, h)])
        else:
            out.append(by_month.get(m, overall))
    return np.array(out)


def smear(train_true_log: np.ndarray, train_pred_log: np.ndarray) -> float:
    return float(np.mean(np.exp(train_true_log - train_pred_log)))


def to_ugm3(pred_log: np.ndarray, factor: float) -> np.ndarray:
    return np.maximum(0.0, (np.exp(pred_log) - 1.0) * factor)


def fit_xgb_weather(tr: pd.DataFrame, va: pd.DataFrame, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """The weather-only bar on one fold: log-scale predictions for the training and validation rows."""
    feats = MODELS[BASELINE]
    model = XGBRegressor(**cfg["xgboost"], random_state=cfg["seed"], n_jobs=4).fit(tr[feats], tr.log_pm25)
    return model.predict(tr[feats]), model.predict(va[feats])


def cross_validate(g: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Out-of-fold predictions (ug/m3) for every model, one row per training group."""
    rows = []
    for k in sorted(g.fold.dropna().unique()):
        k = int(k)
        tr = g[train_mask(g, k, cfg["cv_gap_days"])]
        va = g[g.fold == k]
        out = va[["source", "group", "day", "fold", "tier", "mount", "pm25"]].copy()
        p_tr = month_hour_predict(tr, tr)
        out["month_hour_mean"] = to_ugm3(month_hour_predict(tr, va), smear(tr.log_pm25.to_numpy(), p_tr))
        for name, feats in MODELS.items():
            model = XGBRegressor(**cfg["xgboost"], random_state=cfg["seed"], n_jobs=4)
            model.fit(tr[feats], tr.log_pm25)
            factor = smear(tr.log_pm25.to_numpy(), model.predict(tr[feats]))
            out[name] = to_ugm3(model.predict(va[feats]), factor)
        rows.append(out)
    return pd.concat(rows, ignore_index=True)


def scores(true: pd.Series, pred: pd.Series) -> dict:
    err = pred - true
    ss = float(((true - true.mean()) ** 2).sum())
    return {"n": int(len(true)), "mae": round(float(err.abs().mean()), 2),
            "rmse": round(float(np.sqrt((err ** 2).mean())), 2),
            "r2": round(1 - float((err ** 2).sum()) / ss, 3) if ss > 0 else None,
            "spearman": round(float(spearmanr(true, pred).statistic), 3) if len(true) > 2 else None}


def breakdown(oof: pd.DataFrame, cfg: dict) -> dict:
    names = ["month_hour_mean"] + list(MODELS)
    oof = oof.assign(
        resolution=np.where(oof.tier == "W", "daily (W)", "sub-daily (A-L)"),
        pm_band=pd.cut(oof.pm25, [0, 35.5, 55.5, cfg["high_pm"], 1e9],
                       labels=["<35", "35-55", f"55-{cfg['high_pm']}", f">={cfg['high_pm']}"], right=False),
    )
    out = {"all": {m: scores(oof.pm25, oof[m]) for m in names}}
    for col in ["resolution", "source", "tier", "mount", "pm_band", "fold"]:
        out[col] = {str(v): {m: scores(s.pm25, s[m]) for m in names}
                    for v, s in oof.groupby(col, observed=True) if len(s) >= 5}
    return out


def day_bootstrap(oof: pd.DataFrame, a: str, b: str, mask: pd.Series | None = None,
                  n_boot: int = 2000, seed: int = 0) -> dict:
    """MAE(a) - MAE(b) with a 95% interval from resampling whole DAYS with replacement.

    Days, not groups: groups on the same day share one smog episode, so resampling groups
    would pretend they are independent and give an interval that is too narrow.
    Positive = model b has the lower error.
    """
    d = oof if mask is None else oof[mask]
    diff = ((d[a] - d.pm25).abs() - (d[b] - d.pm25).abs()).to_numpy()
    days = d.day.astype(str).to_numpy()
    uniq = np.unique(days)
    rows_of = {u: np.flatnonzero(days == u) for u in uniq}
    rng = np.random.default_rng(seed)
    boots = [diff[np.concatenate([rows_of[u] for u in rng.choice(uniq, len(uniq))])].mean()
             for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n_groups": int(len(d)), "n_days": int(len(uniq)), "mae_difference": round(float(diff.mean()), 2),
            "ci95": [round(float(lo), 2), round(float(hi), 2)], "excludes_zero": bool(lo > 0 or hi < 0)}


def comparisons(oof: pd.DataFrame, seed: int) -> dict:
    """The contrasts the paper needs, each with a day-bootstrap interval."""
    sub = oof.tier != "W"
    return {
        "photo_adds_to_weather (weather - haze_weather)": day_bootstrap(oof, BASELINE, "haze_weather_xgb", seed=seed),
        "photo_only_beats_calendar (month_hour - haze_only)": day_bootstrap(oof, "month_hour_mean", "haze_only_xgb", seed=seed),
        "weather_beats_photo_only (haze_only - weather)": day_bootstrap(oof, "haze_only_xgb", BASELINE, seed=seed),
        "photo_beats_calendar (month_hour - haze_time)": day_bootstrap(oof, "month_hour_mean", "haze_time_xgb", seed=seed),
        "weather_beats_calendar (month_hour - weather)": day_bootstrap(oof, "month_hour_mean", BASELINE, seed=seed),
        "sub_daily: weather - haze_weather": day_bootstrap(oof, BASELINE, "haze_weather_xgb", sub, seed=seed),
        "windscreen: weather - haze_weather": day_bootstrap(oof, BASELINE, "haze_weather_xgb", oof["mount"] == "windscreen", seed=seed),
        "glass_free: weather - haze_weather": day_bootstrap(oof, BASELINE, "haze_weather_xgb", oof["mount"].isin(["handheld", "outside"]), seed=seed),
    }


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def main() -> None:
    ap = argparse.ArgumentParser(description="Baselines vs haze features, month-block CV.")
    ap.add_argument("--config", default="configs/photo_baselines.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    g = build_table(cfg)
    train = g[g.role == "train"]
    usable = train.dropna(subset=["relative_humidity_2m"])
    dropped = train[train.relative_humidity_2m.isna()].source.value_counts().to_dict()
    print(f"training groups {len(train)}, with weather {len(usable)}, dropped (no weather): {dropped}")
    oof = cross_validate(usable, cfg)
    res = breakdown(oof, cfg)
    contrasts = comparisons(oof, cfg["seed"])

    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(a.config, out / "config.yaml")
    oof.to_csv(out / "oof_predictions.csv", index=False)
    meta = {"git_commit": git_commit(), "seed": cfg["seed"], "target": "log1p(pm25), Duan smearing per fold",
            "groups_used": len(usable), "groups_dropped_no_weather": dropped,
            "features": {m: f for m, f in MODELS.items()}, "results": res,
            "comparisons_day_bootstrap": contrasts}
    (out / "metrics.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"\n{'model':18s} {'MAE':>6s} {'RMSE':>6s} {'R2':>6s} {'rho':>6s}   (out-of-fold, n={len(oof)})")
    for m, s in res["all"].items():
        print(f"{m:18s} {s['mae']:6.2f} {s['rmse']:6.2f} {s['r2']:6.3f} {s['spearman']:6.3f}")
    for col in ["resolution", "source", "mount", "pm_band", "fold"]:
        print(f"\nMAE by {col}:")
        for v, ms in res[col].items():
            line = "  ".join(f"{m.split('_')[0][:5]}={s['mae']:.1f}" for m, s in ms.items())
            print(f"  {v:18s} n={next(iter(ms.values()))['n']:3d}  {line}")
    print("\nMAE difference, 95% interval from resampling days (positive = second model better):")
    for name, c in contrasts.items():
        flag = "real" if c["excludes_zero"] else "not established"
        print(f"  {name:48s} {c['mae_difference']:6.2f}  [{c['ci95'][0]:.2f}, {c['ci95'][1]:.2f}]  {flag}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
