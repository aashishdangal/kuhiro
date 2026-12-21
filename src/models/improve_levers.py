"""Three cheap levers on the error, tested over the D98 fold layouts (D102).

Lever 3  trailing weather: pollution accumulates over days, but the weather inputs so far
         describe only the photo's hour (plus centred 24 h surrogates). Added: windows that
         END at the photo's hour, 24/48/72 h long - mean wind, calm hours, rain total, hours
         since the last rain, mean humidity, mean cloud, and the 24 h pressure change.
         Only hours at or before the photo: nothing from after the moment being estimated.
Lever 4  ensembles: a fixed 50/50 average, never tuned (tuning a weight on the folds that
         report the score would flatter it). Weather + photo model, plus a CONTROL that
         averages five weather-only models with different seeds - if the photo ensemble beats
         weather only as much as the control does, the gain is variance reduction, not photo.
         The CNN exists on the official layout only, so weather + CNN is scored there alone.
Lever 5  tier weighting: tier W labels are daily means (~15 ug/m3 substitution error, D80).
         Trained with W at weight 1 (as before), 0.5 and 0. Judged on sub-daily groups only,
         because a pooled MAE across tiers is meaningless (D53).

Same groups, XGBoost settings, seed, 1-day CV gap, log target and per-fold Duan smearing as
experiments/20261219-photo-baselines-v3; layout 0 = the official folds, so its weather_xgb and
haze_weather_xgb reproduce that run. Nothing in data/ is written.

Run:  python -m src.models.improve_levers --config configs/improve_levers.yaml
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from src.features.haze import FEATURE_COLUMNS as HAZE
from src.label.match_weather import load_cache
from src.models.dataset import WEATHER_FEATURES
from src.models.feature_policy import check_features
from src.models.layout_repeats import relayout
from src.models.photo_baselines import (TIME, build_table, day_bootstrap, git_commit, local_day_hours,
                                        month_hour_predict, scores, smear, to_ugm3)
from src.models.pool import load_pool
from src.models.splits import train_mask

WINDOWS = (24, 48, 72)
CALM_KMH = 5.0          # below ~1.4 m/s at 10 m: the air is not being exchanged
RAIN_MM = 0.1           # an hour counts as rainy at or above this
MIN_COVERAGE = 0.9      # a window with fewer cached hours than this share is missing, never filled

LAG = [f"{v}_{L}h" for L in WINDOWS for v in ("wind_mean", "calm_hours", "rain_sum", "rh_mean", "cloud_mean")]
LAG += ["hours_since_rain", "pressure_change_24h_hpa"]
check_features(LAG)


def _num(row: dict, key: str) -> float:
    text = (row.get(key) or "").strip()
    return float(text) if text else np.nan


def trailing_features(series: dict[datetime, dict], anchor: datetime) -> dict[str, float]:
    """Windows ending at `anchor` (inclusive), from cached hours only; thin windows stay NaN."""
    hours = [anchor - timedelta(hours=h) for h in range(max(WINDOWS))]
    rows = [series.get(h) for h in hours]                     # index 0 = the anchor hour
    out: dict[str, float] = {}
    for L in WINDOWS:
        got = [r for r in rows[:L] if r is not None]
        if len(got) < MIN_COVERAGE * L:
            out |= {f"{v}_{L}h": np.nan for v in ("wind_mean", "calm_hours", "rain_sum", "rh_mean", "cloud_mean")}
            continue
        wind = np.array([_num(r, "wind_speed_10m") for r in got])
        rain = np.array([_num(r, "precipitation") for r in got])
        out[f"wind_mean_{L}h"] = float(np.nanmean(wind))
        out[f"calm_hours_{L}h"] = float(np.nansum(wind < CALM_KMH) * L / len(got))   # scaled to a full window
        out[f"rain_sum_{L}h"] = float(np.nansum(rain) * L / len(got))
        out[f"rh_mean_{L}h"] = float(np.nanmean([_num(r, "relative_humidity_2m") for r in got]))
        out[f"cloud_mean_{L}h"] = float(np.nanmean([_num(r, "cloud_cover") for r in got]))
    # hours since rain: first rainy hour walking back; censored at the longest window
    since = np.nan
    for i, r in enumerate(rows):
        if r is None:
            break                                              # a gap: do not guess past it
        if _num(r, "precipitation") >= RAIN_MM:
            since = float(i)
            break
    else:
        since = float(max(WINDOWS))
    out["hours_since_rain"] = since
    now, before = rows[0], series.get(anchor - timedelta(hours=24))
    out["pressure_change_24h_hpa"] = (_num(now, "pressure_msl") - _num(before, "pressure_msl")
                                      if now is not None and before is not None else np.nan)
    return out


def group_anchors(cfg: dict, g: pd.DataFrame) -> pd.DataFrame:
    """(source, group) -> weather cell and anchor hour (UTC).

    Photo groups: the cell and matched hour of the group's first photo with weather.
    News groups (day-mean labels, no hour): the valley-centre cell at the last whole UTC hour
    of the Nepal-local day, so the windows cover that day and the days before it.
    """
    w = pd.read_csv(cfg["weather"], dtype={"photo_id": str, "no_weather_reason": str},
                    usecols=["photo_id", "no_weather_reason", "weather_cell_lat", "weather_cell_lon", "weather_time_utc"])
    w = w[w.no_weather_reason.isna()].rename(columns={"photo_id": "image_id"})
    pool = load_pool()[["image_id", "source", "group"]]
    a = pool.merge(w, on="image_id").sort_values("image_id").groupby(["source", "group"], as_index=False).first()
    a["anchor"] = pd.to_datetime(a.weather_time_utc, utc=True).dt.to_pydatetime()
    a = a[["source", "group", "weather_cell_lat", "weather_cell_lon", "anchor"]]

    news = g[g.source == "news"][["source", "group", "day"]]
    if len(news):
        lat, lon = cfg["news_weather_cell"]
        n = news.assign(weather_cell_lat=lat, weather_cell_lon=lon,
                        anchor=[local_day_hours(d)[-1] for d in news.day]).drop(columns="day")
        a = pd.concat([a[a.source != "news"], n], ignore_index=True)
    return a


def add_lag_features(cfg: dict, g: pd.DataFrame) -> pd.DataFrame:
    cache, _ = load_cache(Path(cfg["weather_cache"]))
    a = group_anchors(cfg, g)
    feats = [trailing_features(cache.get((r.weather_cell_lat, r.weather_cell_lon), {}), r.anchor)
             if pd.notna(r.anchor) else {k: np.nan for k in LAG} for r in a.itertuples()]
    a = pd.concat([a[["source", "group"]].reset_index(drop=True), pd.DataFrame(feats)], axis=1)
    return g.merge(a, on=["source", "group"], how="left")


# name -> (features, weight of tier W, xgboost seed offset)
WEATHER = WEATHER_FEATURES + TIME
MODELS: dict[str, tuple[list[str], float, int]] = {
    "weather_xgb": (WEATHER, 1.0, 0),
    "haze_weather_xgb": (HAZE + WEATHER, 1.0, 0),
    "weather_lag_xgb": (WEATHER + LAG, 1.0, 0),
    "haze_weather_lag_xgb": (HAZE + WEATHER + LAG, 1.0, 0),
    "weather_xgb_w05": (WEATHER, 0.5, 0),
    "weather_xgb_w0": (WEATHER, 0.0, 0),
    "haze_weather_xgb_w0": (HAZE + WEATHER, 0.0, 0),
    "weather_lag_xgb_w0": (WEATHER + LAG, 0.0, 0),
    "haze_weather_lag_xgb_w0": (HAZE + WEATHER + LAG, 0.0, 0),
}
BAG = [f"weather_xgb_s{i}" for i in range(1, 5)]   # + weather_xgb itself = a 5-seed weather bag
for i, name in enumerate(BAG, start=1):
    MODELS[name] = (WEATHER, 1.0, i)
for _f, _w, _s in MODELS.values():
    check_features(_f)

ENSEMBLES = {
    "ens_weather_haze": ["weather_xgb", "haze_weather_xgb"],
    "ens_weather_lag_haze_lag": ["weather_lag_xgb", "haze_weather_lag_xgb"],
    "ens_weather_bag5": ["weather_xgb"] + BAG,                       # the control: no photo
    "ens_weather_xgb_rf": ["weather_xgb", "weather_rf"],             # control: two learners, no photo
}


def fit_predict(tr: pd.DataFrame, va: pd.DataFrame, feats: list[str], w_weight: float, seed: int,
                xgb: dict) -> np.ndarray:
    weight = np.where(tr.tier == "W", w_weight, 1.0)
    keep = weight > 0
    tr, weight = tr[keep], weight[keep]
    model = XGBRegressor(**xgb, random_state=seed, n_jobs=4).fit(tr[feats], tr.log_pm25, sample_weight=weight)
    factor = smear(tr.log_pm25.to_numpy(), model.predict(tr[feats]))
    return to_ugm3(model.predict(va[feats]), factor)


def fit_rf(tr: pd.DataFrame, va: pd.DataFrame, feats: list[str], seed: int) -> np.ndarray:
    """A second, different weather-only learner, for the ensemble control (fixed settings)."""
    model = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.5,
                                  random_state=seed, n_jobs=4).fit(tr[feats], tr.log_pm25)
    factor = smear(tr.log_pm25.to_numpy(), model.predict(tr[feats]))
    return to_ugm3(model.predict(va[feats]), factor)


def fit_weather_mlp(tr: pd.DataFrame, va: pd.DataFrame, seed: int, n_seeds: int = 3) -> np.ndarray:
    """The CNN's own head with no image: weather + time -> Linear(256) GELU Dropout Linear.

    Same loss (SmoothL1, beta 0.5), optimiser (AdamW, one-cycle, head lr 1e-3, wd 1e-4),
    10 epochs of 4 draws per group, batch 32, standardisation with missing -> 0, and seed
    averaging, as src/models/finetune.py. Its job is to be the control for the CNN ensemble:
    a second weather learner of the same KIND as the CNN, minus the pixels.
    """
    import torch
    from torch import nn
    feats = WEATHER
    mu, sd = tr[feats].mean(), tr[feats].std().replace(0, 1)
    # Clipped at +-5 sd: one validation hour has precipitation 48 sd above the training range,
    # and a linear layer extrapolates that into absurd PM2.5 (MAE 921 unclipped). Trees are immune.
    # (Not in finetune.py; there the image features dominate the head.)
    xtr = torch.tensor(((tr[feats] - mu) / sd).clip(-5, 5).fillna(0.0).to_numpy(), dtype=torch.float32)
    xva = torch.tensor(((va[feats] - mu) / sd).clip(-5, 5).fillna(0.0).to_numpy(), dtype=torch.float32)
    ytr = torch.tensor(tr.log_pm25.to_numpy(), dtype=torch.float32)
    preds_tr, preds_va = [], []
    for s in range(n_seeds):
        torch.manual_seed(seed + s)
        net = nn.Sequential(nn.Linear(len(feats), 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        steps_per_epoch, epochs = (len(tr) * 4) // 32, 10
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps_per_epoch * epochs, pct_start=0.1)
        loss_fn = nn.SmoothL1Loss(beta=0.5)
        gen = torch.Generator().manual_seed(seed + s)
        net.train()
        for _ in range(epochs * steps_per_epoch):
            idx = torch.randint(0, len(tr), (32,), generator=gen)
            loss = loss_fn(net(xtr[idx]).squeeze(1), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            preds_tr.append(net(xtr).squeeze(1).numpy())
            preds_va.append(net(xva).squeeze(1).numpy())
    # average the per-seed ug/m3 predictions, like the CNN seed average
    out = [to_ugm3(pv, smear(tr.log_pm25.to_numpy(), pt)) for pt, pv in zip(preds_tr, preds_va)]
    return np.mean(out, axis=0)


def mlp_oof(g: pd.DataFrame, cfg: dict) -> pd.Series:
    parts = []
    for k in sorted(g.fold.dropna().unique()):
        k = int(k)
        tr, va = g[train_mask(g, k, cfg["cv_gap_days"])], g[g.fold == k]
        parts.append(pd.Series(fit_weather_mlp(tr, va, cfg["seed"] + k), index=pd.MultiIndex.from_frame(va[["source", "group"]])))
    return pd.concat(parts).rename("weather_mlp")


def cross_validate(g: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rows = []
    for k in sorted(g.fold.dropna().unique()):
        k = int(k)
        tr = g[train_mask(g, k, cfg["cv_gap_days"])]
        va = g[g.fold == k]
        out = va[["source", "group", "day", "fold", "tier", "mount", "pm25"]].copy()
        out["month_hour_mean"] = to_ugm3(month_hour_predict(tr, va),
                                         smear(tr.log_pm25.to_numpy(), month_hour_predict(tr, tr)))
        for name, (feats, w_weight, s) in MODELS.items():
            out[name] = fit_predict(tr, va, feats, w_weight, cfg["seed"] + s, cfg["xgboost"])
        out["weather_rf"] = fit_rf(tr, va, WEATHER, cfg["seed"])
        rows.append(out)
    oof = pd.concat(rows, ignore_index=True)
    for name, members in ENSEMBLES.items():
        oof[name] = oof[members].mean(axis=1)
    return oof


SUBSETS = {"all": lambda o: pd.Series(True, index=o.index),
           "sub_daily": lambda o: o.tier != "W",
           "tier_AB": lambda o: o.tier.isin(["A", "B"]),
           "glass_free": lambda o: o["mount"].isin(["handheld", "outside"]),
           "pm_ge_100": lambda o: o.pm25 >= 100}

# (a, b): MAE(a) - MAE(b), positive = b better. Each answers one question.
CONTRASTS = {
    "L3 lag helps weather": ("weather_xgb", "weather_lag_xgb"),
    "L3 photo adds to weather+lag": ("weather_lag_xgb", "haze_weather_lag_xgb"),
    "L4 ensemble weather+haze vs weather": ("weather_xgb", "ens_weather_haze"),
    "L4 control: weather bag vs weather": ("weather_xgb", "ens_weather_bag5"),
    "L4 photo ensemble vs weather bag": ("ens_weather_bag5", "ens_weather_haze"),
    "L4 control: weather xgb+rf vs weather": ("weather_xgb", "ens_weather_xgb_rf"),
    "L5 drop W (weather)": ("weather_xgb", "weather_xgb_w0"),
    "L5 half W (weather)": ("weather_xgb", "weather_xgb_w05"),
    "L5 photo adds, W dropped": ("weather_xgb_w0", "haze_weather_xgb_w0"),
    "combined: weather -> weather+lag, W dropped": ("weather_xgb", "weather_lag_xgb_w0"),
    "combined: photo adds (lag, W dropped)": ("weather_lag_xgb_w0", "haze_weather_lag_xgb_w0"),
}


def contrasts(oof: pd.DataFrame, seed: int, subsets: dict = SUBSETS) -> dict:
    return {c: {s: day_bootstrap(oof, a, b, f(oof), seed=seed) for s, f in subsets.items()}
            for c, (a, b) in CONTRASTS.items()}


def cnn_official(oof0: pd.DataFrame, cfg: dict) -> dict:
    """Official layout only: weather XGBoost + seed-averaged CNNs, 50/50.

    Two CNNs: photo+weather, and photo ONLY (no weather, no time). The photo-only ensemble is
    the clean test: its second member has no weather, so any gain over the weather-only
    controls (5-seed bag, XGBoost + random forest) is information from the pixels.
    """
    def seed_avg(paths: list[str], col: str, name: str) -> pd.Series:
        preds = [pd.read_csv(p, dtype={"group": str}).set_index(["source", "group"])[col] for p in paths]
        return pd.concat(preds, axis=1).mean(axis=1).rename(name)

    cnn = seed_avg(cfg["cnn_oof"], "cnn_pretrained_photo_weather", "cnn_photo_weather")
    cnn_p = seed_avg(cfg["cnn_photo_oof"], "cnn_pretrained_photo", "cnn_photo_only")
    o = oof0.merge(pd.concat([cnn, cnn_p, cfg["mlp"]], axis=1).reset_index(), on=["source", "group"], how="inner")
    o["ens_weather_mlp"] = o[["weather_xgb", "weather_mlp"]].mean(axis=1)
    o["ens_weather_cnn"] = o[["weather_xgb", "cnn_photo_weather"]].mean(axis=1)
    o["ens_weather_cnn_photo"] = o[["weather_xgb", "cnn_photo_only"]].mean(axis=1)
    o["ens_weather_lag_cnn"] = o[["weather_lag_xgb", "cnn_photo_weather"]].mean(axis=1)
    names = ["weather_xgb", "weather_rf", "weather_mlp", "ens_weather_bag5", "ens_weather_xgb_rf",
             "ens_weather_mlp", "weather_lag_xgb",
             "cnn_photo_weather", "cnn_photo_only", "ens_weather_cnn", "ens_weather_cnn_photo", "ens_weather_lag_cnn"]
    pairs = {"weather vs ens weather+CNN": ("weather_xgb", "ens_weather_cnn"),
             "weather bag vs ens weather+CNN": ("ens_weather_bag5", "ens_weather_cnn"),
             "weather xgb+rf vs ens weather+CNN": ("ens_weather_xgb_rf", "ens_weather_cnn"),
             "weather vs ens weather+photo-only CNN": ("weather_xgb", "ens_weather_cnn_photo"),
             "weather xgb+rf vs ens weather+photo-only CNN": ("ens_weather_xgb_rf", "ens_weather_cnn_photo"),
             "weather+lag vs ens weather+lag+CNN": ("weather_lag_xgb", "ens_weather_lag_cnn"),
             "KEY weather xgb+MLP (no image) vs ens weather+CNN": ("ens_weather_mlp", "ens_weather_cnn"),
             "weather vs ens weather xgb+MLP (no image)": ("weather_xgb", "ens_weather_mlp")}
    return {"table": o, "n": len(o),
            "mae": {s: {m: scores(o[f(o)].pm25, o[f(o)][m])["mae"] for m in names} for s, f in SUBSETS.items()},
            "contrasts": {c: {s: day_bootstrap(o, a, b, f(o), seed=cfg["seed"]) for s, f in SUBSETS.items()}
                          for c, (a, b) in pairs.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description="Levers 3-5: trailing weather, ensembles, tier weighting.")
    ap.add_argument("--config", default="configs/improve_levers.yaml")
    ap.add_argument("--layouts", type=int, help="override n_layouts (e.g. 1 for a quick check)")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    base = yaml.safe_load(Path(cfg["baselines_config"]).read_text(encoding="utf-8"))
    n_layouts = a.layouts or cfg["n_layouts"]

    g = build_table(base)
    g = g[g.role == "train"].dropna(subset=["relative_humidity_2m"]).reset_index(drop=True)
    if cfg.get("frozen_groups"):
        # Same groups as the runs being compared (D102): new weather days must not add rows mid-study.
        keep = pd.read_csv(cfg["frozen_groups"], dtype={"group": str})[["source", "group"]]
        before = len(g)
        g = g.merge(keep, on=["source", "group"]).reset_index(drop=True)
        print(f"frozen to {len(g)} groups from {cfg['frozen_groups']} (was {before})")
    g = add_lag_features(base, g)
    coverage = {c: int(g[c].notna().sum()) for c in LAG}
    print(f"groups {len(g)}; lag coverage: " + ", ".join(f"{c} {n}" for c, n in coverage.items()))

    seeds = [None] + [cfg["layout_seed"] + i for i in range(1, n_layouts)]
    names = ["month_hour_mean"] + list(MODELS) + ["weather_rf"] + list(ENSEMBLES)
    per_layout, oof0 = [], None
    for i, s in enumerate(seeds):
        gl = relayout(g, base.get("n_folds", 5), base["high_pm"], s)
        oof = cross_validate(gl, base)
        if i == 0:
            oof0 = oof
        per_layout.append({"layout": i, "order_seed": s,
                           "mae": {sub: {m: scores(oof[f(oof)].pm25, oof[f(oof)][m])["mae"] for m in names}
                                   for sub, f in SUBSETS.items()},
                           "contrasts": contrasts(oof, base["seed"])})
        m = per_layout[-1]["mae"]["sub_daily"]
        print(f"layout {i:2d} sub-daily MAE  weather {m['weather_xgb']:.2f}  +lag {m['weather_lag_xgb']:.2f}  "
              f"W0 {m['weather_xgb_w0']:.2f}  lag+W0 {m['weather_lag_xgb_w0']:.2f}  "
              f"ens w+h {m['ens_weather_haze']:.2f}  bag {m['ens_weather_bag5']:.2f}")

    def spread(get) -> dict:
        v = np.array([get(r) for r in per_layout])
        return {"mean": round(float(v.mean()), 2), "sd": round(float(v.std(ddof=1)), 2) if len(v) > 1 else None,
                "min": round(float(v.min()), 2), "max": round(float(v.max()), 2)}

    mae_summary = {sub: {m: spread(lambda r, sub=sub, m=m: r["mae"][sub][m]) for m in names} for sub in SUBSETS}
    contrast_summary = {
        c: {sub: {**spread(lambda r, c=c, sub=sub: r["contrasts"][c][sub]["mae_difference"]),
                  "positive_layouts": int(sum(r["contrasts"][c][sub]["mae_difference"] > 0 for r in per_layout)),
                  "excludes_zero_layouts": int(sum(r["contrasts"][c][sub]["excludes_zero"] for r in per_layout)),
                  "official_layout": per_layout[0]["contrasts"][c][sub]}
            for sub in SUBSETS}
        for c in CONTRASTS}
    mlp = mlp_oof(relayout(g, base.get("n_folds", 5), base["high_pm"], None), base)
    cnn = cnn_official(oof0, base | {"cnn_oof": cfg["cnn_oof"], "cnn_photo_oof": cfg["cnn_photo_oof"], "mlp": mlp})
    oof0 = cnn.pop("table")

    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(a.config, out / "config.yaml")
    oof0.to_csv(out / "oof_official_layout.csv", index=False)
    (out / "metrics.json").write_text(json.dumps({
        "git_commit": git_commit(), "groups": len(g), "layouts": n_layouts, "lag_coverage": coverage,
        "lag_features": LAG, "calm_kmh": CALM_KMH, "rain_mm": RAIN_MM, "min_coverage": MIN_COVERAGE,
        "difference": "MAE(a) - MAE(b); positive = b better",
        "mae_across_layouts": mae_summary, "contrasts_across_layouts": contrast_summary,
        "cnn_ensemble_official_layout": cnn, "per_layout": per_layout}, indent=2, default=str), encoding="utf-8")

    print("\nMAE across layouts, mean ± sd (all | sub-daily | >=100):")
    for m in names:
        a_, s_, h_ = (mae_summary[k][m] for k in ("all", "sub_daily", "pm_ge_100"))
        print(f"  {m:26s} {a_['mean']:6.2f}±{a_['sd'] or 0:.2f} | {s_['mean']:6.2f}±{s_['sd'] or 0:.2f} | {h_['mean']:6.2f}")
    print("\nContrasts (positive = second better): mean over layouts [official-layout 95% CI], sub-daily groups")
    for c, v in contrast_summary.items():
        s_ = v["sub_daily"]
        ci = s_["official_layout"]["ci95"]
        print(f"  {c:46s} {s_['mean']:+.2f} sd {s_['sd'] or 0:.2f}  better in {s_['positive_layouts']}/{n_layouts}  "
              f"CI excl. 0 in {s_['excludes_zero_layouts']}  [{ci[0]:.2f}, {ci[1]:.2f}]")
    print(f"\nCNN ensemble, official layout (n={cnn['n']}):")
    for m in cnn["mae"]["all"]:
        print(f"  MAE {m:24s} all {cnn['mae']['all'][m]:6.2f}  sub-daily {cnn['mae']['sub_daily'][m]:6.2f}  "
              f">=100 {cnn['mae']['pm_ge_100'][m]:6.2f}")
    for c, v in cnn["contrasts"].items():
        for sub in ("all", "sub_daily", "tier_AB", "glass_free"):
            d = v[sub]
            print(f"  {c:56s} {sub:9s} {d['mae_difference']:+.2f} [{d['ci95'][0]:.2f}, {d['ci95'][1]:.2f}]")
    print("wrote", out)


if __name__ == "__main__":
    main()
