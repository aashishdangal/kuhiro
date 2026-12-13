"""CNN/ViT step, part 2: do frozen image embeddings add to weather? (D80)

Same 450 training groups, 5 month-block folds, 1-day gap, log target with Duan smearing
and day-cluster bootstrap as step 3 (src/models/photo_baselines.py), so every number is
directly comparable with the weather-only bar.

Per group, the embedding is the MEAN over its photos. Per backbone, three models:
  <b>_pca_time      XGBoost on 32 principal components + cyclic month/hour  (ablation: no weather)
  <b>_pca_weather   XGBoost on 32 principal components + weather + time      (the photo model)
  <b>_ridge_weather ridge regression on the full standardised embedding + weather + time
The scaler and PCA are fitted on each fold's training rows only. Ridge picks its penalty
by efficient leave-one-out on the training rows (sklearn RidgeCV), never on validation.
Why both: trees cannot use 2,048 numbers from ~360 rows without memorising noise, hence PCA;
a linear "probe" on the full embedding is the standard test of what a frozen network knows.

Run:  python -m src.models.embedding_models --config configs/embedding_models.yaml
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.models.dataset import WEATHER_FEATURES
from src.models.photo_baselines import (TIME, build_table, day_bootstrap, git_commit, month_hour_predict,
                                        scores, smear, to_ugm3)
from src.models.pool import load_pool
from src.models.splits import train_mask

WEATHER_TIME = WEATHER_FEATURES + TIME


def group_embeddings(path: Path, pool: pd.DataFrame) -> pd.DataFrame:
    """Mean embedding per (source, group); columns emb_0..emb_{d-1}."""
    z = np.load(path)   # ids are saved as plain strings, so no pickle (which can run code)
    emb = pd.DataFrame(z["embedding"], index=z["image_id"].astype(str))
    emb.columns = [f"emb_{i}" for i in emb.columns]
    photos = pool[["source", "group", "image_id"]].merge(emb, left_on="image_id", right_index=True)
    return photos.drop(columns="image_id").groupby(["source", "group"], as_index=False).mean()


def fit_xgb(x_tr, y_tr, x_va, cfg_xgb: dict, seed: int):
    m = XGBRegressor(**cfg_xgb, random_state=seed, n_jobs=4).fit(x_tr, y_tr)
    return m.predict(x_tr), m.predict(x_va)


def fold_predictions(tr: pd.DataFrame, va: pd.DataFrame, emb_cols: list[str], cfg: dict, base: dict, key: str) -> dict:
    """Validation predictions in ug/m3 for one fold and one backbone."""
    y = tr.log_pm25.to_numpy()
    out = {}
    scaler = StandardScaler().fit(tr[emb_cols])
    pca = PCA(n_components=cfg["pca_components"], random_state=base["seed"]).fit(scaler.transform(tr[emb_cols]))
    pc_tr = pca.transform(scaler.transform(tr[emb_cols]))
    pc_va = pca.transform(scaler.transform(va[emb_cols]))
    for name, extra in [("pca_time", TIME), ("pca_weather", WEATHER_TIME)]:
        x_tr = np.hstack([pc_tr, tr[extra].to_numpy()])
        x_va = np.hstack([pc_va, va[extra].to_numpy()])
        p_tr, p_va = fit_xgb(x_tr, y, x_va, base["xgboost"], base["seed"])
        out[f"{key}_{name}"] = to_ugm3(p_va, smear(y, p_tr))
    # Ridge: standardise everything; news has no hour, so its hour sin/cos become 0 (= no signal).
    cols = emb_cols + WEATHER_TIME
    x_tr, x_va = tr[cols].fillna(0.0).to_numpy(), va[cols].fillna(0.0).to_numpy()
    s2 = StandardScaler().fit(x_tr)
    ridge = RidgeCV(alphas=cfg["ridge_alphas"]).fit(s2.transform(x_tr), y)
    out[f"{key}_ridge_weather"] = to_ugm3(ridge.predict(s2.transform(x_va)), smear(y, ridge.predict(s2.transform(x_tr))))
    out[f"{key}_ridge_alpha"] = np.full(len(va), ridge.alpha_)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Frozen embeddings vs weather, month-block CV.")
    ap.add_argument("--config", default="configs/embedding_models.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    base = yaml.safe_load(Path(cfg["baselines_config"]).read_text(encoding="utf-8"))

    g = build_table(base)
    g = g[g.role == "train"].dropna(subset=["relative_humidity_2m"])
    pool = load_pool()
    emb_cols = {}
    for key in cfg["backbones"]:
        e = group_embeddings(Path(cfg["embeddings_dir"]) / f"{key}.npz", pool)
        e = e.rename(columns={c: f"{key}__{c}" for c in e.columns if c.startswith("emb_")})
        emb_cols[key] = [c for c in e.columns if c.startswith(f"{key}__")]
        g = g.merge(e, on=["source", "group"], how="left")
    missing = int(g[[c for cs in emb_cols.values() for c in cs]].isna().any(axis=1).sum())
    if missing:
        print(f"groups without an embedding (dropped): {missing}")
        g = g.dropna(subset=[c for cs in emb_cols.values() for c in cs])
    print(f"groups: {len(g)}; backbones: {', '.join(f'{k} ({len(v)} dims)' for k, v in emb_cols.items())}")

    rows = []
    for k in sorted(g.fold.dropna().unique()):
        k = int(k)
        tr, va = g[train_mask(g, k, base["cv_gap_days"])], g[g.fold == k]
        out = va[["source", "group", "day", "fold", "tier", "mount", "pm25"]].copy()
        y = tr.log_pm25.to_numpy()
        out["month_hour_mean"] = to_ugm3(month_hour_predict(tr, va), smear(y, month_hour_predict(tr, tr)))
        p_tr, p_va = fit_xgb(tr[WEATHER_TIME], y, va[WEATHER_TIME], base["xgboost"], base["seed"])
        out["weather_xgb"] = to_ugm3(p_va, smear(y, p_tr))
        for key, cols in emb_cols.items():
            for name, pred in fold_predictions(tr, va, cols, cfg, base, key).items():
                out[name] = pred
        rows.append(out)
        print(f"  fold {k} done ({len(tr)} train / {len(va)} validation)")
    oof = pd.concat(rows, ignore_index=True)

    models = ["month_hour_mean", "weather_xgb"] + [f"{k}_{m}" for k in emb_cols for m in ("pca_time", "pca_weather", "ridge_weather")]
    results = {"all": {m: scores(oof.pm25, oof[m]) for m in models}}
    oof["resolution"] = np.where(oof.tier == "W", "daily (W)", "sub-daily (A-L)")
    for col in ["resolution", "source", "mount", "fold"]:
        results[col] = {str(v): {m: scores(s.pm25, s[m]) for m in models}
                        for v, s in oof.groupby(col, observed=True) if len(s) >= 5}
    seed = base["seed"]
    glass_free = oof["mount"].isin(["handheld", "outside"])
    contrasts = {}
    for key in emb_cols:
        for m in ("pca_weather", "ridge_weather"):
            contrasts[f"{key}_{m}: weather - photo+weather"] = day_bootstrap(oof, "weather_xgb", f"{key}_{m}", seed=seed)
            contrasts[f"{key}_{m}: glass-free only"] = day_bootstrap(oof, "weather_xgb", f"{key}_{m}", glass_free, seed=seed)
        contrasts[f"{key}_pca_time: month_hour - photo+time"] = day_bootstrap(oof, "month_hour_mean", f"{key}_pca_time", seed=seed)

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(a.config, out_dir / "config.yaml")
    oof.to_csv(out_dir / "oof_predictions.csv", index=False)
    alphas = {k: sorted(set(oof[f"{k}_ridge_alpha"].tolist())) for k in emb_cols}
    (out_dir / "metrics.json").write_text(json.dumps({
        "git_commit": git_commit(), "seed": seed, "groups_used": len(g), "pca_components": cfg["pca_components"],
        "ridge_alphas_chosen_per_fold": alphas, "results": results, "comparisons_day_bootstrap": contrasts},
        indent=2, default=str), encoding="utf-8")

    print(f"\n{'model':30s} {'MAE':>6s} {'RMSE':>6s} {'R2':>6s} {'rho':>6s}   (out-of-fold, n={len(oof)})")
    for m, s in results["all"].items():
        print(f"{m:30s} {s['mae']:6.2f} {s['rmse']:6.2f} {s['r2']:6.3f} {s['spearman']:6.3f}")
    print("\nMAE difference, 95% day-bootstrap interval (positive = photo model better):")
    for name, c in contrasts.items():
        print(f"  {name:48s} {c['mae_difference']:6.2f}  [{c['ci95'][0]:.2f}, {c['ci95'][1]:.2f}]  "
              f"{'real' if c['excludes_zero'] else 'not established'}")
    print(f"\nridge penalties chosen per fold: {alphas}\nwrote {out_dir}")


if __name__ == "__main__":
    main()
