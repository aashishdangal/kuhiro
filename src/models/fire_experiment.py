"""Do fire features lower the error? Weather vs weather + fire, 20 layouts + the CNN ensemble (D106).

Same 835 v3 groups (frozen), XGBoost settings, seed, 1-day gap, log target, Duan smearing and the
20 D98 layouts as experiments/20261221-improve-levers. Fire features from
data/interim/fire_features.csv (src/features/fire_features.py); groups without full fire coverage
keep NaN (XGBoost routes missing values), never 0.

Models (XGBoost):
  weather_xgb            the bar
  weather_fire_xgb       + the compact fire set (6 features, fixed in the config before any run)
  weather_fire_all_xgb   + all 18 fire features (ablation: does more fire detail help or overfit?)
On the 4 layouts that have a CNN (D105): 50/50 weather_xgb + CNN vs 50/50 weather_fire_xgb + CNN.

Scored by season because fires are seasonal: the question is mainly spring (Mar-May) and Oct-Nov.

Run:  python -m src.models.fire_experiment --config configs/fire_experiment.yaml
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.features.fire_features import FEATURES as FIRE_ALL
from src.models.feature_policy import check_features
from src.models.improve_levers import WEATHER, fit_predict
from src.models.layout_repeats import relayout
from src.models.photo_baselines import build_table, day_bootstrap, git_commit, scores
from src.models.splits import train_mask

check_features(FIRE_ALL)


def subsets(o: pd.DataFrame) -> dict[str, pd.Series]:
    m = pd.to_datetime(o.day).dt.month
    bad = o.pm25 >= 55.5
    return {"all": pd.Series(True, index=o.index), "sub_daily": o.tier != "W", "pm_ge_55": bad,
            "pm_ge_100": o.pm25 >= 100, "spring": m.isin([3, 4, 5]), "oct_nov": m.isin([10, 11]),
            "winter": m.isin([12, 1, 2]), "spring_bad": m.isin([3, 4, 5]) & bad,
            "oct_nov_bad": m.isin([10, 11]) & bad}


def cross_validate(g: pd.DataFrame, cfg: dict, models: dict[str, list[str]]) -> pd.DataFrame:
    rows = []
    for k in sorted(g.fold.dropna().unique()):
        k = int(k)
        tr, va = g[train_mask(g, k, cfg["cv_gap_days"])], g[g.fold == k]
        out = va[["source", "group", "day", "fold", "tier", "mount", "pm25"]].copy()
        for name, feats in models.items():
            out[name] = fit_predict(tr, va, feats, 1.0, cfg["seed"], cfg["xgboost"])
        rows.append(out)
    return pd.concat(rows, ignore_index=True)


def summarise(o: pd.DataFrame, names: list[str], pairs: dict[str, tuple[str, str]], seed: int) -> dict:
    subs = subsets(o)
    return {"mae": {s: {m: scores(o[f].pm25, o[f][m])["mae"] for m in names} for s, f in subs.items() if f.sum() >= 5},
            "bias": {s: {m: round(float((o[f][m] - o[f].pm25).mean()), 2) for m in names} for s, f in subs.items() if f.sum() >= 5},
            "n": {s: int(f.sum()) for s, f in subs.items()},
            "contrasts": {c: {s: day_bootstrap(o, a, b, f, seed=seed) for s, f in subs.items() if f.sum() >= 5}
                          for c, (a, b) in pairs.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/fire_experiment.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    base = yaml.safe_load(Path(cfg["baselines_config"]).read_text(encoding="utf-8"))
    compact = cfg["fire_compact"]
    check_features(compact)
    models = {"weather_xgb": WEATHER, "weather_fire_xgb": WEATHER + compact, "weather_fire_all_xgb": WEATHER + FIRE_ALL}

    g = build_table(base)
    g = g[g.role == "train"].dropna(subset=["relative_humidity_2m"]).reset_index(drop=True)
    keep = pd.read_csv(cfg["frozen_groups"], dtype={"group": str})[["source", "group"]]
    g = g.merge(keep, on=["source", "group"]).reset_index(drop=True)
    fire = pd.read_csv(cfg["fire_features"], dtype={"group": str})[["source", "group"] + FIRE_ALL]
    g = g.merge(fire, on=["source", "group"], how="left")
    print(f"groups {len(g)}, with fire features {int(g[compact[0]].notna().sum())}")

    pairs = {"fire helps weather (weather - weather+fire)": ("weather_xgb", "weather_fire_xgb"),
             "all 18 fire features (weather - weather+fire_all)": ("weather_xgb", "weather_fire_all_xgb")}
    seeds = [None] + [cfg["layout_seed"] + i for i in range(1, cfg["n_layouts"])]
    per_layout, oofs = [], {}
    for i, s in enumerate(seeds):
        gl = relayout(g, base.get("n_folds", 5), base["high_pm"], s)
        o = cross_validate(gl, base, models)
        oofs[i] = o
        r = summarise(o, list(models), pairs, base["seed"])
        per_layout.append(r)
        print(f"layout {i:2d}  weather {r['mae']['all']['weather_xgb']:.2f}  +fire {r['mae']['all']['weather_fire_xgb']:.2f}  "
              f"+fire_all {r['mae']['all']['weather_fire_all_xgb']:.2f} | spring bad {r['mae']['spring_bad']['weather_xgb']:.1f}"
              f"->{r['mae']['spring_bad']['weather_fire_xgb']:.1f}  oct-nov bad {r['mae']['oct_nov_bad']['weather_xgb']:.1f}"
              f"->{r['mae']['oct_nov_bad']['weather_fire_xgb']:.1f}")

    def across(get) -> dict:
        v = np.array([get(r) for r in per_layout])
        return {"mean": round(float(v.mean()), 2), "sd": round(float(v.std(ddof=1)), 2) if len(v) > 1 else None}

    subs = list(per_layout[0]["mae"])
    mae = {s: {m: across(lambda r, s=s, m=m: r["mae"][s][m]) for m in models} for s in subs}
    bias = {s: {m: across(lambda r, s=s, m=m: r["bias"][s][m]) for m in models} for s in subs}
    contr = {c: {s: {**across(lambda r, c=c, s=s: r["contrasts"][c][s]["mae_difference"]),
                     "better_layouts": int(sum(r["contrasts"][c][s]["mae_difference"] > 0 for r in per_layout)),
                     "excludes_zero_layouts": int(sum(r["contrasts"][c][s]["excludes_zero"] for r in per_layout))}
                 for s in subs} for c in pairs}

    # CNN ensembles on the layouts that have a CNN
    ens = {}
    for name, run in cfg["cnn_layouts"].items():
        o = oofs[run["layout_index"]]
        cnn = pd.read_csv(run["cnn_oof"], dtype={"group": str})[["source", "group", "fold", "cnn_pretrained_photo_weather"]]
        m = o.merge(cnn, on=["source", "group"], suffixes=("", "_cnn"))
        assert len(m) == len(o) and (m.fold == m.fold_cnn).all(), f"{name}: CNN fold layout differs"
        m["ens_weather_cnn"] = m[["weather_xgb", "cnn_pretrained_photo_weather"]].mean(axis=1)
        m["ens_weather_fire_cnn"] = m[["weather_fire_xgb", "cnn_pretrained_photo_weather"]].mean(axis=1)
        ens[name] = summarise(m, ["weather_xgb", "weather_fire_xgb", "ens_weather_cnn", "ens_weather_fire_cnn"],
                              {"fire helps the ensemble": ("ens_weather_cnn", "ens_weather_fire_cnn"),
                               "weather -> weather+fire+photo": ("weather_xgb", "ens_weather_fire_cnn")}, base["seed"])

    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(a.config, out / "config.yaml")
    oofs[0].to_csv(out / "oof_official_layout.csv", index=False)
    (out / "metrics.json").write_text(json.dumps({"git_commit": git_commit(), "groups": len(g), "fire_compact": compact,
        "n_by_subset": per_layout[0]["n"], "mae_across_layouts": mae, "bias_across_layouts": bias,
        "contrasts_across_layouts": contr, "cnn_ensembles": ens, "per_layout": per_layout}, indent=2, default=str),
        encoding="utf-8")

    print("\nMAE across 20 layouts (mean) and bias (prediction - truth):")
    for s in subs:
        line = "  ".join(f"{m.replace('_xgb', '')} {mae[s][m]['mean']:.1f} ({bias[s][m]['mean']:+.1f})" for m in models)
        print(f"  {s:12s} n={per_layout[0]['n'][s]:3d}  {line}")
    print("\nweather - weather+fire across layouts (positive = fire helps):")
    for c, v in contr.items():
        for s in ("all", "sub_daily", "pm_ge_55", "spring_bad", "oct_nov_bad", "winter"):
            x = v[s]
            print(f"  {c[:28]:28s} {s:12s} {x['mean']:+.2f} sd {x['sd']:.2f}  better {x['better_layouts']}/20  CI excl. 0 {x['excludes_zero_layouts']}/20")
    print("\nCNN ensembles (MAE all | pm>=55 | spring bad | oct-nov bad):")
    for name, r in ens.items():
        for m in ("weather_xgb", "ens_weather_cnn", "ens_weather_fire_cnn"):
            print(f"  {name:16s} {m:22s} {r['mae']['all'][m]:6.2f} | {r['mae']['pm_ge_55'][m]:6.2f} | "
                  f"{r['mae']['spring_bad'][m]:6.2f} | {r['mae']['oct_nov_bad'][m]:6.2f}")
        d = r["contrasts"]["fire helps the ensemble"]["all"]
        e = r["contrasts"]["weather -> weather+fire+photo"]["all"]
        print(f"  {'':16s} fire helps ensemble {d['mae_difference']:+.2f} [{d['ci95'][0]:.2f}, {d['ci95'][1]:.2f}]; "
              f"weather -> fire+photo {e['mae_difference']:+.2f} [{e['ci95'][0]:.2f}, {e['ci95'][1]:.2f}]")
    print("wrote", out)


if __name__ == "__main__":
    main()
