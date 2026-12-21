"""Repeat the baseline cross-validation over many fold layouts (D98).

Why: on split v3, removing 9 groups reshuffled the month-block folds and flipped the
photo-vs-weather difference from +0.61 to -0.22 ug/m3 (D97). One layout cannot resolve gaps
that small. Here only the layout changes: the same groups, features, XGBoost settings and
seed, the same 1-day CV gap, and every layout still deals WHOLE months under the same balance
rule (`assign_folds`); only the order the months are dealt in is shuffled. Layout 0 is the
official (largest-first) layout, so its numbers equal experiments/20261219-photo-baselines-v3.

Reported:
- per layout: MAE of every model, and weather - haze+weather with its day-bootstrap interval
  (overall, tier A+B, glass-free);
- across layouts: mean, sd, min, max of each difference and how often it is positive;
- layout-averaged predictions: each group's prediction averaged over all layouts, then one
  day-bootstrap on that, like seed-averaging for the CNN (D83).

The split file is only read (for roles); folds are rebuilt in memory, nothing in data/ is written.

Run:  python -m src.models.layout_repeats --config configs/layout_repeats_v3.yaml
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.models.photo_baselines import (BASELINE, MODELS, build_table, cross_validate, day_bootstrap,
                                        git_commit, scores)
from src.models.splits import assign_folds

NAMES = ["month_hour_mean"] + list(MODELS)
PHOTO = "haze_weather_xgb"
SUBSETS = {"all": lambda o: pd.Series(True, index=o.index),
           "tier_AB": lambda o: o.tier.isin(["A", "B"]),
           "glass_free": lambda o: o["mount"].isin(["handheld", "outside"])}


def relayout(g: pd.DataFrame, n_folds: int, high_pm: float, order_seed: int | None) -> pd.DataFrame:
    """The training groups with `fold` re-dealt; order_seed None = the official layout as read.

    The official folds were dealt over every training group, including the few without
    weather, so layout 0 keeps them as read instead of re-dealing over fewer groups.
    """
    g = g.copy()
    if order_seed is None:
        g["fold"] = g.fold.astype(int)
        return g
    ym = pd.to_datetime(g.day).dt.strftime("%Y-%m")
    fold_of = assign_folds(g.assign(month=ym), n_folds, high_pm, order_seed)
    g["fold"] = ym.map(fold_of).astype(int)
    return g


def layout_stats(g: pd.DataFrame) -> dict:
    sizes = g.groupby("fold").size()
    return {"fold_sizes": sizes.tolist(), "max_over_min": round(float(sizes.max() / sizes.min()), 2)}


def summarise_differences(per_layout: list[dict]) -> dict:
    out = {}
    for sub in SUBSETS:
        d = np.array([r["differences"][sub]["mae_difference"] for r in per_layout])
        out[sub] = {"mean": round(float(d.mean()), 2), "sd": round(float(d.std(ddof=1)), 2),
                    "min": round(float(d.min()), 2), "max": round(float(d.max()), 2),
                    "positive_layouts": int((d > 0).sum()), "layouts": int(len(d)),
                    "ci_excludes_zero_layouts": int(sum(r["differences"][sub]["excludes_zero"] for r in per_layout))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Baseline CV repeated over fold layouts.")
    ap.add_argument("--config", default="configs/layout_repeats_v3.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    base = yaml.safe_load(Path(cfg["baselines_config"]).read_text(encoding="utf-8"))
    g = build_table(base)
    g = g[g.role == "train"].dropna(subset=["relative_humidity_2m"]).reset_index(drop=True)
    print(f"groups {len(g)}, layouts {cfg['n_layouts']} (layout 0 = official)")

    seeds = [None] + [cfg["layout_seed"] + i for i in range(1, cfg["n_layouts"])]
    per_layout, preds = [], []
    for i, s in enumerate(seeds):
        gl = relayout(g, base.get("n_folds", 5), base["high_pm"], s)
        oof = cross_validate(gl, base)
        res = {"layout": i, "order_seed": s, **layout_stats(gl),
               "mae": {m: scores(oof.pm25, oof[m])["mae"] for m in NAMES},
               "differences": {k: day_bootstrap(oof, BASELINE, PHOTO, f(oof), seed=base["seed"])
                               for k, f in SUBSETS.items()}}
        per_layout.append(res)
        preds.append(oof.set_index(["source", "group"])[NAMES].add_suffix(f"@{i}"))
        d = res["differences"]["all"]
        print(f"layout {i:2d} folds {res['fold_sizes']}  weather {res['mae'][BASELINE]:.2f}  "
              f"haze+weather {res['mae'][PHOTO]:.2f}  diff {d['mae_difference']:+.2f} "
              f"[{d['ci95'][0]:.2f}, {d['ci95'][1]:.2f}]")

    # layout-averaged predictions, one bootstrap
    keys = oof[["source", "group", "day", "tier", "mount", "pm25"]].set_index(["source", "group"])
    allp = pd.concat(preds, axis=1)
    avg = keys.copy()
    for m in NAMES:
        avg[m] = allp[[f"{m}@{i}" for i in range(len(seeds))]].mean(axis=1)
    avg = avg.reset_index()
    averaged = {"mae": {m: scores(avg.pm25, avg[m]) for m in NAMES},
                "differences": {k: day_bootstrap(avg, BASELINE, PHOTO, f(avg), seed=base["seed"])
                                for k, f in SUBSETS.items()}}

    summary = summarise_differences(per_layout)
    mae_spread = {m: {"mean": round(float(np.mean([r["mae"][m] for r in per_layout])), 2),
                      "sd": round(float(np.std([r["mae"][m] for r in per_layout], ddof=1)), 2)} for m in NAMES}
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(a.config, out / "config.yaml")
    avg.to_csv(out / "layout_averaged_predictions.csv", index=False)
    (out / "metrics.json").write_text(json.dumps({
        "git_commit": git_commit(), "groups": len(g), "difference": f"MAE({BASELINE}) - MAE({PHOTO}); positive = photo better",
        "mae_across_layouts": mae_spread, "difference_across_layouts": summary,
        "layout_averaged": averaged, "per_layout": per_layout}, indent=2, default=str), encoding="utf-8")

    print("\nMAE across layouts (mean ± sd):", {m: f"{v['mean']:.2f}±{v['sd']:.2f}" for m, v in mae_spread.items()})
    print("weather - haze+weather across layouts (positive = photo better):")
    for k, v in summary.items():
        print(f"  {k:10s} mean {v['mean']:+.2f} sd {v['sd']:.2f} range [{v['min']:+.2f}, {v['max']:+.2f}]  "
              f"photo better in {v['positive_layouts']}/{v['layouts']}, interval excludes 0 in {v['ci_excludes_zero_layouts']}")
    print("layout-averaged predictions:")
    for k, v in averaged["differences"].items():
        print(f"  {k:10s} {v['mae_difference']:+.2f} [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}]")
    print("wrote", out)


if __name__ == "__main__":
    main()
