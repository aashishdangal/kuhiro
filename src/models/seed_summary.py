"""Combine fine-tuning runs that differ only in seed (D83).

    python -m src.models.seed_summary        # -> experiments/20261213-finetune-seeds/summary.json
    python -m src.models.seed_summary --runs DIR1 DIR2 DIR3 --variants cnn_pretrained_photo_weather --out DIR

Why: two near-identical runs differed by 0.5 ug/m3 (D82), as much as the effects being claimed.
For each CNN variant this reports the MAE of every seed, their spread, and the MAE of the
seed-averaged prediction (mean of the 3 ug/m3 predictions per group), which is the honest
single number. Contrasts use the day bootstrap on the seed-averaged predictions.
The weather bar is identical in every run (same folds, same XGBoost seed); this is asserted.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.photo_baselines import day_bootstrap, scores

RUNS = {1: "experiments/20261213-finetune", 2: "experiments/20261213-finetune-seed2",
        3: "experiments/20261213-finetune-seed3"}
VARIANTS = ["cnn_imagenet_photo_weather", "cnn_pretrained_photo_weather"]
KEYS = ["source", "group"]
OUT = Path("experiments/20261213-finetune-seeds")
BOOT_SEED = 20261213


def combine(runs: dict[int, str], variants: list[str]) -> pd.DataFrame:
    """One row per group: truth, the weather bar, and every variant's prediction per seed."""
    base = None
    for s, d in runs.items():
        o = pd.read_csv(Path(d) / "oof_predictions.csv", dtype={"group": str})
        cols = o[KEYS + variants].rename(columns={v: f"{v}__s{s}" for v in variants})
        if base is None:
            base = o[KEYS + ["day", "fold", "tier", "mount", "pm25", "weather_xgb", "month_hour_mean"]].merge(cols, on=KEYS)
        else:
            check = base[KEYS + ["weather_xgb"]].merge(o[KEYS + ["weather_xgb"]], on=KEYS, suffixes=("", "_other"))
            if len(check) != len(base) or not np.allclose(check.weather_xgb, check.weather_xgb_other):
                raise ValueError(f"run {d} does not share groups/weather bar with seed 1")
            n = len(base)
            base = base.merge(cols, on=KEYS)
            if len(base) != n:
                raise ValueError(f"run {d} is missing groups that seed 1 has")
    for v in variants:
        seeds = base[[f"{v}__s{s}" for s in runs]]
        if seeds.isna().any().any():               # mean(axis=1) would silently skip a missing seed
            raise ValueError(f"{v}: a seed has missing predictions")
        base[v] = seeds.mean(axis=1)
    return base


def summarise(t: pd.DataFrame, runs: dict[int, str], variants: list[str]) -> dict:
    out = {"n_groups": len(t), "weather_xgb": scores(t.pm25, t.weather_xgb), "variants": {}, "contrasts": {}}
    glass = t["mount"].isin(["handheld", "outside"])
    for v in variants:
        per = {s: round(float(np.abs(t[f"{v}__s{s}"] - t.pm25).mean()), 2) for s in runs}
        out["variants"][v] = {"mae_per_seed": per, "mae_seed_mean": round(float(np.mean(list(per.values()))), 2),
                              "mae_seed_sd": round(float(np.std(list(per.values()), ddof=1)), 2),
                              "seed_averaged": scores(t.pm25, t[v])}
        out["contrasts"][f"weather_xgb - {v} (seed-averaged)"] = day_bootstrap(t, "weather_xgb", v, seed=BOOT_SEED)
        out["contrasts"][f"weather_xgb - {v} (seed-averaged, glass-free)"] = day_bootstrap(t, "weather_xgb", v, glass, seed=BOOT_SEED)
    if len(variants) == 2:
        a, b = variants
        out["contrasts"][f"{a} - {b} (seed-averaged; positive = second better)"] = day_bootstrap(t, a, b, seed=BOOT_SEED)
    return out


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Combine runs that differ only in seed.")
    ap.add_argument("--runs", nargs="+", default=list(RUNS.values()), help="result folders, seed 1 first")
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    runs = {i + 1: d for i, d in enumerate(a.runs) if (Path(d) / "oof_predictions.csv").exists()}
    if len(runs) != len(a.runs):
        raise SystemExit(f"missing oof_predictions.csv in some of {a.runs}")
    t = combine(runs, a.variants)
    res = summarise(t, runs, a.variants)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(json.dumps({"runs": runs, **res}, indent=2, default=str), encoding="utf-8")
    print(f"seeds {list(runs)}, groups {res['n_groups']}; weather bar MAE {res['weather_xgb']['mae']:.2f}")
    for v, r in res["variants"].items():  # noqa: B007
        print(f"{v:30s} per seed {r['mae_per_seed']}  mean {r['mae_seed_mean']:.2f} ± {r['mae_seed_sd']:.2f}  "
              f"seed-averaged {r['seed_averaged']['mae']:.2f} (R2 {r['seed_averaged']['r2']:.3f})")
    print("\nMAE difference, 95% day-bootstrap (positive = second model better):")
    for k, c in res["contrasts"].items():
        print(f"  {k:70s} {c['mae_difference']:6.2f}  [{c['ci95'][0]:.2f}, {c['ci95'][1]:.2f}]  {'real' if c['excludes_zero'] else 'not established'}")
    print("wrote", a.out / "summary.json")


if __name__ == "__main__":
    main()
