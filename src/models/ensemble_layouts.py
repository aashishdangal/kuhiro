"""Re-score the weather + CNN ensemble on extra fold layouts (D104, confirming D102).

For each layout run of the CNN (`experiments/20261221-finetune-v3-layout{i}`), the weather-only
models are recomputed on the SAME layout with the D102 code (same groups, settings, seeds), then:
  ens = 50/50 weather XGBoost + CNN photo+weather (fixed weights, never tuned)
and compared with weather XGBoost and with the 5-seed weather bag (the fairer bar, D102).
Layout 0 uses the official-layout seed-1 CNN, so all layouts here are single-seed CNNs alike.

Run:  python -m src.models.ensemble_layouts --config configs/ensemble_layouts.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from src.models.improve_levers import add_lag_features, cross_validate
from src.models.layout_repeats import relayout
from src.models.photo_baselines import build_table, day_bootstrap, git_commit, scores

SUBSETS = {"all": lambda o: pd.Series(True, index=o.index),
           "sub_daily": lambda o: o.tier != "W",
           "glass_free": lambda o: o["mount"].isin(["handheld", "outside"])}


def score_layout(g: pd.DataFrame, base: dict, order_seed: int | None, cnn_csv: str) -> dict:
    gl = relayout(g, base.get("n_folds", 5), base["high_pm"], order_seed)
    oof = cross_validate(gl, base)
    cnn = pd.read_csv(cnn_csv, dtype={"group": str})[["source", "group", "fold", "cnn_pretrained_photo_weather"]]
    o = oof.merge(cnn, on=["source", "group"], suffixes=("", "_cnn"))
    assert len(o) == len(oof) and (o.fold == o.fold_cnn).all(), "CNN run used a different layout"
    o["ens_weather_cnn"] = o[["weather_xgb", "cnn_pretrained_photo_weather"]].mean(axis=1)
    names = ["weather_xgb", "ens_weather_bag5", "cnn_pretrained_photo_weather", "ens_weather_cnn"]
    return {"order_seed": order_seed, "n": len(o),
            "mae": {s: {m: scores(o[f(o)].pm25, o[f(o)][m])["mae"] for m in names} for s, f in SUBSETS.items()},
            "weather_minus_ens": {s: day_bootstrap(o, "weather_xgb", "ens_weather_cnn", f(o), seed=base["seed"])
                                  for s, f in SUBSETS.items()},
            "bag_minus_ens": {s: day_bootstrap(o, "ens_weather_bag5", "ens_weather_cnn", f(o), seed=base["seed"])
                              for s, f in SUBSETS.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/ensemble_layouts.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    base = yaml.safe_load(Path(cfg["baselines_config"]).read_text(encoding="utf-8"))
    g = build_table(base)
    g = g[g.role == "train"].dropna(subset=["relative_humidity_2m"]).reset_index(drop=True)
    keep = pd.read_csv(cfg["frozen_groups"], dtype={"group": str})[["source", "group"]]
    g = add_lag_features(base, g.merge(keep, on=["source", "group"]).reset_index(drop=True))

    res = {}
    for name, run in cfg["layouts"].items():
        if not Path(run["cnn_oof"]).exists():
            print(f"{name}: no CNN predictions yet, skipped")
            continue
        r = score_layout(g, base, run["order_seed"], run["cnn_oof"])
        res[name] = r
        m, d, b = r["mae"]["all"], r["weather_minus_ens"]["all"], r["bag_minus_ens"]["all"]
        print(f"{name}: weather {m['weather_xgb']:.2f}  bag {m['ens_weather_bag5']:.2f}  "
              f"CNN {m['cnn_pretrained_photo_weather']:.2f}  ensemble {m['ens_weather_cnn']:.2f} | "
              f"weather-ens {d['mae_difference']:+.2f} [{d['ci95'][0]:.2f}, {d['ci95'][1]:.2f}]  "
              f"bag-ens {b['mae_difference']:+.2f} [{b['ci95'][0]:.2f}, {b['ci95'][1]:.2f}]")
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps({"git_commit": git_commit(), "layouts": res}, indent=2, default=str),
                                      encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
