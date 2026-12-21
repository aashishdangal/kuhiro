"""Do better TRAINING labels give a better model? Fair comparison of label variants (D112-).

Each variant is a column of training labels (`pm25` = current; `pm25_cal` = low-cost corrected to
official monitors, D112; later `pm25_blend`). Weather XGBoost is trained on each in turn over the 20
D98 fold layouts. The variants change the answer key for some groups, so they are NOT scored against
their own labels: every model is scored on the SAME groups against the SAME numbers -

  official_abc   groups labelled by an official monitor (tiers A/B/C); their label is identical in
                 every variant, so this is the clean test ("does it predict official readings better?")
  lowcost_L      tier-L groups, scored against the corrected value (reported, not the verdict: it is
                 the answer key that changed)

Run:  python -m src.models.label_variants --config configs/label_variants.yaml
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.models.bad_day_fix import fit_xgb
from src.models.improve_levers import WEATHER
from src.models.layout_repeats import relayout
from src.models.photo_baselines import build_table, day_bootstrap, git_commit, smear, to_ugm3
from src.models.pool import load_pool
from src.models.splits import train_mask


def add_variants(g: pd.DataFrame, variants: list[str]) -> pd.DataFrame:
    extra = [v for v in variants if v != "pm25"]
    per_group = load_pool().groupby(["source", "group"])[extra].first().reset_index()
    return g.merge(per_group, on=["source", "group"], how="left")


def cross_validate(g: pd.DataFrame, cfg: dict, variants: list[str]) -> pd.DataFrame:
    rows = []
    for k in sorted(g.fold.dropna().unique()):
        k = int(k)
        tr, va = g[train_mask(g, k, cfg["cv_gap_days"])], g[g.fold == k]
        out = va[["source", "group", "day", "fold", "tier", "pm25"] + [v for v in variants if v != "pm25"]].copy()
        for v in variants:
            t = tr.assign(log_pm25=np.log1p(tr[v]))
            m = fit_xgb(t, WEATHER, cfg["xgboost"], cfg["seed"])
            out[f"pred_{v}"] = to_ugm3(m.predict(va[WEATHER]), smear(t.log_pm25.to_numpy(), m.predict(t[WEATHER])))
        rows.append(out)
    return pd.concat(rows, ignore_index=True)


def score(o: pd.DataFrame, variants: list[str], truth_lowcost: str) -> dict:
    abc, low = o[o.tier.isin(list("ABC"))], o[o.tier == "L"]
    res = {}
    for v in variants:
        p = f"pred_{v}"
        res[v] = {"official_abc_mae": round(float((abc[p] - abc.pm25).abs().mean()), 3),
                  "official_abc_bias": round(float((abc[p] - abc.pm25).mean()), 3),
                  "lowcost_L_mae_vs_corrected": round(float((low[p] - low[truth_lowcost]).abs().mean()), 3),
                  "n_abc": len(abc), "n_L": len(low)}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/label_variants.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    base = yaml.safe_load(Path(cfg["baselines_config"]).read_text(encoding="utf-8"))
    variants = cfg["variants"]
    g = build_table(base)
    g = g[g.role == "train"].dropna(subset=["relative_humidity_2m"]).reset_index(drop=True)
    keep = pd.read_csv(cfg["frozen_groups"], dtype={"group": str})[["source", "group"]]
    g = add_variants(g.merge(keep, on=["source", "group"]).reset_index(drop=True), variants)
    for v in variants:
        g[v] = g[v].fillna(g.pm25)
    changed = {v: int((g[v] != g.pm25).sum()) for v in variants}
    print(f"{len(g)} groups; groups whose training label differs from pm25: {changed}")

    seeds = [None] + [cfg["layout_seed"] + i for i in range(1, cfg["n_layouts"])]
    per, diffs, oof0 = [], {v: [] for v in variants[1:]}, None
    for i, s in enumerate(seeds):
        o = cross_validate(relayout(g, base.get("n_folds", 5), base["high_pm"], s), base, variants)
        oof0 = o if i == 0 else oof0
        per.append(score(o, variants, cfg["lowcost_truth"]))
        abc = o[o.tier.isin(list("ABC"))].rename(columns={f"pred_{v}": v + "_p" for v in variants})
        for v in variants[1:]:
            diffs[v].append(day_bootstrap(abc, "pm25_p", v + "_p", seed=base["seed"])["mae_difference"])
        print(f"layout {i:2d} " + "  ".join(f"{v} {per[-1][v]['official_abc_mae']:.2f}" for v in variants))

    mean = {v: {k: round(float(np.mean([r[v][k] for r in per])), 3) for k in per[0][v]} for v in variants}
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(a.config, out / "config.yaml")
    oof0.to_csv(out / "oof_official_layout.csv", index=False)
    (out / "metrics.json").write_text(json.dumps({"git_commit": git_commit(), "groups": len(g),
        "changed_groups": changed, "mean_20_layouts": mean, "mae_diff_vs_pm25_official_abc": diffs,
        "per_layout": per}, indent=2), encoding="utf-8")
    print("\nmean over layouts:")
    for v, r in mean.items():
        print(f"  {v:10s} official A/B/C MAE {r['official_abc_mae']:.2f} (bias {r['official_abc_bias']:+.2f}, n {r['n_abc']})"
              f"   tier L MAE vs corrected {r['lowcost_L_mae_vs_corrected']:.2f} (n {r['n_L']})")
    for v, d in diffs.items():
        print(f"  {v} vs pm25 on official groups: mean {np.mean(d):+.3f}, better in {sum(x > 0 for x in d)}/{len(d)}")
    print("wrote", out)


if __name__ == "__main__":
    main()
