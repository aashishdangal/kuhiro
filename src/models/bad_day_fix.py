"""Can the high-PM underestimate be reduced? Weighting, calibration and target choice (D108).

The weather model (and the weather + CNN ensemble) is biased toward the middle: about +4 ug/m3 on clean
days and about -46 at >= 100 (D105/D106). This tests three standard remedies on weather XGBoost, alone
over the 20 D98 layouts and inside the 50/50 ensemble with the CNN on the 4 layouts that have one:

  base           log1p target, squared error, Duan smearing (the current model)
  weight_mild    sample weight 1 / 2 / 3 for PM < 55.5 / 55.5-100 / >= 100 (by the TRAINING label)
  weight_inv     inverse frequency of the log-PM decile of the training label, capped at 5
  calib_linear   base + a linear stretch in log space, true = a + b * pred, fitted on INNER
                 cross-validated predictions of the training folds only (nested; never the test fold)
  calib_iso      the same with isotonic regression (monotone, flexible), clipped at the ends
  target_raw     PM2.5 itself as the target (no log), squared error
  quantile60     log target, quantile 0.6 loss (under-predicting costs more than over-predicting)

All settings are fixed in configs/bad_day_fix.yaml before the first run. The CNN is not retrained: in
the ensemble only the weather half changes.

Reported: MAE (all, sub-daily, >= 55.5, >= 100), bias, and for the "Unhealthy or worse" call (PM >= 55.5,
US EPA legacy table; Nepal's method unverified, D18): share of such groups caught (recall) and share of
the model's "Unhealthy" calls that were wrong (false alarms), plus category accuracy.

Run:  python -m src.models.bad_day_fix --config configs/bad_day_fix.yaml
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.isotonic import IsotonicRegression
from xgboost import XGBRegressor

from src.label.epa_pm25 import category_from_pm25
from src.models.improve_levers import WEATHER
from src.models.layout_repeats import relayout
from src.models.photo_baselines import build_table, day_bootstrap, git_commit, smear, to_ugm3
from src.models.splits import train_mask

UNHEALTHY = 55.5
ORDER = ["Good", "Moderate", "Unhealthy for Sensitive Groups", "Unhealthy", "Very Unhealthy", "Hazardous"]
VARIANTS = ["base", "weight_mild", "weight_inv", "calib_linear", "calib_iso", "target_raw", "quantile60"]


def weights(pm: np.ndarray, kind: str, cap: float) -> np.ndarray:
    if kind == "mild":
        return np.where(pm >= 100, 3.0, np.where(pm >= UNHEALTHY, 2.0, 1.0))
    if kind == "inv":
        lp = np.log1p(pm)
        edges = np.quantile(lp, np.linspace(0, 1, 11))
        b = np.clip(np.searchsorted(edges, lp, side="right") - 1, 0, 9)
        count = np.bincount(b, minlength=10).astype(float)
        dens = count[b] / len(b)
        # deciles are equal-count by construction, so weight by the WIDTH of the decile in log-PM:
        width = (edges[1:] - edges[:-1])[b]
        w = width / dens
        return np.minimum(w / np.median(w), cap)
    return np.ones_like(pm, dtype=float)


def fit_xgb(tr: pd.DataFrame, feats: list[str], xgb: dict, seed: int, target: str = "log",
            w: np.ndarray | None = None, quantile: float | None = None) -> XGBRegressor:
    params = dict(xgb)
    if quantile is not None:
        params |= {"objective": "reg:quantileerror", "quantile_alpha": quantile}
    y = tr.pm25.to_numpy() if target == "raw" else tr.log_pm25.to_numpy()
    return XGBRegressor(**params, random_state=seed, n_jobs=4).fit(tr[feats], y, sample_weight=w)


def inner_folds(tr: pd.DataFrame, k: int = 4) -> np.ndarray:
    """Whole calendar months dealt round-robin into k inner folds (no group straddles one)."""
    ym = pd.to_datetime(tr.day).dt.strftime("%Y-%m")
    months = sorted(ym.unique())
    fold_of = {m: i % k for i, m in enumerate(months)}
    return ym.map(fold_of).to_numpy()


def nested_calibrator(tr: pd.DataFrame, feats: list[str], xgb: dict, seed: int, kind: str):
    """Fit log-space calibration on inner-CV predictions of the training rows only."""
    f = inner_folds(tr)
    pred = np.empty(len(tr))
    for i in np.unique(f):
        m = XGBRegressor(**xgb, random_state=seed, n_jobs=4).fit(tr[feats][f != i], tr.log_pm25[f != i])
        pred[f == i] = m.predict(tr[feats][f == i])
    y = tr.log_pm25.to_numpy()
    if kind == "linear":
        b, a = np.polyfit(pred, y, 1)
        return (lambda p: a + b * p), y, (a + b * pred)
    iso = IsotonicRegression(out_of_bounds="clip").fit(pred, y)
    return iso.predict, y, iso.predict(pred)


def predict_variant(name: str, tr: pd.DataFrame, va: pd.DataFrame, cfg: dict) -> np.ndarray:
    xgb, seed, feats = cfg["xgboost"], cfg["seed"], WEATHER
    if name == "target_raw":
        m = fit_xgb(tr, feats, xgb, seed, target="raw")
        return np.maximum(0.0, m.predict(va[feats]))
    if name.startswith("weight_"):
        w = weights(tr.pm25.to_numpy(), name.split("_")[1], cfg["weight_cap"])
        m = fit_xgb(tr, feats, xgb, seed, w=w)
    elif name == "quantile60":
        m = fit_xgb(tr, feats, xgb, seed, quantile=0.6)
    else:
        m = fit_xgb(tr, feats, xgb, seed)
    p_tr, p_va = m.predict(tr[feats]), m.predict(va[feats])
    if name.startswith("calib_"):
        cal, y_in, p_in = nested_calibrator(tr, feats, xgb, seed, name.split("_")[1])
        return to_ugm3(cal(p_va), smear(y_in, p_in))
    if name == "quantile60":
        return to_ugm3(p_va, 1.0)            # a quantile is not a mean: no smearing
    return to_ugm3(p_va, smear(tr.log_pm25.to_numpy(), p_tr))


def cross_validate(g: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rows = []
    for k in sorted(g.fold.dropna().unique()):
        k = int(k)
        tr, va = g[train_mask(g, k, cfg["cv_gap_days"])], g[g.fold == k]
        out = va[["source", "group", "day", "fold", "tier", "mount", "pm25"]].copy()
        for v in VARIANTS:
            out[v] = predict_variant(v, tr, va, cfg)
        rows.append(out)
    return pd.concat(rows, ignore_index=True)


def call_stats(true: pd.Series, pred: pd.Series) -> dict:
    t_bad, p_bad = true >= UNHEALTHY, pred >= UNHEALTHY
    tc = true.map(category_from_pm25).map(ORDER.index)
    pc = pred.map(category_from_pm25).map(ORDER.index)
    return {"mae": round(float((pred - true).abs().mean()), 2),
            "bias": round(float((pred - true).mean()), 2),
            "unhealthy_recall": round(float((t_bad & p_bad).sum() / max(1, t_bad.sum())), 3),
            "unhealthy_false_alarm": round(float((~t_bad & p_bad).sum() / max(1, p_bad.sum())), 3),
            "category_exact": round(float((tc == pc).mean()), 3)}


def report(o: pd.DataFrame, names: list[str]) -> dict:
    subs = {"all": o.pm25 > -1, "sub_daily": o.tier != "W", "pm_ge_55": o.pm25 >= UNHEALTHY, "pm_ge_100": o.pm25 >= 100,
            "pm_lt_35": o.pm25 < 35.5}
    return {s: {m: call_stats(o[f].pm25, o[f][m]) for m in names} for s, f in subs.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/bad_day_fix.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    base = yaml.safe_load(Path(cfg["baselines_config"]).read_text(encoding="utf-8")) | {"weight_cap": cfg["weight_cap"]}
    g = build_table(base)
    g = g[g.role == "train"].dropna(subset=["relative_humidity_2m"]).reset_index(drop=True)
    keep = pd.read_csv(cfg["frozen_groups"], dtype={"group": str})[["source", "group"]]
    g = g.merge(keep, on=["source", "group"]).reset_index(drop=True)

    seeds = [None] + [cfg["layout_seed"] + i for i in range(1, cfg["n_layouts"])]
    per, oofs = [], {}
    for i, s in enumerate(seeds):
        o = cross_validate(relayout(g, base.get("n_folds", 5), base["high_pm"], s), base)
        oofs[i] = o
        per.append(report(o, VARIANTS))
        r = per[-1]
        print(f"layout {i:2d} " + "  ".join(f"{v} {r['all'][v]['mae']:.1f}/{r['all'][v]['unhealthy_recall']:.2f}" for v in VARIANTS))

    def mean(get):
        return round(float(np.mean([get(r) for r in per])), 3)
    summary = {s: {v: {k: mean(lambda r, s=s, v=v, k=k: r[s][v][k]) for k in per[0][s][v]} for v in VARIANTS} for s in per[0]}
    diffs = {v: [day_bootstrap(oofs[i], "base", v, seed=base["seed"])["mae_difference"] for i in oofs] for v in VARIANTS[1:]}

    ens = {}
    for name, run in cfg["cnn_layouts"].items():
        o = oofs[run["layout_index"]]
        cnn = pd.read_csv(run["cnn_oof"], dtype={"group": str})[["source", "group", "fold", "cnn_pretrained_photo_weather"]]
        m = o.merge(cnn, on=["source", "group"], suffixes=("", "_cnn"))
        assert len(m) == len(o) and (m.fold == m.fold_cnn).all(), f"{name}: CNN layout differs"
        for v in VARIANTS:
            m[f"ens_{v}"] = m[[v, "cnn_pretrained_photo_weather"]].mean(axis=1)
        ens[name] = report(m, [f"ens_{v}" for v in VARIANTS])
    ens_mean = {s: {f"ens_{v}": {k: round(float(np.mean([ens[n][s][f"ens_{v}"][k] for n in ens])), 3)
                                 for k in ens[next(iter(ens))][s][f"ens_{v}"]} for v in VARIANTS} for s in ens[next(iter(ens))]}

    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(a.config, out / "config.yaml")
    oofs[0].to_csv(out / "oof_official_layout.csv", index=False)
    (out / "metrics.json").write_text(json.dumps({"git_commit": git_commit(), "groups": len(g),
        "weather_only_20_layouts": summary, "mae_diff_vs_base_per_layout": diffs,
        "ensemble_4_layouts_mean": ens_mean, "ensemble_per_layout": ens, "per_layout": per}, indent=2), encoding="utf-8")

    for title, tab in (("WEATHER XGB, mean of 20 layouts", summary), ("WEATHER+CNN ENSEMBLE, mean of 4 layouts", ens_mean)):
        print(f"\n{title}")
        print(f"  {'variant':18s} {'MAE':>5s} {'sub-d':>5s} {'>=55':>5s} {'>=100':>6s} {'bias>=100':>9s} {'<35':>5s} {'caught':>6s} {'false':>6s} {'cat':>5s}")
        for v, r in tab["all"].items():
            print(f"  {v:18s} {r['mae']:5.2f} {tab['sub_daily'][v]['mae']:5.2f} {tab['pm_ge_55'][v]['mae']:5.1f} "
                  f"{tab['pm_ge_100'][v]['mae']:6.1f} {tab['pm_ge_100'][v]['bias']:+9.1f} {tab['pm_lt_35'][v]['mae']:5.1f} "
                  f"{r['unhealthy_recall']:6.0%} {r['unhealthy_false_alarm']:6.0%} {r['category_exact']:5.0%}")
    print("\nMAE base - variant per layout (positive = variant better), weather XGB:")
    for v, d in diffs.items():
        print(f"  {v:14s} mean {np.mean(d):+.2f}  better in {sum(x > 0 for x in d)}/{len(d)}")
    print("wrote", out)


if __name__ == "__main__":
    main()
