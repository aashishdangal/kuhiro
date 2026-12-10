"""Weather-only baseline for PM2.5 at photo time, and the month x hour mean it must beat.

What this is for
----------------
CLAUDE.md: "Report metrics next to baselines: 'month + hour' mean and weather-only
XGBoost. A model that doesn't beat them isn't a result." This script is those two
baselines. It contains no image features at all, on purpose: it measures how much of
Kathmandu's PM2.5 is predictable from the calendar and the weather alone, which is the
bar any photo model has to clear before the photo can be said to contribute anything.

Three decisions worth knowing about
-----------------------------------
1. **Split by DAY, never by group or row.** Photos minutes apart are near-duplicates and
   a drive-hour shares one label, so a random split would put the same haze episode on
   both sides. Days are assigned whole, which keeps every group intact (CLAUDE.md).
2. **The target is log1p(pm25), the metrics are ug/m3.** Back-transforming the mean of a
   log target is biased low, so predictions are corrected with **Duan's smearing
   estimator** - the mean of exp(residual) on the training set - and the factor is
   reported, not hidden.
3. **Metrics per tier, never pooled** (D53). A tier-A label and a tier-L label are not
   the same measurement, so an MAE averaged over both means little.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

# XGBoost on macOS needs the OpenMP runtime (`brew install libomp`), which is a
# system-level install. Without it we use scikit-learn's histogram gradient boosting:
# the same algorithm family, built in, and for a 471-row baseline the choice of
# implementation is not what decides the answer. Which one ran is recorded in
# metrics.json, so a number can never be quoted against the wrong library.
try:
    from xgboost import XGBRegressor

    GRADIENT_BOOSTING = "xgboost"
except Exception:  # ImportError, or the dylib failing to load
    from sklearn.ensemble import HistGradientBoostingRegressor

    GRADIENT_BOOSTING = "sklearn_hist_gradient_boosting"

from src.models.dataset import (FEATURES, SUB_DAILY_TIERS, build, distance_bin,
                                humidity_bucket)

SEED = 20261210
TEST_DAY_FRACTION = 0.15

# US EPA PM2.5 breakpoints, for category accuracy only. NOTE (D18): Nepal's official
# method is still unverified, so this is a comparison aid, not the project's AQI.
CATEGORIES = [(0.0, 12.0, "good"), (12.0, 35.4, "moderate"), (35.4, 55.4, "usg"),
              (55.4, 150.4, "unhealthy"), (150.4, 250.4, "very_unhealthy"),
              (250.4, 10_000.0, "hazardous")]


def category(pm25: float) -> str:
    for low, high, name in CATEGORIES:
        if low <= pm25 < high:
            return name
    return "hazardous"


def spearman(a: list[float], b: list[float]) -> float:
    """Rank correlation with tie-averaged ranks."""
    def ranks(values: list[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            shared = (i + j) / 2 + 1
            for k in range(i, j + 1):
                out[order[k]] = shared
            i = j + 1
        return out

    if len(a) < 3:
        return float("nan")
    ra, rb = ranks(a), ranks(b)
    ma, mb = statistics.fmean(ra), statistics.fmean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else float("nan")


def score(actual: list[float], predicted: list[float]) -> dict:
    """MAE and RMSE in ug/m3, R2, Spearman, category accuracy."""
    if not actual:
        return {"n": 0}
    errors = [p - a for a, p in zip(actual, predicted)]
    mean = statistics.fmean(actual)
    ss_total = sum((a - mean) ** 2 for a in actual)
    ss_residual = sum(e ** 2 for e in errors)
    return {
        "n": len(actual),
        "mae_ugm3": statistics.fmean(abs(e) for e in errors),
        "rmse_ugm3": math.sqrt(statistics.fmean(e ** 2 for e in errors)),
        "bias_ugm3": statistics.fmean(errors),
        "r2": 1 - ss_residual / ss_total if ss_total else float("nan"),
        "spearman": spearman(actual, predicted),
        "category_accuracy": statistics.fmean(
            1.0 if category(a) == category(p) else 0.0 for a, p in zip(actual, predicted)
        ),
        "actual_median": statistics.median(actual),
    }


# --- baseline 1: the mean by month x hour -----------------------------------------

class MonthHourMean:
    """Mean PM2.5 by (month, hour), falling back to month, then hour, then overall.

    The fallback matters more than it looks: 101 days give 12 x 24 = 288 possible cells,
    so most are empty and a naive lookup would have no answer for much of the test set.
    Falling back is what makes this a fair baseline rather than a straw man.
    """

    def fit(self, rows: list[dict]) -> "MonthHourMean":
        self.by_month_hour = self._means(rows, lambda r: (r["month"], r["hour"]))
        self.by_month = self._means(rows, lambda r: r["month"])
        self.by_hour = self._means(rows, lambda r: r["hour"])
        self.overall = statistics.fmean(r["pm25"] for r in rows)
        return self

    @staticmethod
    def _means(rows: list[dict], key) -> dict:
        grouped: dict = defaultdict(list)
        for row in rows:
            grouped[key(row)].append(row["pm25"])
        return {k: statistics.fmean(v) for k, v in grouped.items()}

    def predict(self, rows: list[dict]) -> list[float]:
        out = []
        for row in rows:
            out.append(
                self.by_month_hour.get((row["month"], row["hour"]))
                or self.by_month.get(row["month"])
                or self.by_hour.get(row["hour"])
                or self.overall
            )
        return out


# --- baseline 2: weather-only gradient boosting -----------------------------------

class WeatherOnly:
    """XGBoost on weather + cyclic time, trained on log1p(pm25).

    `smearing` is Duan's estimator: the mean of exp(training residual). Without it,
    exp(prediction) - 1 estimates the MEDIAN, not the mean, and is biased low - the bias
    CLAUDE.md requires us to state.
    """

    def __init__(self, seed: int = SEED) -> None:
        if GRADIENT_BOOSTING == "xgboost":
            self.model = XGBRegressor(
                n_estimators=400, learning_rate=0.05, max_depth=4,
                subsample=0.8, colsample_bytree=0.8,
                min_child_weight=5, reg_lambda=1.0,
                random_state=seed, n_jobs=4, objective="reg:squarederror",
            )
        else:
            # Matched as closely as the two libraries allow: same depth, rate and
            # regularisation role; min_samples_leaf stands in for min_child_weight.
            self.model = HistGradientBoostingRegressor(
                max_iter=400, learning_rate=0.05, max_depth=4,
                min_samples_leaf=5, l2_regularization=1.0,
                early_stopping=False, random_state=seed,
            )

    def fit(self, rows: list[dict]) -> "WeatherOnly":
        x = np.array([[row[f] for f in FEATURES] for row in rows], dtype=float)
        y = np.array([row["log_pm25"] for row in rows], dtype=float)
        self.model.fit(x, y)
        residuals = y - self.model.predict(x)
        self.smearing = float(np.mean(np.exp(residuals)))
        return self

    def predict(self, rows: list[dict]) -> list[float]:
        x = np.array([[row[f] for f in FEATURES] for row in rows], dtype=float)
        logs = self.model.predict(x)
        return [float(max(0.0, (math.exp(v) - 1.0) * self.smearing)) for v in logs]


# --- splitting --------------------------------------------------------------------

def chronological_split(rows: list[dict], fraction: float = TEST_DAY_FRACTION):
    """Last `fraction` of DAYS as test. Whole days, so no group straddles the boundary."""
    days = sorted({row["local_date"] for row in rows})
    cut = len(days) - max(1, round(len(days) * fraction))
    test_days = set(days[cut:])
    train = [r for r in rows if r["local_date"] not in test_days]
    test = [r for r in rows if r["local_date"] in test_days]
    return train, test, sorted(test_days)


def breakdowns(rows: list[dict], predicted: list[float]) -> dict:
    """Metrics split by every covariate the project requires them split by."""
    axes = {
        "tier": lambda r: r["tier"],
        "season": lambda r: r["season"],
        "city": lambda r: r["city"],
        "humidity_bucket": lambda r: humidity_bucket(r["relative_humidity_2m"]),
        "distance_bin": lambda r: distance_bin(r["station_km"]),
    }
    out: dict = {}
    for name, key in axes.items():
        buckets: dict = defaultdict(lambda: ([], []))
        for row, prediction in zip(rows, predicted):
            actual, predicted_list = buckets[key(row)]
            actual.append(row["pm25"])
            predicted_list.append(prediction)
        out[name] = {k: score(a, p) for k, (a, p) in sorted(buckets.items())}
    return out


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def run(out_dir: Path, tiers: tuple[str, ...] = SUB_DAILY_TIERS) -> dict:
    rows = build(tiers)
    train, test, test_days = chronological_split(rows)

    models = {"month_hour_mean": MonthHourMean(), "weather_only_xgboost": WeatherOnly()}
    results: dict = {}
    predictions: dict = {}
    for name, model in models.items():
        model.fit(train)
        predicted = model.predict(test)
        predictions[name] = predicted
        results[name] = {"holdout": score([r["pm25"] for r in test], predicted),
                         "by": breakdowns(test, predicted)}
    results["weather_only_xgboost"]["smearing_factor"] = models["weather_only_xgboost"].smearing

    # Grouped cross-validation by DAY, because one 15-day holdout on 101 days is a noisy
    # estimate. Days stay whole here too, so this is not a leakier number than the above.
    cv: dict = {name: [] for name in models}
    # Out-of-fold predictions: every row predicted by a model that never saw its day.
    # These, not the chronological holdout, are what the per-tier numbers come from.
    # The holdout turned out to be 100% tier L - Phora Durbar died on 2025-03-24, so the
    # most recent days can only be labelled by low-cost stations, and splitting on time
    # therefore splits on TIER as well. A per-tier metric from that split is impossible,
    # and an overall metric from it is a tier-L metric wearing a general label.
    oof: dict = {name: [None] * len(rows) for name in models}
    folds = GroupKFold(n_splits=5)
    groups = [row["local_date"] for row in rows]
    x_index = np.arange(len(rows))
    for train_idx, test_idx in folds.split(x_index, groups=groups):
        fold_train = [rows[i] for i in train_idx]
        fold_test = [rows[i] for i in test_idx]
        for name, factory in (("month_hour_mean", MonthHourMean),
                              ("weather_only_xgboost", WeatherOnly)):
            model = factory().fit(fold_train)
            predicted = model.predict(fold_test)
            cv[name].append(score([r["pm25"] for r in fold_test], predicted))
            for position, value in zip(test_idx, predicted):
                oof[name][position] = value
    results["cross_validation_by_day"] = {
        name: {
            "folds": scores,
            "mae_ugm3_mean": statistics.fmean(s["mae_ugm3"] for s in scores),
            "mae_ugm3_stdev": statistics.pstdev([s["mae_ugm3"] for s in scores]),
            "rmse_ugm3_mean": statistics.fmean(s["rmse_ugm3"] for s in scores),
            "r2_mean": statistics.fmean(s["r2"] for s in scores),
            "spearman_mean": statistics.fmean(s["spearman"] for s in scores),
        }
        for name, scores in cv.items()
    }

    # Pooled out-of-fold scores and, crucially, the per-tier breakdown.
    results["out_of_fold"] = {
        name: {"overall": score([r["pm25"] for r in rows], predictions_list),
               "by": breakdowns(rows, predictions_list)}
        for name, predictions_list in oof.items()
    }

    # What the weather model leaned on. Useful mainly as a check on the D56 humidity
    # finding: if humidity dominates with the sign D56 measured, that is the confound
    # the paper has to discuss, not a discovery.
    booster = models["weather_only_xgboost"].model
    if hasattr(booster, "feature_importances_"):
        importance = sorted(zip(FEATURES, booster.feature_importances_.tolist()),
                            key=lambda pair: -pair[1])
        results["feature_importance"] = [{"feature": f, "gain_share": round(v, 4)}
                                         for f, v in importance[:12]]
    else:
        # HistGradientBoosting exposes no native importances, so permutation importance
        # on the TRAINING set stands in. It is a different quantity and is labelled as one.
        from sklearn.inspection import permutation_importance

        x = np.array([[row[f] for f in FEATURES] for row in train], dtype=float)
        y = np.array([row["log_pm25"] for row in train], dtype=float)
        permuted = permutation_importance(booster, x, y, n_repeats=10,
                                          random_state=SEED, scoring="r2")
        importance = sorted(zip(FEATURES, permuted.importances_mean.tolist()),
                            key=lambda pair: -pair[1])
        results["feature_importance"] = [
            {"feature": f, "permutation_r2_drop": round(v, 4)} for f, v in importance[:12]
        ]

    results["data"] = {
        "label_groups": len(rows),
        "tiers_included": list(tiers),
        "tier_counts": dict(Counter(r["tier"] for r in rows)),
        "city_counts": dict(Counter(r["city"] for r in rows)),
        "season_counts": dict(Counter(r["season"] for r in rows)),
        "distinct_days": len({r["local_date"] for r in rows}),
        "date_range": [min(r["local_date"] for r in rows), max(r["local_date"] for r in rows)],
        "pm25_median": statistics.median([r["pm25"] for r in rows]),
        "pm25_at_or_above_100": sum(1 for r in rows if r["pm25"] >= 100),
        "train_groups": len(train),
        "test_groups": len(test),
        "test_days": test_days,
        "test_season_counts": dict(Counter(r["season"] for r in test)),
        "test_tier_counts": dict(Counter(r["tier"] for r in test)),
    }
    results["setup"] = {"seed": SEED, "git_commit": git_commit(),
                        "gradient_boosting": GRADIENT_BOOSTING,
                        "target": "log1p(pm25), back-transformed with Duan smearing",
                        "split": f"chronological, last {TEST_DAY_FRACTION:.0%} of days",
                        "features": FEATURES}

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2) + "\n",
                                          encoding="utf-8")

    # Out-of-fold predictions, so every figure and any later check is made from the same
    # numbers metrics.json reports rather than from a fresh, slightly different fit.
    with (out_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["label_group", "local_date", "month", "hour", "tier", "city",
                         "season", "station_km", "relative_humidity_2m", "pm25_actual",
                         "pm25_month_hour_mean", "pm25_weather_only"])
        for index, row in enumerate(rows):
            writer.writerow([
                row["label_group"], row["local_date"], row["month"], row["hour"],
                row["tier"], row["city"], row["season"], f"{row['station_km']:.2f}",
                f"{row['relative_humidity_2m']:.1f}", f"{row['pm25']:.2f}",
                f"{oof['month_hour_mean'][index]:.2f}",
                f"{oof['weather_only_xgboost'][index]:.2f}",
            ])
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=Path("experiments/20261210-weather-only-baseline"))
    parser.add_argument("--tiers", default=",".join(SUB_DAILY_TIERS))
    args = parser.parse_args()
    results = run(args.out, tuple(t.strip() for t in args.tiers.split(",") if t.strip()))

    data, cv = results["data"], results["cross_validation_by_day"]
    print(f"{data['label_groups']} label groups, {data['distinct_days']} days, "
          f"tiers {data['tier_counts']}")
    print(f"train {data['train_groups']}  test {data['test_groups']} "
          f"({len(data['test_days'])} days)\n")
    print(f"{'model':24} {'MAE':>7} {'RMSE':>7} {'R2':>7} {'rho':>7}   (holdout)")
    for name in ("month_hour_mean", "weather_only_xgboost"):
        s = results[name]["holdout"]
        print(f"{name:24} {s['mae_ugm3']:>7.2f} {s['rmse_ugm3']:>7.2f} "
              f"{s['r2']:>7.3f} {s['spearman']:>7.3f}")
    print(f"\n{'model':24} {'MAE':>7} {'+-':>6} {'R2':>7} {'rho':>7}   (5-fold by day)")
    for name in ("month_hour_mean", "weather_only_xgboost"):
        s = cv[name]
        print(f"{name:24} {s['mae_ugm3_mean']:>7.2f} {s['mae_ugm3_stdev']:>6.2f} "
              f"{s['r2_mean']:>7.3f} {s['spearman_mean']:>7.3f}")
    print(f"\nsmearing factor: {results['weather_only_xgboost']['smearing_factor']:.4f}")
    print("top features:", ", ".join(f["feature"] for f in results["feature_importance"][:6]))
    print(f"\nWrote {args.out / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
