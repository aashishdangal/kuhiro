"""The weather-only baseline, retrained on station-hours instead of photo-matched rows.

The comparison this makes
-------------------------
Both models are tested on exactly the same thing: the 471 photo-matched sub-daily label
groups, split by DAY with GroupKFold(5) - the same folds D62 used. Only the training data
differs.

  photo_matched   trains on the photo rows of the training days (what D62 did)
  station_hours   trains on every station-hour NOT falling on a test day, no photos at all

Excluding test DAYS from the station-hour training set is what keeps this honest: a
photo's label IS a station reading, so leaving that day in would hand the model the
answer. Day-level exclusion is the project's split rule and it covers that case.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from src.models.dataset import SUB_DAILY_TIERS, build as build_photos
from src.models.station_hours import build as build_station_hours
from src.models.weather_baseline import SEED, MonthHourMean, WeatherOnly, breakdowns, score


def run(out_dir: Path) -> dict:
    photos = build_photos(SUB_DAILY_TIERS)
    station_rows, counts = build_station_hours()

    by_day: dict[str, list[dict]] = defaultdict(list)
    for row in station_rows:
        by_day[row["local_date"]].append(row)

    names = ("month_hour_mean", "photo_matched", "station_hours")
    oof: dict[str, list] = {name: [None] * len(photos) for name in names}

    groups = [row["local_date"] for row in photos]
    for train_idx, test_idx in GroupKFold(n_splits=5).split(np.arange(len(photos)),
                                                            groups=groups):
        photo_train = [photos[i] for i in train_idx]
        photo_test = [photos[i] for i in test_idx]
        test_days = {photos[i]["local_date"] for i in test_idx}

        # Every station-hour except those on a test day. No photo is involved.
        station_train = [r for day, rows in by_day.items() if day not in test_days
                         for r in rows]

        fitted = {
            "month_hour_mean": MonthHourMean().fit(photo_train),
            "photo_matched": WeatherOnly().fit(photo_train),
            "station_hours": WeatherOnly().fit(station_train),
        }
        for name, model in fitted.items():
            for position, value in zip(test_idx, model.predict(photo_test)):
                oof[name][position] = value

    actual = [row["pm25"] for row in photos]
    results = {
        "setup": {
            "seed": SEED,
            "test_set": "the 471 photo-matched sub-daily label groups, GroupKFold(5) by day",
            "station_hour_rows": counts["usable"],
            "station_hour_winter_rows": sum(1 for r in station_rows
                                            if r["month"] in (12, 1, 2)),
            "station_hour_build_counts": dict(counts),
            "leakage_control": "station-hours on a test day are removed from that fold",
        },
        "models": {
            name: {"overall": score(actual, oof[name]), "by": breakdowns(photos, oof[name])}
            for name in names
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "retrained_metrics.json").write_text(json.dumps(results, indent=2) + "\n",
                                                    encoding="utf-8")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=Path("experiments/20261210-weather-only-baseline"))
    args = parser.parse_args()
    results = run(args.out)
    setup, models = results["setup"], results["models"]

    print(f"trained on {setup['station_hour_rows']:,} station-hours "
          f"({setup['station_hour_winter_rows']:,} winter); tested on 471 photo groups\n")
    print(f"{'model':18} {'MAE':>7} {'RMSE':>7} {'R2':>7} {'rho':>7} {'cat':>6}")
    for name, result in models.items():
        s = result["overall"]
        print(f"{name:18} {s['mae_ugm3']:>7.2f} {s['rmse_ugm3']:>7.2f} {s['r2']:>7.3f} "
              f"{s['spearman']:>7.3f} {s['category_accuracy']:>6.3f}")

    for axis in ("season", "tier"):
        print(f"\n--- by {axis} ---")
        keys = sorted({k for m in models.values() for k in m["by"][axis]})
        print(f"{axis:14} {'n':>4}   " + "".join(f"{n[:13]:>14}" for n in models))
        for key in keys:
            line = f"{key:14} "
            n = next((m['by'][axis][key]['n'] for m in models.values()
                      if key in m['by'][axis]), 0)
            line += f"{n:>4}   "
            for name in models:
                cell = models[name]["by"][axis].get(key)
                line += f"{cell['mae_ugm3']:>14.2f}" if cell else f"{'-':>14}"
            print(line)
    print(f"\nWrote {args.out / 'retrained_metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
