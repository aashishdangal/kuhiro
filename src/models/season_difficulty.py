"""Is winter genuinely hard for a weather-only model, or was it just under-sampled?

Why this exists
---------------
D62 reported "the model is worst in winter, MAE 40.6, rho -0.369" and used it to argue
that the missing boundary-layer height (D56) is the gap. That rested on **10** winter
observations in the photo test set, and on comparing ABSOLUTE errors between seasons
whose pollution levels differ by a factor of four. Both are bad reasons.

Station-hours give thousands of winter observations instead of ten, so the question can
be asked properly: train and test entirely on station-hours, split by day, and report
each season's error **relative to that season's own level** as well as in ug/m3. A season
with four times the pollution should be expected to carry larger absolute errors; that is
arithmetic, not a finding.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from src.models.station_hours import build
from src.models.weather_baseline import SEED, WeatherOnly, score

SEASONS = ("winter", "pre-monsoon", "monsoon", "post-monsoon")


def season_of(month: int) -> str:
    if month in (12, 1, 2):
        return "winter"
    if month in (3, 4, 5):
        return "pre-monsoon"
    if month in (6, 7, 8, 9):
        return "monsoon"
    return "post-monsoon"


def run(out_dir: Path) -> dict:
    rows, counts = build()
    for row in rows:
        row["season"] = season_of(row["month"])

    oof: list = [None] * len(rows)
    groups = [row["local_date"] for row in rows]
    for train_idx, test_idx in GroupKFold(n_splits=5).split(np.arange(len(rows)),
                                                            groups=groups):
        model = WeatherOnly().fit([rows[i] for i in train_idx])
        for position, value in zip(test_idx, model.predict([rows[i] for i in test_idx])):
            oof[position] = value

    buckets: dict[str, tuple[list, list]] = defaultdict(lambda: ([], []))
    for row, prediction in zip(rows, oof):
        actual, predicted = buckets[row["season"]]
        actual.append(row["pm25"])
        predicted.append(prediction)

    per_season = {}
    for season in SEASONS:
        actual, predicted = buckets[season]
        if not actual:
            continue
        s = score(actual, predicted)
        # Relative error: a season four times as polluted will carry four times the
        # absolute error for the same skill. This is the comparison D62 should have made.
        s["mae_over_median"] = s["mae_ugm3"] / s["actual_median"] if s["actual_median"] else None
        per_season[season] = s

    results = {
        "setup": {"seed": SEED, "rows": len(rows),
                  "days": len({r["local_date"] for r in rows}),
                  "split": "GroupKFold(5) by local_date, station-hours only, no photos",
                  "build_counts": dict(counts)},
        "overall": score([r["pm25"] for r in rows], oof),
        "by_season": per_season,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "season_difficulty.json").write_text(json.dumps(results, indent=2) + "\n",
                                                    encoding="utf-8")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=Path("experiments/20261210-weather-only-baseline"))
    args = parser.parse_args()
    results = run(args.out)
    print(f"{results['setup']['rows']:,} station-hours over "
          f"{results['setup']['days']:,} days\n")
    print(f"{'season':14} {'n':>7} {'MAE':>7} {'R2':>7} {'rho':>7} {'median':>8} {'MAE/median':>11}")
    for season, s in results["by_season"].items():
        print(f"{season:14} {s['n']:>7,} {s['mae_ugm3']:>7.2f} {s['r2']:>7.3f} "
              f"{s['spearman']:>7.3f} {s['actual_median']:>8.1f} {s['mae_over_median']:>11.2f}")
    o = results["overall"]
    print(f"{'ALL':14} {o['n']:>7,} {o['mae_ugm3']:>7.2f} {o['r2']:>7.3f} {o['spearman']:>7.3f}")
    print(f"\nWrote {args.out / 'season_difficulty.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
