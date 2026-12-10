"""How many in-season observations does the model need before it stops failing there?

The question this answers
-------------------------
Winter has 10 label groups and the weather-only baseline fails on it (MAE 40.6, rho
-0.369, D62). "Collect more winter data" is obvious; "collect how much" is not, and
guessing it wastes a season that only comes once a year.

The method
----------
Winter itself is too small to learn a curve from, so the curve is learned from the
seasons we DO have, and read across. For a target season:

  1. hold out a random 30% of its DAYS as the test set,
  2. train on every other season in full, plus `k` of the target season's training days,
  3. measure error on the held-out target-season days, for k = 0, 2, 4, 8, 16, 32 days,
  4. repeat over many seeds and average, because at small k the draw matters enormously.

k is counted in DAYS, not observations, because that is how photography actually happens
- you go out on a day - and because days are the split unit, so a day is the smallest
honest increment.

What it cannot tell us
----------------------
Winter may be harder than the seasons the curve is fitted on: it is the inversion season,
the variance is larger, and the driver (boundary-layer height) is missing from the
features entirely (D56). So a number read off this curve is a **lower bound** on what
winter needs, never a promise.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from src.models.dataset import SUB_DAILY_TIERS, build
from src.models.weather_baseline import MonthHourMean, WeatherOnly, score

SEED = 20261210
K_DAYS = [0, 2, 4, 8, 16, 32]
REPEATS = 25
TEST_DAY_FRACTION = 0.30


def days_of(rows: list[dict]) -> list[str]:
    return sorted({row["local_date"] for row in rows})


def curve(rows: list[dict], season: str, repeats: int = REPEATS) -> dict:
    """Error on held-out days of `season`, as training days of that season are added."""
    in_season = [r for r in rows if r["season"] == season]
    other = [r for r in rows if r["season"] != season]
    season_days = days_of(in_season)
    if len(season_days) < 4:
        return {"season": season, "skipped": "too few days to hold any out",
                "days": len(season_days), "groups": len(in_season)}

    results: dict[int, list[dict]] = defaultdict(list)
    for repeat in range(repeats):
        rng = random.Random(SEED + repeat)
        shuffled = season_days[:]
        rng.shuffle(shuffled)
        n_test = max(1, round(len(shuffled) * TEST_DAY_FRACTION))
        test_days = set(shuffled[:n_test])
        pool = shuffled[n_test:]                      # days available to train on
        test = [r for r in in_season if r["local_date"] in test_days]
        actual = [r["pm25"] for r in test]

        for k in K_DAYS:
            if k > len(pool):
                continue
            chosen = set(pool[:k])                    # already shuffled, so this is random
            train = other + [r for r in in_season if r["local_date"] in chosen]
            model = WeatherOnly().fit(train)
            results[k].append(score(actual, model.predict(test)))

    out = {"season": season, "total_groups": len(in_season), "total_days": len(season_days),
           "test_day_fraction": TEST_DAY_FRACTION, "repeats": repeats, "points": []}
    for k in K_DAYS:
        if not results[k]:
            continue
        maes = [s["mae_ugm3"] for s in results[k]]
        rhos = [s["spearman"] for s in results[k] if s["spearman"] == s["spearman"]]
        groups_added = statistics.fmean(
            [len([r for r in in_season if r["local_date"] in set(days_of(in_season)[:k])])]
        ) if k else 0.0
        out["points"].append({
            "train_days_in_season": k,
            "approx_groups_added": round(groups_added),
            "mae_ugm3_mean": statistics.fmean(maes),
            "mae_ugm3_stdev": statistics.pstdev(maes),
            "spearman_mean": statistics.fmean(rhos) if rhos else float("nan"),
            "n_fits": len(maes),
        })
    return out


def run(out_dir: Path) -> dict:
    rows = build(SUB_DAILY_TIERS)
    per_season = {r["season"]: 0 for r in rows}
    for r in rows:
        per_season[r["season"]] += 1

    results = {
        "setup": {"seed": SEED, "repeats": REPEATS, "k_days": K_DAYS,
                  "unit": "label groups; k counted in DAYS of the target season"},
        "season_sizes": {s: {"groups": n, "days": len(days_of([r for r in rows
                                                               if r["season"] == s]))}
                         for s, n in sorted(per_season.items())},
        "curves": {},
    }
    for season in ("post-monsoon", "monsoon", "pre-monsoon", "winter"):
        results["curves"][season] = curve([r for r in rows], season)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "season_curve.json").write_text(json.dumps(results, indent=2) + "\n",
                                               encoding="utf-8")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=Path("experiments/20261210-weather-only-baseline"))
    args = parser.parse_args()
    results = run(args.out)

    print("season sizes (sub-daily label groups):")
    for season, info in results["season_sizes"].items():
        print(f"   {season:14} {info['groups']:>4} groups over {info['days']:>3} days")
    for season, c in results["curves"].items():
        if c.get("skipped"):
            print(f"\n{season}: SKIPPED - {c['skipped']} "
                  f"({c['groups']} groups, {c['days']} days)")
            continue
        print(f"\n{season}: {c['total_groups']} groups over {c['total_days']} days, "
              f"{c['repeats']} repeats")
        print(f"   {'train days':>11} {'MAE':>8} {'+-':>7} {'rho':>8}")
        for point in c["points"]:
            print(f"   {point['train_days_in_season']:>11} "
                  f"{point['mae_ugm3_mean']:>8.2f} {point['mae_ugm3_stdev']:>7.2f} "
                  f"{point['spearman_mean']:>8.3f}")
    print(f"\nWrote {args.out / 'season_curve.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
