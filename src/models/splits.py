"""Train / validation / test split by label group and day (D78).

Rules, and why:
- **Test = own iPhone photos only** (D75). They are never trained on or tuned on.
  With `own_test_from` (D84), only own photos on/after that date are test; earlier own
  photos join the training pool and its month-block folds.
- **Test buffer:** a training group within `test_buffer_days` of any own photo is dropped.
  Smog episodes last days; a training photo from the same episode would let the model learn
  that episode's look-and-label, then be "tested" on it.
- **Validation = month-block cross-validation.** Whole calendar months are the unit: every
  group of a month lands in the same fold, so each fold is a set of contiguous held-out
  months (CLAUDE.md: hold out contiguous time, never interleave days). With only ~150 distinct
  days and one month (Nov 2017) holding a fifth of the groups, a single held-out month would
  give a noisy score; five folds give every group one honest out-of-fold prediction.
- **Balanced folds:** months are dealt out largest first, each to the fold where it least
  increases the imbalance in group count and in high-PM groups. No randomness.
- **CV gap:** months touch at their edges (30 Nov / 1 Dec), so when fold k validates, training
  groups within `cv_gap_days` of any fold-k day are left out (`train_mask`).

Run:  python -m src.models.splits --config configs/splits.yaml
Writes data/splits/<name>/groups.csv (one row per label group) and meta.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import yaml

from src.models.pool import load_pool


def groups_table(pool: pd.DataFrame) -> pd.DataFrame:
    """One row per (source, label group) with its day, month, PM2.5 and tier."""
    g = pool.groupby(["source", "group"], as_index=False).agg(
        day=("day", "first"), pm25=("pm25", "first"), tier=("tier", "first"), photos=("pm25", "size"))
    g["month"] = g.day.map(lambda d: d.strftime("%Y-%m"))
    return g


def near_any(days: pd.Series, others: set[date], within: int) -> pd.Series:
    """True where a day is within `within` days of any day in `others`."""
    spread = {o + timedelta(days=k) for o in others for k in range(-within, within + 1)}
    return days.isin(spread)


def assign_folds(train: pd.DataFrame, n_folds: int, high_pm: float,
                 order_seed: int | None = None) -> dict[str, int]:
    """Deal whole months into folds, largest first, balancing groups and high-PM groups.

    `order_seed` (D98) deals the months in a seeded random order instead of largest first,
    giving another valid layout under the same balance rule. None = the official layout.
    """
    months = train.groupby("month").agg(n=("group", "size"), high=("pm25", lambda s: int((s >= high_pm).sum())))
    months = months.sort_values(["n", "high"], ascending=False, kind="stable")
    if order_seed is not None:
        months = months.sample(frac=1.0, random_state=order_seed)
    n_target = max(len(train) / n_folds, 1)
    h_target = max(months.high.sum() / n_folds, 1)
    load = [[0, 0] for _ in range(n_folds)]
    fold_of = {}
    for month, row in months.iterrows():
        cost = [(load[k][0] + row.n) / n_target + (load[k][1] + row.high) / h_target for k in range(n_folds)]
        k = cost.index(min(cost))
        load[k][0] += row.n
        load[k][1] += row.high
        fold_of[month] = k
    return fold_of


def build(groups: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Add `role` (train / test / dropped_test_buffer) and `fold` to the groups table."""
    g = groups.copy()
    is_test = g.source == "own"
    if cfg.get("own_test_from"):           # D84: own photos before this date train; later ones test
        is_test &= pd.to_datetime(g.day) >= pd.Timestamp(cfg["own_test_from"])
    test_days = set(g.loc[is_test, "day"])
    g["role"] = "train"
    g.loc[is_test, "role"] = "test"
    buffer = (g.role == "train") & near_any(g.day, test_days, cfg["test_buffer_days"])
    g.loc[buffer, "role"] = "dropped_test_buffer"
    fold_of = assign_folds(g[g.role == "train"], cfg["n_folds"], cfg["high_pm"])
    g["fold"] = g.month.map(fold_of).where(g.role == "train").astype("Int64")
    return g.sort_values(["role", "fold", "day", "source", "group"]).reset_index(drop=True)


def train_mask(g: pd.DataFrame, k: int, gap_days: int) -> pd.Series:
    """Training rows for validation fold k: other folds, minus groups within the gap of fold k."""
    val_days = set(g.loc[g.fold == k, "day"])
    other = (g.role == "train") & (g.fold != k)
    return other & ~near_any(g.day, val_days, gap_days)


def summary(g: pd.DataFrame, cfg: dict) -> dict:
    hi = cfg["high_pm"]
    folds = {}
    for k, f in g[g.role == "train"].groupby("fold"):
        folds[int(k)] = {
            "groups": len(f), "high_pm_groups": int((f.pm25 >= hi).sum()),
            "by_source": f.source.value_counts().to_dict(), "months": sorted(f.month.unique().tolist()),
            "train_groups_after_gap": int(train_mask(g, int(k), cfg["cv_gap_days"]).sum()),
        }
    roles = g.role.value_counts().to_dict()
    dropped = g[g.role == "dropped_test_buffer"]
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    return {"config": cfg, "git_commit": commit, "roles": roles, "folds": folds,
            "dropped_by_source": dropped.source.value_counts().to_dict(),
            "test": {"groups": int((g.role == "test").sum()),
                     "high_pm_groups": int(((g.role == "test") & (g.pm25 >= hi)).sum())}}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the label-group split.")
    ap.add_argument("--config", default="configs/splits.yaml")
    ap.add_argument("--data", default="data")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    g = build(groups_table(load_pool(Path(a.data))), cfg)
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    g.to_csv(out / "groups.csv", index=False)
    meta = summary(g, cfg)
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print("roles:", meta["roles"], "| dropped by source:", meta["dropped_by_source"])
    for k, f in meta["folds"].items():
        print(f"fold {k}: {f['groups']:3d} groups, {f['high_pm_groups']:2d} high, {f['by_source']}, "
              f"train after gap {f['train_groups_after_gap']}, months {len(f['months'])}")
    print("test:", meta["test"], "| wrote", out)


if __name__ == "__main__":
    main()
