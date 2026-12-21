"""Fold layouts (D98): a seeded dealing order still keeps whole months together and balanced."""
from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.models.layout_repeats import relayout, summarise_differences
from src.models.splits import assign_folds


def _groups(n_months=12, per=10):
    rows = []
    for m in range(n_months):
        for j in range(per + m):           # months of different sizes
            d = date(2024, 1, 1) + timedelta(days=31 * m + j % 28)
            rows.append({"group": f"g{m}_{j}", "day": d, "month": d.strftime("%Y-%m"),
                         "pm25": 120.0 if j == 0 else 30.0})
    return pd.DataFrame(rows)


def test_no_seed_is_the_official_largest_first_layout():
    g = _groups()
    assert assign_folds(g, 5, 100) == assign_folds(g, 5, 100, None)


def test_seeded_layout_is_deterministic_and_differs():
    g = _groups()
    a, b = assign_folds(g, 5, 100, 1), assign_folds(g, 5, 100, 1)
    assert a == b
    assert any(assign_folds(g, 5, 100, s) != assign_folds(g, 5, 100) for s in range(2, 8))


def test_seeded_layout_keeps_months_whole_and_uses_every_fold():
    g = _groups()
    fold_of = assign_folds(g, 5, 100, 3)
    assert set(fold_of) == set(g.month)            # one fold per month, so a month never splits
    assert set(fold_of.values()) == set(range(5))
    sizes = g.month.map(fold_of).value_counts()
    assert sizes.max() / sizes.min() < 2           # still balanced


def test_relayout_keeps_official_folds_for_layout_zero():
    g = _groups().assign(fold=7.0)
    assert (relayout(g, 5, 100, None).fold == 7).all()
    assert set(relayout(g, 5, 100, 4).fold) == set(range(5))


def test_summary_counts_positive_layouts():
    def r(x, ex):
        return {"differences": {k: {"mae_difference": x, "excludes_zero": ex} for k in ["all", "tier_AB", "glass_free"]}}
    s = summarise_differences([r(0.5, False), r(-0.2, False), r(1.0, True)])
    assert s["all"]["positive_layouts"] == 2 and s["all"]["ci_excludes_zero_layouts"] == 1
    assert np.isclose(s["all"]["mean"], 0.43)
