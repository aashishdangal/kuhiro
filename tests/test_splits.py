from datetime import date

import pandas as pd

from src.models import splits

CFG = {"n_folds": 3, "test_buffer_days": 1, "cv_gap_days": 1, "high_pm": 100}


def table(rows):
    g = pd.DataFrame(rows, columns=["source", "group", "day", "pm25"])
    g["tier"], g["photos"] = "B", 1
    g["month"] = g.day.map(lambda d: d.strftime("%Y-%m"))
    return g


def sample():
    rows = [("own", "o1", date(2024, 1, 10), 50)]
    rows += [("mapillary", f"m{i}", date(2024, 1, 9 + i), 40) for i in range(4)]        # 9..12 Jan
    rows += [("mapillary", f"n{i}", date(2023, m, 5), 120 if m == 2 else 30) for i, m in enumerate([2, 3, 4, 5, 6])]
    rows += [("commons", "c1", date(2023, 3, 31), 80), ("commons", "c2", date(2023, 4, 1), 80)]
    return table(rows)


def test_own_is_test_and_buffer_drops_neighbouring_days():
    g = splits.build(sample(), CFG)
    role = dict(zip(g.group, g.role))
    assert role["o1"] == "test"
    assert role["m0"] == role["m1"] == role["m2"] == "dropped_test_buffer"   # 9, 10, 11 Jan
    assert role["m3"] == "train"                                              # 12 Jan, 2 days away
    assert g.loc[g.role != "train", "fold"].isna().all()


def test_a_month_never_spans_two_folds():
    g = splits.build(sample(), CFG)
    t = g[g.role == "train"]
    assert (t.groupby("month").fold.nunique() == 1).all()


def test_cv_gap_drops_neighbours_across_a_month_edge():
    g = splits.build(sample(), CFG)
    fold_c1 = int(g.loc[g.group == "c1", "fold"].iloc[0])
    fold_c2 = int(g.loc[g.group == "c2", "fold"].iloc[0])
    if fold_c1 != fold_c2:                       # 31 Mar and 1 Apr are adjacent days
        assert not splits.train_mask(g, fold_c1, 1)[g.group == "c2"].any()
    assert not splits.train_mask(g, fold_c1, 0)[g.fold == fold_c1].any()


def test_build_is_deterministic():
    a, b = splits.build(sample(), CFG), splits.build(sample(), CFG)
    pd.testing.assert_frame_equal(a, b)


def test_folds_balance_high_pm_groups():
    rows = [("mapillary", f"g{m}", date(2023, m, 1), 150 if m <= 3 else 20) for m in range(1, 13)]
    g = splits.build(table(rows), CFG)
    assert sorted(g[g.pm25 >= 100].fold.tolist()) == [0, 1, 2]   # one high-PM month per fold


def test_own_test_from_moves_older_own_photos_into_training():
    rows = [("own", "old", date(2024, 1, 10), 50), ("own", "new", date(2024, 6, 10), 60)]
    rows += [("mapillary", "m_near_new", date(2024, 6, 11), 40), ("mapillary", "m_near_old", date(2024, 1, 11), 40)]
    rows += [("mapillary", f"n{i}", date(2023, m, 5), 30) for i, m in enumerate([2, 3, 4])]
    g = splits.build(table(rows), {**CFG, "own_test_from": "2024-06-01"})
    role = dict(zip(g.group, g.role))
    assert role["old"] == "train" and role["new"] == "test"
    assert role["m_near_new"] == "dropped_test_buffer"     # buffer follows the new test days only
    assert role["m_near_old"] == "train"
    assert g.loc[g.group == "old", "fold"].notna().all()   # the old own photo gets a CV fold
