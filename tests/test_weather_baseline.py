"""Tests for the weather-only baseline. No training, no network - logic only."""

import math

import pytest

from src.models.dataset import distance_bin, humidity_bucket
from src.models.weather_baseline import (MonthHourMean, category, chronological_split,
                                         score, spearman)


def row(date: str, pm25: float = 20.0, month: int = 1, hour: int = 9, **extra) -> dict:
    return {"local_date": date, "pm25": pm25, "month": month, "hour": hour,
            "label_group": f"g{date}{hour}", **extra}


# ---- the split must never cut a day in half ------------------------------

def test_a_day_is_never_split_across_train_and_test():
    rows = [row(f"2026-01-{d:02d}", hour=h) for d in range(1, 21) for h in (9, 10, 11)]
    train, test, test_days = chronological_split(rows, 0.25)
    assert {r["local_date"] for r in train}.isdisjoint({r["local_date"] for r in test})
    assert len(test_days) == 5
    # every row of a test day is in test, none left behind in train
    assert all(r["local_date"] in test_days for r in test)


def test_the_test_days_are_the_LATEST_days_not_random_ones():
    rows = [row(f"2026-01-{d:02d}") for d in range(1, 11)]
    _train, _test, test_days = chronological_split(rows, 0.2)
    assert test_days == ["2026-01-09", "2026-01-10"]


def test_a_tiny_dataset_still_yields_a_test_set():
    train, test, _ = chronological_split([row("2026-01-01"), row("2026-01-02")], 0.15)
    assert len(train) == 1 and len(test) == 1


# ---- the month x hour baseline must always answer ------------------------

def test_it_uses_the_month_hour_cell_when_it_has_one():
    model = MonthHourMean().fit([row("2026-01-01", 40.0, 1, 9), row("2026-01-02", 60.0, 1, 9)])
    assert model.predict([row("2026-02-01", month=1, hour=9)]) == [50.0]


def test_an_unseen_month_hour_cell_falls_back_rather_than_failing():
    """101 days cannot fill 288 cells, so the fallback is what makes this a fair baseline."""
    model = MonthHourMean().fit([row("2026-01-01", 40.0, 1, 9)])
    # unseen hour, known month -> the month's mean
    assert model.predict([row("2026-01-05", month=1, hour=17)]) == [40.0]
    # nothing known at all -> the overall mean, never a crash and never a zero
    assert model.predict([row("2026-07-05", month=7, hour=3)]) == [40.0]


# ---- metrics -------------------------------------------------------------

def test_a_perfect_prediction_scores_perfectly():
    s = score([10.0, 20.0, 30.0], [10.0, 20.0, 30.0])
    assert s["mae_ugm3"] == 0.0 and s["r2"] == 1.0 and s["spearman"] == pytest.approx(1.0)


def test_mae_and_bias_are_different_things():
    s = score([10.0, 20.0], [15.0, 15.0])    # one over by 5, one under by 5
    assert s["mae_ugm3"] == 5.0
    assert s["bias_ugm3"] == 0.0             # cancels, which is exactly why both are reported


def test_predicting_the_mean_every_time_scores_r2_of_zero():
    s = score([10.0, 20.0, 30.0], [20.0, 20.0, 20.0])
    assert s["r2"] == pytest.approx(0.0)


def test_spearman_is_rank_based_so_a_monotonic_curve_is_perfect():
    assert spearman([1.0, 2.0, 3.0, 4.0], [1.0, 4.0, 9.0, 16.0]) == pytest.approx(1.0)


def test_spearman_handles_ties_without_dividing_by_zero():
    assert math.isnan(spearman([5.0, 5.0, 5.0], [1.0, 2.0, 3.0]))


# ---- EPA categories and buckets -----------------------------------------

def test_category_boundaries_follow_the_epa_table():
    assert category(11.9) == "good"
    assert category(12.0) == "moderate"
    assert category(35.4) == "usg"
    assert category(55.4) == "unhealthy"
    assert category(160.0) == "very_unhealthy"


def test_humidity_buckets_split_where_the_project_splits_them():
    assert humidity_bucket(59.9) == "<60"
    assert humidity_bucket(60.0) == "60-80"
    assert humidity_bucket(89.9) == "80-90"
    assert humidity_bucket(90.0) == ">90"


def test_distance_bins_match_the_two_km_robustness_subset():
    assert distance_bin(1.99) == "<2km"
    assert distance_bin(2.0) == "2-3km"
    assert distance_bin(4.9) == "3-5km"
