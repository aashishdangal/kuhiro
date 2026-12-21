"""Multi-station blend (D113): weights, outlier rule, calibrated variant; DoENV hour keys."""
import pandas as pd

from src.label.blend_labels import blend_one
from src.label.station_hours import reading_key

CFG = {"min_for_outlier_check": 3, "outlier_ratio": 2.0, "min_km": 0.5}
FIT = {"k": 0.5, "b": 1.0}


def test_near_station_dominates_and_floor_applies():
    c = pd.DataFrame({"pm25": [100.0, 40.0], "km": [0.1, 4.0], "station_type": ["official", "official"]})
    r = blend_one(c, CFG, FIT)
    w_near, w_far = 1 / 0.5 ** 2, 1 / 4.0 ** 2
    assert abs(r["pm25_blend"] - (100 * w_near + 40 * w_far) / (w_near + w_far)) < 0.01


def test_outlier_dropped_only_with_three_or_more():
    three = pd.DataFrame({"pm25": [50.0, 55.0, 400.0], "km": [1.0, 1.0, 1.0], "station_type": ["official"] * 3})
    assert blend_one(three, CFG, FIT)["n_dropped"] == 1
    two = three.iloc[[0, 2]]
    assert blend_one(two, CFG, FIT)["n_dropped"] == 0


def test_calibrated_blend_corrects_lowcost_only():
    c = pd.DataFrame({"pm25": [100.0, 100.0], "km": [1.0, 1.0], "station_type": ["lowcost", "official"]})
    r = blend_one(c, CFG, FIT)
    assert r["pm25_blend"] == 100.0 and r["pm25_blend_cal"] == 75.0


def test_doenv_hour_runs_quarter_past():
    t = pd.Series(pd.to_datetime(["2025-01-01T00:20:00Z", "2025-01-01T00:10:00Z"], utc=True))
    assert list(reading_key(t, "doenv_hourly").dt.hour) == [0, 23]
    assert list(reading_key(t, "openaq_hourly").dt.hour) == [0, 0]
