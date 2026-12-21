"""Trailing-weather features (D102): past hours only, thin windows missing, gaps never guessed."""
from datetime import datetime, timedelta, timezone

import math

from src.models.improve_levers import LAG, trailing_features
from src.models.feature_policy import violations

T0 = datetime(2024, 1, 10, 6, tzinfo=timezone.utc)


def series(n_back: int, n_forward: int = 0, wind=2.0, rain=0.0, rh=80.0, p=1015.0) -> dict:
    out = {}
    for h in range(-n_forward, n_back):
        out[T0 - timedelta(hours=h)] = {"wind_speed_10m": str(wind), "precipitation": str(rain),
                                        "relative_humidity_2m": str(rh), "cloud_cover": "50",
                                        "pressure_msl": str(p)}
    return out


def test_full_windows_are_filled():
    f = trailing_features(series(72), T0)
    assert f["wind_mean_72h"] == 2.0
    assert f["calm_hours_24h"] == 24 and f["calm_hours_72h"] == 72
    assert f["hours_since_rain"] == 72            # censored at the longest window
    assert f["pressure_change_24h_hpa"] == 0.0


def test_future_hours_are_ignored():
    s = series(72)
    for h in range(1, 48):                         # a storm AFTER the photo must not leak in
        s[T0 + timedelta(hours=h)] = {"wind_speed_10m": "40", "precipitation": "9",
                                      "relative_humidity_2m": "100", "cloud_cover": "100", "pressure_msl": "990"}
    assert trailing_features(s, T0) == trailing_features(series(72), T0)


def test_thin_window_stays_missing():
    f = trailing_features(series(30), T0)          # 30 h cached: 24 h ok, 48/72 h too thin
    assert not math.isnan(f["wind_mean_24h"])
    assert math.isnan(f["wind_mean_48h"]) and math.isnan(f["rain_sum_72h"])


def test_hours_since_rain_counts_back_and_stops_at_a_gap():
    s = series(72)
    s[T0 - timedelta(hours=5)]["precipitation"] = "1.2"
    assert trailing_features(s, T0)["hours_since_rain"] == 5
    s = series(72)
    del s[T0 - timedelta(hours=3)]                 # gap before any rain: unknown, not "dry"
    assert math.isnan(trailing_features(s, T0)["hours_since_rain"])


def test_lag_names_pass_the_feature_policy():
    assert violations(LAG) == {}
