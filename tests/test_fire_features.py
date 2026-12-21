"""Fire features (D106): past fires only, inside the radius, vegetation only, gaps stay NaN."""
import math
from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.features.fire_features import features_at

ANCHOR = pd.Timestamp("2024-03-10 06:00", tz="UTC")
COVERED = {date(2024, 3, 1) + timedelta(days=k) for k in range(12)}


def det(rows):
    d = pd.DataFrame(rows, columns=["t", "latitude", "longitude", "frp", "type"])
    d["t"] = pd.to_datetime(d.t, utc=True)
    d = d.sort_values("t").reset_index(drop=True)
    return d, d.t.to_numpy().astype("datetime64[ns]")


def test_counts_past_vegetation_fires_inside_radius_only():
    d, t = det([
        ("2024-03-10 05:00", 27.70, 85.30, 2.0, 0),   # 1 h before, at the photo: counts everywhere
        ("2024-03-08 06:00", 27.70, 86.30, 5.0, 0),   # 48 h before, ~98 km east: 100/300 km, 72/168 h
        ("2024-03-10 07:00", 27.70, 85.30, 9.0, 0),   # AFTER the photo: never counts
        ("2024-03-10 04:00", 27.70, 85.31, 9.0, 2),   # static source: not a fire
        ("2024-03-01 06:00", 27.70, 85.30, 9.0, 0),   # 9 days before: outside 168 h
    ])
    f = features_at(d, t, 27.70, 85.30, ANCHOR, COVERED)
    assert f["fire_count_25km_24h"] == 1 and f["fire_frp_25km_24h"] == 2.0
    assert f["fire_count_100km_72h"] == 2 and f["fire_frp_100km_72h"] == 7.0
    assert f["fire_count_300km_168h"] == 2
    assert f["static_count_25km_168h"] == 1


def test_window_not_downloaded_is_missing_not_zero():
    d, t = det([("2024-03-10 05:00", 27.70, 85.30, 2.0, 0)])
    f = features_at(d, t, 27.70, 85.30, ANCHOR, COVERED - {date(2024, 3, 5)})
    assert all(math.isnan(v) for v in f.values())
