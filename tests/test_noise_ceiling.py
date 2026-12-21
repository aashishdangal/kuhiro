"""Tests for the label-noise floor (log.md D89)."""
import numpy as np
import pandas as pd

from src.report.noise_ceiling import dist_bin, expected_error, level_bin, lookup, station_pairs


def test_level_bins_are_monotone_and_cover_extremes():
    assert list(level_bin([0, 9.9, 10, 50, 179, 500])) == [0, 0, 1, 3, 6, 7]


def test_distance_bins_include_the_edges():
    assert list(dist_bin(pd.Series([0.0, 1.0, 1.5, 3.0, 5.0]))) == ["<=1km", "<=1km", "1-2km", "2-3km", "3-5km"]


def test_station_pairs_are_ordered_both_ways_and_within_radius():
    st = pd.DataFrame({"station_id": ["a", "b", "c"], "latitude": [27.70, 27.71, 28.70],
                       "longitude": [85.30, 85.30, 85.30]})
    p = station_pairs(st, 5)
    assert set(zip(p.site, p.labeller)) == {("a", "b"), ("b", "a")}       # c is ~110 km away


def test_a_group_falls_back_to_a_coarser_table_when_the_fine_one_is_thin():
    errors = pd.DataFrame({"resolution": "sub_daily", "dist_bin": "1-2km", "season": "winter",
                           "hour": [9] * 3 + [15] * 300, "level": 3, "abs_err": [100.0] * 3 + [10.0] * 300})
    g = pd.DataFrame({"resolution": ["sub_daily"], "dist_bin": ["1-2km"], "season": ["winter"],
                      "hour": [9], "level": [3]})
    out = expected_error(g, lookup(errors, min_n=200))
    # hour 9 has only 3 pairs, so the (season, level) table is used: mean of all 303 rows
    assert np.isclose(out.floor[0], (300 + 300 * 10) / 303)
    assert out.floor_basis[0] == "dist_bin+season+level"
