from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

from src.models import photo_baselines as pb
from src.models.feature_policy import check_features


def test_local_day_hours_are_24_whole_utc_hours_of_the_nepal_day():
    hours = pb.local_day_hours(date(2024, 1, 15))
    assert len(hours) == 24 and all(h.minute == 0 for h in hours)
    assert hours[0] == datetime(2024, 1, 14, 19, tzinfo=timezone.utc)    # 00:45 NPT
    assert hours[-1] == datetime(2024, 1, 15, 18, tzinfo=timezone.utc)   # 23:45 NPT


def test_month_hour_falls_back_to_month_then_overall():
    tr = pd.DataFrame({"month": [1, 1, 2], "hour": [9, 10, 9], "log_pm25": [1.0, 3.0, 5.0]})
    te = pd.DataFrame({"month": [1, 1, 3, 2], "hour": [9, 15, 9, float("nan")]})
    assert list(pb.month_hour_predict(tr, te)) == [1.0, 2.0, 3.0, 5.0]


def test_smearing_corrects_the_low_bias_of_a_log_mean():
    rng = np.random.default_rng(0)
    y = rng.lognormal(3.5, 0.6, 5000)
    log_y = np.log1p(y)
    naive = pb.to_ugm3(np.full_like(log_y, log_y.mean()), 1.0).mean()
    fixed = pb.to_ugm3(np.full_like(log_y, log_y.mean()), pb.smear(log_y, np.full_like(log_y, log_y.mean()))).mean()
    assert naive < y.mean() * 0.9
    assert fixed == pytest.approx(y.mean(), rel=0.03)


def test_every_model_feature_list_passes_the_metadata_policy():
    for feats in pb.MODELS.values():
        check_features(feats)


def test_day_bootstrap_detects_a_clear_win_and_a_tie():
    rng = np.random.default_rng(1)
    n = 200
    oof = pd.DataFrame({"day": np.repeat(np.arange(40), 5), "pm25": rng.uniform(10, 100, n)})
    oof["bad"] = oof.pm25 + 20
    oof["good"] = oof.pm25 + rng.normal(0, 2, n)
    oof["twin"] = oof.pm25 + rng.normal(0, 2, n)        # same error size, independent mistakes
    win = pb.day_bootstrap(oof, "bad", "good", n_boot=500)
    tie = pb.day_bootstrap(oof, "good", "twin", n_boot=500)
    assert win["excludes_zero"] and win["mae_difference"] > 15
    assert not tie["excludes_zero"]
    assert win["n_days"] == 40
