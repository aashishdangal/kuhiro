"""Bad-day fix helpers (D108): weights follow the training label, inner folds are whole months."""
import numpy as np
import pandas as pd

from src.models.bad_day_fix import call_stats, inner_folds, weights


def test_mild_weights_by_band():
    assert weights(np.array([10.0, 60.0, 150.0]), "mild", 5).tolist() == [1.0, 2.0, 3.0]


def test_inverse_weights_favour_the_sparse_tail_and_respect_the_cap():
    pm = np.r_[np.full(90, 30.0) + np.arange(90) * 0.1, np.linspace(100, 400, 10)]
    w = weights(pm, "inv", 5.0)
    assert w[-1] > w[0] and w.max() <= 5.0


def test_inner_folds_never_split_a_month():
    days = pd.Series(pd.date_range("2023-01-01", "2023-06-30", freq="D"))
    f = inner_folds(pd.DataFrame({"day": days}))
    month = days.dt.strftime("%Y-%m")
    assert pd.Series(f).groupby(month.to_numpy()).nunique().max() == 1


def test_unhealthy_recall_and_false_alarm():
    true = pd.Series([20.0, 80.0, 90.0, 30.0])
    pred = pd.Series([60.0, 70.0, 40.0, 25.0])
    s = call_stats(true, pred)
    assert s["unhealthy_recall"] == 0.5 and s["unhealthy_false_alarm"] == 0.5
