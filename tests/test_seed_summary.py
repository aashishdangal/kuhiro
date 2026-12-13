import numpy as np
import pandas as pd
import pytest

from src.models import seed_summary as ss


def _run(tmp_path, name, preds, weather=None):
    d = tmp_path / name
    d.mkdir()
    n = len(preds)
    pd.DataFrame({"source": "mapillary", "group": [f"g{i}" for i in range(n)], "day": [f"2020-01-{i % 9 + 1:02d}" for i in range(n)],
                  "fold": 0, "tier": "L", "mount": "handheld", "pm25": 50.0,
                  "weather_xgb": weather if weather is not None else np.full(n, 60.0), "month_hour_mean": 55.0,
                  "cnn_x": preds}).to_csv(d / "oof_predictions.csv", index=False)
    return str(d)


def test_seed_average_is_the_mean_prediction(tmp_path):
    runs = {1: _run(tmp_path, "a", np.full(18, 40.0)), 2: _run(tmp_path, "b", np.full(18, 60.0))}
    t = ss.combine(runs, ["cnn_x"])
    assert np.allclose(t.cnn_x, 50.0)                        # errors of -10 and +10 cancel
    r = ss.summarise(t, runs, ["cnn_x"])["variants"]["cnn_x"]
    assert r["mae_per_seed"] == {1: 10.0, 2: 10.0} and r["seed_averaged"]["mae"] == 0.0


def test_runs_with_a_different_weather_bar_are_refused(tmp_path):
    runs = {1: _run(tmp_path, "a", np.full(18, 40.0)), 2: _run(tmp_path, "b", np.full(18, 40.0), weather=np.full(18, 70.0))}
    with pytest.raises(ValueError, match="weather bar"):
        ss.combine(runs, ["cnn_x"])
