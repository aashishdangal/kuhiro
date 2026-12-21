"""Low-cost calibration (D112): TLS recovers a known power law; the label column is added, never replaced."""
import json

import numpy as np

from src.label.calibrate_lowcost import tls_loglog
from src.label.match_all import add_calibrated


def test_tls_recovers_power_law_despite_noise_in_both():
    rng = np.random.default_rng(0)
    true = np.exp(rng.uniform(np.log(10), np.log(300), 5000))
    low = 1.6 * true ** 0.95 * np.exp(rng.normal(0, 0.1, 5000))
    off = true * np.exp(rng.normal(0, 0.1, 5000))
    k, b = tls_loglog(low, off, np.ones(5000))
    assert abs(b - 1 / 0.95) < 0.03 and abs(k * 100 ** b - (100 / 1.6) ** (1 / 0.95)) < 3


def test_add_calibrated_only_touches_lowcost(tmp_path):
    f = tmp_path / "c.json"
    f.write_text(json.dumps({"k": 0.5, "b": 1.0}))
    rows = [{"pm25_ugm3": "100", "station_type": "lowcost"},
            {"pm25_ugm3": "100", "station_type": "official"},
            {"pm25_ugm3": "", "station_type": "lowcost"}]
    add_calibrated(rows, str(f))
    assert [r["pm25_ugm3"] for r in rows] == ["100", "100", ""]
    assert [r["pm25_ugm3_cal"] for r in rows] == ["50.00", "100", ""]
    assert [r["calibration"] for r in rows] == ["lowcost_to_official", "none", ""]
