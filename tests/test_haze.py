import math

import numpy as np
import pytest
from PIL import Image

from src.features import haze

P = {"size": 512, "dark_patch": 15, "omega": 0.95, "top_fraction": 0.33,
     "sky_rows": 0.40, "min_sky_frac": 0.02}


def scene(h=300, w=400):
    """Blue sky over a colourful, detailed street, values in [0, 1]."""
    rng = np.random.default_rng(1)
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[: h // 3] = [0.35, 0.55, 0.90]
    img[h // 3:] = rng.uniform(0.0, 0.8, (h - h // 3, w, 3))
    return img


def hazy(img, t=0.4, airlight=0.85):
    """Koschmieder's haze model: I = J*t + A*(1 - t)."""
    return img * t + airlight * (1 - t)


def test_haze_moves_features_the_right_way():
    clear, foggy = haze.features(scene(), P), haze.features(hazy(scene()), P)
    assert foggy["dcp_mean"] > clear["dcp_mean"]
    assert foggy["trans_mean"] < clear["trans_mean"]
    assert foggy["rms_contrast"] < clear["rms_contrast"]
    assert foggy["sat_mean"] < clear["sat_mean"]
    assert foggy["dynamic_range"] < clear["dynamic_range"]
    assert foggy["sky_blueness"] < clear["sky_blueness"]


def test_all_columns_present_and_finite_with_sky():
    f = haze.features(scene(), P)
    assert list(f) == haze.FEATURE_COLUMNS
    assert all(math.isfinite(v) for v in f.values())


def test_no_sky_leaves_sky_features_missing():
    dark_street = np.random.default_rng(2).uniform(0, 0.3, (200, 300, 3)).astype(np.float32)
    f = haze.features(dark_street, P)
    assert f["sky_frac"] < P["min_sky_frac"]
    assert math.isnan(f["sky_lum"]) and math.isnan(f["sky_blueness"])


def test_brightness_alone_is_not_detail_loss():
    """Dimming a photo must not look like haze to the normalised gradient."""
    img = scene()
    assert haze.features(img * 0.5, P)["grad_mean"] == pytest.approx(
        haze.features(img, P)["grad_mean"], rel=0.05)


def test_load_rgb_applies_exif_rotation(tmp_path):
    arr = (scene(100, 200) * 255).astype(np.uint8)          # wide image
    im = Image.fromarray(arr)
    exif = im.getexif(); exif[0x0112] = 6                  # "rotate 90 deg" flag, as phones write
    path = tmp_path / "x.jpg"; im.save(path, exif=exif)
    assert haze.load_rgb(path, 512).shape[:2] == (200, 100)  # comes back upright (tall)
