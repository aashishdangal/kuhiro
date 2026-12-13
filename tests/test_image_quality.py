import numpy as np
from PIL import Image

from src.features import image_quality as iq

T = {"dark_frac": 0.6, "bright_frac": 0.6, "min_contrast": 12, "min_blur_var": 20,
     "max_abs_colour_cast": 40}


def save(tmp_path, array, name="x.jpg"):
    path = tmp_path / name
    Image.fromarray(array.astype(np.uint8)).save(path, quality=95)
    return path


def scene(h=384, w=512):
    """Blue sky on top, textured grey street below."""
    rng = np.random.default_rng(0)
    img = np.zeros((h, w, 3))
    img[: h // 3] = [110, 160, 220]
    img[h // 3:] = 90 + rng.integers(0, 80, (h - h // 3, w, 1))
    return img


def test_normal_scene_passes(tmp_path):
    assert iq.auto_flags(iq.measure(save(tmp_path, scene())), T) == []


def test_black_frame_is_dark_and_blank(tmp_path):
    flags = iq.auto_flags(iq.measure(save(tmp_path, np.zeros((300, 400, 3)))), T)
    assert "dark" in flags and "blank" in flags


def test_white_frame_is_overexposed(tmp_path):
    assert "overexposed" in iq.auto_flags(iq.measure(save(tmp_path, np.full((300, 400, 3), 255))), T)


def test_magenta_cast_is_colour_fault(tmp_path):
    img = scene()
    img[..., 1] *= 0.2                       # kill green: the magenta fault
    assert "colour_fault" in iq.auto_flags(iq.measure(save(tmp_path, img)), T)


def test_blurry_frame_flagged(tmp_path):
    img = np.tile(np.linspace(60, 200, 512), (384, 1))[..., None].repeat(3, axis=2)
    assert "blurry" in iq.auto_flags(iq.measure(save(tmp_path, img)), T)


def test_rotated_frame_has_positive_side_sky_margin(tmp_path):
    upright = iq.measure(save(tmp_path, scene(), "a.jpg"))["side_sky_margin"]
    rotated = iq.measure(save(tmp_path, np.rot90(scene()).copy(), "b.jpg"))["side_sky_margin"]
    assert upright < 0 < rotated


def test_wet_images_reads_precipitation(tmp_path):
    path = tmp_path / "weather.csv"
    path.write_text("photo_id,precipitation\n1,0.0\n2,0.3\n3,\n", encoding="utf-8")
    assert iq.wet_images(path) == {"2"}
