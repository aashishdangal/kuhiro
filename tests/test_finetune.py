import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image

from src.ingest import prepare_external as pe
from src.models import finetune as ft

AUG = {"crop_scale": [0.8, 1.0], "crop_ratio": [0.9, 1.1], "hflip": True}


def test_square_keeps_the_whole_frame():
    arr = np.zeros((300, 100, 3), dtype=np.uint8)
    arr[:30] = 255                                   # bright "sky" in the top 10% of a portrait
    out = ft._square(Image.fromarray(arr), 64)
    assert out.shape == (64, 64, 3) and out[:4].mean() > 200 and out[-4:].mean() < 20


def test_cached_images_reads_rows_and_augments_geometry_only(tmp_path):
    cache = np.lib.format.open_memmap(tmp_path / "c.npy", mode="w+", dtype=np.uint8, shape=(3, 32, 32, 3))
    cache[:] = np.arange(3, dtype=np.uint8)[:, None, None, None] * 50
    cache.flush()
    ds = ft.CachedImages(tmp_path / "c.npy", np.array([2, 0]), np.array([1.0, 2.0]), np.ones((2, 4)), True, AUG, 32)
    x, aux, y = ds[0]
    assert x.shape == (3, 32, 32) and x.dtype == torch.uint8
    assert int(x.float().mean()) == 100              # row 2, colour untouched by augmentation
    assert aux.shape == (4,) and float(y) == 1.0


def test_pmnet_with_and_without_aux_inputs():
    for n_aux in (0, 5):
        net = ft.PMNet("resnet18", n_aux, pretrained=False).eval()
        out = net(torch.randn(2, 3, 64, 64), torch.randn(2, n_aux))
        assert out.shape == (2,)


def test_pm25vision_index_converts_aqi_and_excludes_nepal_and_own_ids(tmp_path, monkeypatch):
    d = tmp_path / "pm25vision"
    d.mkdir()
    table = pa.table({"image_id": [1, 2, 3, 3, 4], "captured_at": ["2020-01-01"] * 5,
                      "latitude": [40.0, 27.7, 40.0, 40.0, 40.0], "longitude": [10.0, 85.3, 10.0, 10.0, 10.0],
                      "pm25": [100.0, 150.0, 50.0, 50.0, 520.0]})
    pq.write_table(table, d / "train.parquet")
    monkeypatch.setattr(pe, "RAW", tmp_path)
    out = pe.pm25vision(own_ids={"4"}).set_index("image_id")
    assert out.loc["1", "pm25_ugm3"] == 35.4 and out.loc["1", "excluded_reason"] == ""   # AQI 100 = 35.4 ug/m3 (legacy)
    assert "Nepal" in out.loc["2", "excluded_reason"]
    reasons = out.excluded_reason.tolist()
    assert reasons.count("duplicate image id") == 1
    assert "own pool" in out.loc["4", "excluded_reason"]


def test_decode_check_rejects_a_truncated_jpeg(tmp_path):
    good = tmp_path / "good.jpg"
    Image.fromarray(np.full((40, 40, 3), 128, dtype=np.uint8)).save(good, quality=90)
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(good.read_bytes()[:-200])          # cut the end off, like dhaka_290
    assert pe._decodes(good) and not pe._decodes(bad)
