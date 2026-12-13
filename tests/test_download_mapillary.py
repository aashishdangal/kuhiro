import io
import json

import pandas as pd
from PIL import Image

from src.ingest import download_mapillary as dm


def jpeg(size=(1024, 768)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (120, 130, 140)).save(buf, "JPEG")
    return buf.getvalue()


def candidates():
    return pd.DataFrame({
        "image_id": ["1", "2", "3", "4"], "sequence": ["s1", "s1", "s2", "s3"],
        "label_tier": ["B", "L", "W", "A"], "pm25": ["40", "150", "300", "90"],
        "label_group": ["g1", "g1", "g2", "g3"], "city": ["kathmandu_valley"] * 3 + ["pokhara"]})


def test_plan_highest_pm_first_sub_daily_only(tmp_path):
    todo = dm.plan(candidates(), dm.SUB_DAILY, None, tmp_path, None)
    assert list(todo.image_id) == ["2", "4", "1"]          # W excluded, PM descending
    assert list(dm.plan(candidates(), dm.SUB_DAILY + ["W"], None, tmp_path, None).image_id)[0] == "3"
    assert list(dm.plan(candidates(), dm.SUB_DAILY, "pokhara", tmp_path, None).image_id) == ["4"]


def test_plan_skips_images_on_disk(tmp_path):
    (tmp_path / "s1").mkdir()
    (tmp_path / "s1" / "2.jpg").write_bytes(b"x")
    assert "2" not in set(dm.plan(candidates(), dm.SUB_DAILY, None, tmp_path, None).image_id)


def test_check_image():
    assert dm.check_image(jpeg()) == ""
    assert dm.check_image(jpeg((100, 80))).startswith("too small")
    assert dm.check_image(b"not an image").startswith("unreadable")


class FakeResponse:
    def __init__(self, status, body=b"", data=None):
        self.status_code, self.content, self._data = status, body, data

    def json(self):
        return self._data


class FakeSession:
    def __init__(self, image_bytes):
        self.image_bytes = image_bytes

    def get(self, url, timeout=60, **kwargs):
        if url.startswith("https://graph"):
            return FakeResponse(200, data={"thumb_1024_url": "https://cdn/x.jpg"})
        return FakeResponse(200, self.image_bytes)


def row(image_id="9", sequence="seqA"):
    return next(pd.DataFrame({"image_id": [image_id], "sequence": [sequence]}).itertuples(index=False))


def test_fetch_one_writes_once_with_attribution(tmp_path, monkeypatch):
    monkeypatch.setenv("MAPILLARY_TOKEN", "t")
    assert dm.fetch_one(FakeSession(jpeg()), "https://graph", row(), tmp_path) == "ok"
    assert (tmp_path / "seqA" / "9.jpg").exists()
    record = json.loads((tmp_path / "ATTRIBUTION.jsonl").read_text().splitlines()[0])
    assert record["licence"].startswith("CC-BY-SA") and "t" not in record.values()
    assert dm.fetch_one(FakeSession(jpeg()), "https://graph", row(), tmp_path) == "exists"


def test_fetch_one_never_writes_a_broken_image(tmp_path, monkeypatch):
    monkeypatch.setenv("MAPILLARY_TOKEN", "t")
    assert dm.fetch_one(FakeSession(b"garbage"), "https://graph", row(), tmp_path).startswith("rejected")
    assert not (tmp_path / "seqA" / "9.jpg").exists()
    assert "unreadable" in (tmp_path / "rejected.jsonl").read_text()
