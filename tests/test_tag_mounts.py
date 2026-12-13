import pandas as pd
import pytest

from src.ingest import tag_mounts as tm


def test_validate_windscreen_needs_glass_and_dashboard():
    assert tm.validate("windscreen", "dirty", "yes") == ("windscreen", "dirty", "yes")
    with pytest.raises(ValueError):
        tm.validate("windscreen", "", "yes")
    with pytest.raises(ValueError):
        tm.validate("windscreen", "clean", "")
    with pytest.raises(ValueError):
        tm.validate("roof", "", "")


def test_non_windscreen_drops_glass_fields():
    assert tm.validate("handheld", "dirty", "yes") == ("handheld", "", "no")


def test_record_appends_and_newest_wins(tmp_path):
    path = tmp_path / "tags.csv"
    tm.record("s1", "windscreen", "clean", "no", path)
    tm.record("s1", "outside", "", "", path)
    assert len(path.read_text().splitlines()) == 3          # header + two rows, nothing rewritten
    assert tm.load_tags(path)["s1"]["mount"] == "outside"


def test_load_sequences_only_on_disk_highest_pm_first(tmp_path):
    c = pd.DataFrame({"sequence": ["a", "a", "a", "b", "c"], "image_id": ["1", "2", "3", "4", "5"],
                      "captured_at_utc": ["t1", "t2", "t3", "t1", "t1"], "pm25": ["50", "60", "55", "200", "300"],
                      "local_date": ["d"] * 5, "city": ["kathmandu_valley"] * 5})
    for seq, img in [("a", "1"), ("a", "3"), ("b", "4")]:
        (tmp_path / seq).mkdir(exist_ok=True)
        (tmp_path / seq / f"{img}.jpg").write_bytes(b"x")
    items = tm.load_sequences(c, tmp_path)
    assert [it["sequence"] for it in items] == ["b", "a"]    # c has nothing on disk
    assert items[1]["frames"] == ["1", "3"] and items[1]["n_frames"] == 3

