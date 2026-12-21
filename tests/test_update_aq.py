"""Incremental OpenAQ update (D110): windows, merge, and a spike filter that leaves old hours alone."""
from datetime import datetime, timezone

from src.label.update_aq import fetch_from, last_hours, merge, new_spikes_only

S = {"spike_floor_pm25": 200, "spike_ratio": 4, "spike_gap_hours": 6}
NOW = datetime(2026, 12, 21, 12, tzinfo=timezone.utc)


def row(st, h, v):
    return {"station_id": st, "hour_utc": f"2026-12-{h}:00:00Z", "pm25": str(v), "n_sensors": "1", "source": "openaq"}


def test_window_starts_before_last_hour_and_skips_dead_stations():
    assert fetch_from("2026-12-08T14:00:00Z", NOW, 60, 48) == datetime(2026, 12, 6, 14, tzinfo=timezone.utc)
    assert fetch_from("2026-01-01T00:00:00Z", NOW, 60, 48) is None


def test_last_hours_per_station():
    assert last_hours([row("a", "01T01", 1), row("a", "01T05", 1), row("b", "01T02", 1)]) == {
        "a": "2026-12-01T05:00:00Z", "b": "2026-12-01T02:00:00Z"}


def test_merge_fresh_value_wins_and_counts():
    old = [row("a", "01T01", 10), row("a", "01T02", 20)]
    new = [row("a", "01T02", 25), row("a", "01T03", 30)]
    rows, added, replaced = merge(old, new)
    assert [r["pm25"] for r in rows] == ["10", "25", "30"] and (added, replaced) == (1, 1)


def test_spike_filter_only_removes_fresh_hours():
    old = [row("a", f"01T{h:02d}", 40) for h in range(0, 6)] + [row("a", "01T06", 900)] + [row("a", "01T07", 40)]
    fresh = [row("a", "01T10", 40), row("a", "01T11", 950), row("a", "01T12", 40)]
    rows, spikes = new_spikes_only(old + fresh, {(r["station_id"], r["hour_utc"]) for r in fresh}, S)
    kept = {r["hour_utc"] for r in rows}
    assert "2026-12-01T06:00:00Z" in kept                 # an old spike is not re-judged
    assert "2026-12-01T11:00:00Z" not in kept and len(spikes) == 1
