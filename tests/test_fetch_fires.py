"""FIRMS download planning (D106): only needed days, <= 5 per request, key never shown."""
from datetime import date, timedelta

from src.label.fetch_fires import chunks, mask, needed_days, pick_source


def test_needed_days_adds_the_lookback_once():
    d = date(2024, 3, 10)
    days = needed_days([d, d + timedelta(days=1)], 2)
    assert days == [date(2024, 3, 8), date(2024, 3, 9), date(2024, 3, 10), date(2024, 3, 11)]


def test_chunks_cap_at_five_and_break_on_gaps():
    run = [date(2024, 1, 1) + timedelta(days=i) for i in range(7)] + [date(2024, 2, 1)]
    assert chunks(run) == [(date(2024, 1, 1), 5), (date(2024, 1, 6), 2), (date(2024, 2, 1), 1)]


def test_every_needed_day_is_covered_exactly_once():
    days = needed_days([date(2023, 3, 1), date(2023, 3, 20), date(2023, 3, 22)], 7)
    covered = [s + timedelta(days=k) for s, n in chunks(days) for k in range(n)]
    assert covered == days


def test_sp_preferred_then_nrt_then_none():
    avail = {"VIIRS_SNPP_SP": (date(2012, 1, 20), date(2025, 6, 30)),
             "VIIRS_SNPP_NRT": (date(2025, 6, 1), date(2026, 12, 20))}
    assert pick_source(date(2024, 1, 1), 5, "VIIRS_SNPP", avail) == "VIIRS_SNPP_SP"
    assert pick_source(date(2025, 6, 28), 5, "VIIRS_SNPP", avail) == "VIIRS_SNPP_NRT"   # SP ends inside
    assert pick_source(date(2026, 12, 19), 5, "VIIRS_SNPP", avail) is None


def test_key_is_masked():
    assert mask("https://x/api/area/csv/ABC123/VIIRS", "ABC123") == "https://x/api/area/csv/***/VIIRS"
