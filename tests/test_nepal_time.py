"""Nepal is UTC+05:45. The 45 minutes is this project's most common bug."""

from datetime import datetime, timezone

import pytest

from src.nepal_time import (NEPAL_OFFSET, local_date, local_parts,
                            naive_local_to_utc, to_local)


def test_offset_is_five_hours_forty_five_minutes():
    assert NEPAL_OFFSET.total_seconds() == (5 * 3600) + (45 * 60)


def test_local_is_utc_plus_five_forty_five():
    utc = datetime(2026, 12, 8, 11, 19, 33, tzinfo=timezone.utc)
    local = to_local(utc)
    assert (local.year, local.month, local.day) == (2026, 12, 8)
    assert (local.hour, local.minute) == (17, 4)


def test_naive_local_to_utc_round_trips():
    wall = datetime(2026, 12, 8, 17, 4, 33)
    utc = naive_local_to_utc(wall)
    assert utc == datetime(2026, 12, 8, 11, 19, 33, tzinfo=timezone.utc)


def test_local_date_differs_from_utc_date_before_0545():
    """A photo at 03:15 Nepal time belongs to that local day, not the UTC one."""
    utc = datetime(2026, 12, 8, 21, 30, tzinfo=timezone.utc)
    assert to_local(utc).hour == 3
    assert local_date(utc) == "2026-12-09"
    assert utc.strftime("%Y-%m-%d") == "2026-12-08"


def test_local_parts_returns_year_month_hour():
    utc = datetime(2026, 1, 1, 20, 0, tzinfo=timezone.utc)
    assert local_parts(utc) == (2026, 1, 1)  # 01:45 local on 2 Jan -> hour 1
    assert local_parts(utc)[2] == 1


def test_naive_datetimes_are_refused():
    with pytest.raises(ValueError):
        to_local(datetime(2026, 12, 8, 12, 0))
    with pytest.raises(ValueError):
        naive_local_to_utc(datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc))
