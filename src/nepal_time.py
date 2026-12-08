"""Nepal local time, in one place.

Nepal is UTC+05:45 all year: no daylight saving, and the 45 minutes is the single
most common bug in this project. Every conversion goes through here so the offset
is written down once. Storage is always UTC (`taken_at_utc`); local time exists
only for display, for seasons, and for reading a camera's EXIF clock.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

#: Nepal Time. The only place this offset is written.
NEPAL_OFFSET = timedelta(hours=5, minutes=45)
NEPAL_TZ = timezone(NEPAL_OFFSET, name="NPT")


def to_local(moment: datetime) -> datetime:
    """Convert an aware UTC moment to Nepal local time."""
    if moment.tzinfo is None:
        raise ValueError("refusing a naive datetime: say which zone it is in")
    return moment.astimezone(NEPAL_TZ)


def local_parts(moment: datetime) -> tuple[int, int, int]:
    """Return (year, month, hour) in Nepal local time."""
    local = to_local(moment)
    return local.year, local.month, local.hour


def local_date(moment: datetime) -> str:
    """Return the Nepal-local calendar date as YYYY-MM-DD.

    This is the date a photo belongs to for a human at the site, which is what the
    raw folder is named after. It differs from the UTC date for anything captured
    before 05:45 local.
    """
    return to_local(moment).strftime("%Y-%m-%d")


def naive_local_to_utc(wall_clock: datetime) -> datetime:
    """Read a naive wall-clock reading as Nepal local time and return UTC.

    Used for a camera whose EXIF carries no offset. The caller must record that an
    offset was assumed (the manifest's `tz_assumed` column), because a phone that
    travelled, or whose clock was set elsewhere, breaks the assumption silently.
    """
    if wall_clock.tzinfo is not None:
        raise ValueError("expected a naive wall-clock reading, got an aware datetime")
    return wall_clock.replace(tzinfo=NEPAL_TZ).astimezone(timezone.utc)
