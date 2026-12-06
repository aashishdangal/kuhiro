"""Convert between the US PM2.5 AQI sub-index and PM2.5 in ug/m3.

Why this module exists
----------------------
Our station log (`aqi-logger`) comes from the WAQI/aqicn API, which reports
PM2.5 on the **US AQI scale (0-500)**, not in ug/m3. The WAQI feed endpoint
does not expose the raw concentration at all, so the only way to get back to
ug/m3 is to invert the EPA breakpoint table.

That inversion is exact arithmetic, but the index we invert is an **integer**,
so the recovered concentration carries a rounding uncertainty: half an AQI
unit converted into ug/m3 using the slope of the band the index falls in.
It is small, and it depends on the band rather than rising monotonically --
+-0.12 ug/m3 in the 0-50 band, +-0.97 ug/m3 (the worst case on the whole
scale) in the 151-200 band, where 95 ug/m3 is squeezed into 49 index units.
`pm25_from_aqi_with_uncertainty` returns that half-width so it can be stored
next to every label and reported in the paper. Compared with the error from
using a station several km away, this is a minor term -- but it is recorded
rather than assumed away.

Two breakpoint tables
---------------------
EPA revised the PM2.5 breakpoints in 2024 (the annual standard moved from
12.0 to 9.0 ug/m3). The two tables agree between AQI 101 and 200 but disagree
below 101 and above 200 -- at AQI 250 the legacy table gives about 200 ug/m3
and the 2024 table about 175 ug/m3. Which table aqicn applies is **not yet
verified** (see log.md D18), so both are implemented and the choice is an
explicit argument. We default to LEGACY because aqicn's published scale page
still shows the 0-12.0 "Good" band.

Caveat that no code can fix: aqicn may compute the index from a NowCast-style
weighted average rather than the instantaneous reading. If so, inverting it
yields a smoothed concentration, not the concentration at photo time. This is
a limitation to state in the paper, not a bug to patch here.
"""

from __future__ import annotations

# Each band: (concentration low, concentration high, AQI low, AQI high).
# Concentrations are ug/m3, truncated to 1 decimal place as EPA specifies.
BREAKPOINTS_LEGACY: list[tuple[float, float, int, int]] = [
    (0.0, 12.0, 0, 50),
    (12.1, 35.4, 51, 100),
    (35.5, 55.4, 101, 150),
    (55.5, 150.4, 151, 200),
    (150.5, 250.4, 201, 300),
    (250.5, 350.4, 301, 400),
    (350.5, 500.4, 401, 500),
]

# EPA 2024 revision (final rule, effective May 2024).
BREAKPOINTS_2024: list[tuple[float, float, int, int]] = [
    (0.0, 9.0, 0, 50),
    (9.1, 35.4, 51, 100),
    (35.5, 55.4, 101, 150),
    (55.5, 125.4, 151, 200),
    (125.5, 225.4, 201, 300),
    (225.5, 325.4, 301, 500),
]

TABLES = {"legacy": BREAKPOINTS_LEGACY, "epa2024": BREAKPOINTS_2024}
DEFAULT_TABLE = "legacy"

# The AQI scale stops at 500. A reading of exactly 500 means "at or above the
# top of the scale": the true concentration is unknown and only bounded below.
AQI_MAX = 500

CATEGORIES: list[tuple[int, int, str]] = [
    (0, 50, "Good"),
    (51, 100, "Moderate"),
    (101, 150, "Unhealthy for Sensitive Groups"),
    (151, 200, "Unhealthy"),
    (201, 300, "Very Unhealthy"),
    (301, 500, "Hazardous"),
]


def _table(table: str) -> list[tuple[float, float, int, int]]:
    if table not in TABLES:
        raise ValueError(f"unknown breakpoint table {table!r}; choose from {sorted(TABLES)}")
    return TABLES[table]


def _band_for_aqi(
    aqi: float, table: str
) -> tuple[float, float, int, int]:
    """Return the breakpoint band an AQI sub-index falls in.

    The published bands are 0-50, 51-100, ... with a one-unit gap between them,
    because the index is only ever quoted as a whole number. A value inside a
    gap (50.4, say, which we need when working out rounding uncertainty) is
    assigned to the band below it.
    """
    if not 0 <= aqi <= AQI_MAX:
        raise ValueError(f"AQI {aqi} is outside the 0-{AQI_MAX} scale")
    bands = _table(table)
    for band in bands:
        _c_low, _c_high, i_low, i_high = band
        if i_low <= aqi <= i_high:
            return band
    # In a gap between two bands: use the one below.
    below = [b for b in bands if b[3] < aqi]
    if below:
        return below[-1]
    return bands[0]


def pm25_from_aqi(aqi: float, table: str = DEFAULT_TABLE) -> float:
    """Return the PM2.5 concentration (ug/m3) that produces this AQI sub-index.

    Inverts the EPA piecewise-linear formula:
        AQI = (i_high - i_low) / (c_high - c_low) * (C - c_low) + i_low

    Raises ValueError for an index outside 0-500.
    """
    c_low, c_high, i_low, i_high = _band_for_aqi(aqi, table)
    slope = (i_high - i_low) / (c_high - c_low)
    return round(c_low + (aqi - i_low) / slope, 2)


def pm25_from_aqi_with_uncertainty(
    aqi: int, table: str = DEFAULT_TABLE
) -> tuple[float, float]:
    """Return (concentration, half_width) in ug/m3 for an integer AQI index.

    `half_width` is how far the true concentration can lie from the returned
    value purely because the index arrived rounded to a whole number: half an
    AQI unit converted into concentration using the slope of the band the
    index falls in. It is the honest error bar on an inverted label, and it
    grows with concentration because the upper bands are much wider.
    """
    c_low, c_high, i_low, i_high = _band_for_aqi(aqi, table)
    slope = (i_high - i_low) / (c_high - c_low)
    centre = round(c_low + (aqi - i_low) / slope, 2)
    return centre, round(0.5 / slope, 2)


def aqi_from_pm25(pm25: float, table: str = DEFAULT_TABLE) -> int:
    """Return the integer PM2.5 AQI sub-index for a concentration in ug/m3.

    Used to go the other way: to put our model's predicted concentration onto
    the AQI scale, and to check the inversion round-trips.
    """
    if pm25 < 0:
        raise ValueError(f"PM2.5 cannot be negative: {pm25}")
    bands = _table(table)
    truncated = int(pm25 * 10) / 10  # EPA truncates to 1 decimal before the lookup
    for c_low, c_high, i_low, i_high in bands:
        if c_low <= truncated <= c_high:
            slope = (i_high - i_low) / (c_high - c_low)
            return round(slope * (truncated - c_low) + i_low)
    # Above the top band the scale is exhausted; EPA calls this "beyond the AQI".
    return AQI_MAX


def category_from_aqi(aqi: float) -> str:
    """Return the EPA category name for an AQI sub-index."""
    for low, high, name in CATEGORIES:
        if low <= aqi <= high:
            return name
    raise ValueError(f"AQI {aqi} is outside the 0-{AQI_MAX} scale")


def category_from_pm25(pm25: float, table: str = DEFAULT_TABLE) -> str:
    """Return the EPA category name for a PM2.5 concentration in ug/m3."""
    return category_from_aqi(aqi_from_pm25(pm25, table))
