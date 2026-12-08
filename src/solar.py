"""Solar elevation from UTC time and position (NOAA formulation).

Used for the plan's first hard exclusion: a photo taken with the sun below
5 degrees is night or twilight and is dropped (plan 7.1.1).

This is the NOAA Solar Calculator's own algorithm, accurate to well under a
degree for our purposes. It takes UTC directly, so Nepal's UTC+05:45 offset
never enters the computation - which is exactly how we avoid the 45-minute bug.
No atmospheric refraction correction is applied: near the horizon refraction
lifts the apparent sun by about 0.5 deg, so a photo right at the 5 deg
threshold could be judged either way. That is why the threshold is 5 deg and
not 0 deg.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone


def julian_day(moment: datetime) -> float:
    """Julian Day Number for an aware UTC datetime."""
    if moment.tzinfo is None:
        raise ValueError("moment must be timezone-aware (UTC)")
    moment = moment.astimezone(timezone.utc)
    year, month = moment.year, moment.month
    day = (
        moment.day
        + (moment.hour + (moment.minute + moment.second / 60.0) / 60.0) / 24.0
    )
    if month <= 2:                       # January and February count as months 13/14
        year -= 1                        # of the previous year in this formula
        month += 12
    a = math.floor(year / 100)
    b = 2 - a + math.floor(a / 4)        # Gregorian calendar correction
    return (
        math.floor(365.25 * (year + 4716))
        + math.floor(30.6001 * (month + 1))
        + day + b - 1524.5
    )


def _declination_and_hour_angle(moment: datetime, longitude: float) -> tuple[float, float]:
    """Sun declination and local hour angle, both in degrees.

    Declination is how far north or south of the equator the sun stands (about
    -23.4 to +23.4 over a year). The hour angle is how far the sun is from local
    solar noon, 15 degrees per hour, negative in the morning. Elevation and
    azimuth are both derived from these two plus the latitude.
    """
    jc = (julian_day(moment) - 2451545.0) / 36525.0        # centuries since J2000.0

    # Where the sun would be if the Earth's orbit were a perfect circle,
    # then the correction for the fact that it is not.
    mean_long = (280.46646 + jc * (36000.76983 + jc * 0.0003032)) % 360.0
    mean_anom = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)
    eccentricity = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)
    centre = (
        math.sin(math.radians(mean_anom)) * (1.914602 - jc * (0.004817 + 0.000014 * jc))
        + math.sin(math.radians(2 * mean_anom)) * (0.019993 - 0.000101 * jc)
        + math.sin(math.radians(3 * mean_anom)) * 0.000289
    )
    true_long = mean_long + centre
    apparent_long = true_long - 0.00569 - 0.00478 * math.sin(
        math.radians(125.04 - 1934.136 * jc)
    )

    # Tilt of the Earth's axis, which is what gives us seasons.
    mean_obliquity = 23.0 + (26.0 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60.0) / 60.0
    obliquity = mean_obliquity + 0.00256 * math.cos(math.radians(125.04 - 1934.136 * jc))

    declination = math.degrees(
        math.asin(math.sin(math.radians(obliquity)) * math.sin(math.radians(apparent_long)))
    )

    # Clocks run at an even rate; the sun does not. The equation of time is the
    # difference, up to about 16 minutes.
    var_y = math.tan(math.radians(obliquity / 2.0)) ** 2
    eq_time = 4.0 * math.degrees(
        var_y * math.sin(2 * math.radians(mean_long))
        - 2 * eccentricity * math.sin(math.radians(mean_anom))
        + 4 * eccentricity * var_y * math.sin(math.radians(mean_anom)) * math.cos(2 * math.radians(mean_long))
        - 0.5 * var_y * var_y * math.sin(4 * math.radians(mean_long))
        - 1.25 * eccentricity * eccentricity * math.sin(2 * math.radians(mean_anom))
    )

    utc = moment.astimezone(timezone.utc)
    minutes = utc.hour * 60.0 + utc.minute + utc.second / 60.0
    true_solar_minutes = (minutes + eq_time + 4.0 * longitude) % 1440.0
    hour_angle = true_solar_minutes / 4.0 - 180.0   # 0 at local solar noon

    return declination, hour_angle


def solar_elevation_deg(moment: datetime, latitude: float, longitude: float) -> float:
    """Sun elevation above the horizon in degrees. Negative means below it."""
    declination, hour_angle = _declination_and_hour_angle(moment, longitude)
    lat_r, dec_r, ha_r = (
        math.radians(latitude), math.radians(declination), math.radians(hour_angle)
    )
    cos_zenith = (
        math.sin(lat_r) * math.sin(dec_r)
        + math.cos(lat_r) * math.cos(dec_r) * math.cos(ha_r)
    )
    cos_zenith = max(-1.0, min(1.0, cos_zenith))    # guard against float overshoot
    return 90.0 - math.degrees(math.acos(cos_zenith))


def solar_azimuth_deg(moment: datetime, latitude: float, longitude: float) -> float:
    """Compass bearing of the sun: degrees clockwise from true north.

    0 is north, 90 east, 180 south, 270 west. In Nepal the midday sun sits to
    the south, so the value runs roughly east in the morning, through south
    around noon, to west in the evening.

    Note this is TRUE north, while a phone's compass may report magnetic north
    unless it corrects for declination (about +0.4 deg in Kathmandu - small
    enough to ignore here).
    """
    declination, hour_angle = _declination_and_hour_angle(moment, longitude)
    lat_r, dec_r, ha_r = (
        math.radians(latitude), math.radians(declination), math.radians(hour_angle)
    )
    # atan2 form: no quadrant ambiguity, unlike the acos version, which needs a
    # separate "is it afternoon?" correction and silently fails near the poles.
    from_south = math.atan2(
        math.sin(ha_r),
        math.cos(ha_r) * math.sin(lat_r) - math.tan(dec_r) * math.cos(lat_r),
    )
    return (math.degrees(from_south) + 180.0) % 360.0


def bearing_difference_deg(first: float, second: float) -> float:
    """Smallest angle between two compass bearings, 0 to 180 degrees."""
    return abs((first - second + 180.0) % 360.0 - 180.0)


def sun_relative_position(camera_bearing: float, sun_azimuth: float) -> str:
    """Where the sun is relative to where the camera points.

    Matches the vocabulary used in the photo log: "in front" (shooting toward
    the sun, so into glare), "behind me" (sun lighting the scene from behind the
    photographer), or "side".
    """
    difference = bearing_difference_deg(camera_bearing, sun_azimuth)
    if difference <= 45.0:
        return "in front"
    if difference >= 135.0:
        return "behind me"
    return "side"


def is_daylight(moment: datetime, latitude: float, longitude: float, min_elevation_deg: float = 5.0) -> bool:
    """True if the sun is high enough for the photo to be usable (plan 7.1.1)."""
    return solar_elevation_deg(moment, latitude, longitude) >= min_elevation_deg


#: Default sun-elevation strata for our own handheld photos (log.md D37). The real
#: values come from configs/label_station.yaml; these mirror it so the function is
#: usable without a config in hand.
DAYLIGHT_MIN_DEG = 5.0
INCLUDE_MIN_DEG = 0.0


def sun_stratum(elevation_deg: float,
                daylight_min_deg: float = DAYLIGHT_MIN_DEG,
                include_min_deg: float = INCLUDE_MIN_DEG) -> str:
    """Classify a photo by how high the sun stood: the illumination regime.

    Returns "daylight", "low_sun" or "twilight". This is DERIVED, never stored as
    the source of truth: the side-car keeps `solar_elevation_deg`, the measurement,
    so a change of threshold is a filter at dataset-build time and never a rewrite
    of recorded data.

    Why three bands rather than one cutoff (D37): below about 5 degrees the scene is
    lit mostly by diffuse skylight, colour casts swing, and auto-exposure lifts the
    whole frame, so saturation- and contrast-based haze features change character.
    The danger is a model learning "orange sky means evening" instead of learning
    haze - which is an argument for reporting these apart, not for discarding them.
    """
    if elevation_deg >= daylight_min_deg:
        return "daylight"
    if elevation_deg >= include_min_deg:
        return "low_sun"
    return "twilight"
