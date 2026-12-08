from datetime import datetime, timedelta, timezone

import pytest

from src.solar import is_daylight, julian_day, solar_elevation_deg

KATHMANDU = (27.7172, 85.3240)


def utc(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc)


def test_julian_day_of_a_known_epoch():
    # J2000.0 is 2000-01-01 12:00 UTC = JD 2451545.0 by definition.
    assert julian_day(utc("2000-01-01T12:00:00")) == pytest.approx(2451545.0, abs=1e-6)


def test_naive_datetime_is_refused():
    # Guessing a timezone is how the UTC+05:45 bug gets in, so refuse instead.
    with pytest.raises(ValueError):
        julian_day(datetime(2026, 12, 1, 5, 30))


def test_summer_solstice_noon_hits_the_astronomical_maximum():
    # Highest the sun can ever get here: 90 - |latitude - 23.44| = 85.72 deg.
    elevation = solar_elevation_deg(utc("2026-06-21T06:21:00"), *KATHMANDU)
    assert elevation == pytest.approx(85.72, abs=0.3)


def test_winter_solstice_noon_hits_the_astronomical_minimum():
    # Lowest solar noon of the year: 90 - (latitude + 23.44) = 38.84 deg.
    elevation = solar_elevation_deg(utc("2026-12-21T06:28:00"), *KATHMANDU)
    assert elevation == pytest.approx(38.84, abs=0.3)


def test_local_midnight_is_far_below_the_horizon():
    # 18:15 UTC is 00:00 Nepal time.
    assert solar_elevation_deg(utc("2026-12-21T18:15:00"), *KATHMANDU) < -50


def test_a_night_photo_is_not_daylight():
    assert not is_daylight(utc("2026-12-21T18:15:00"), *KATHMANDU)


def test_a_midday_photo_is_daylight():
    assert is_daylight(utc("2026-12-21T06:28:00"), *KATHMANDU)


def test_the_five_degree_threshold_excludes_twilight():
    # Walk backwards from local noon in 15-min steps: elevation must fall, and
    # the threshold must reject something that is still technically before dusk.
    noon = utc("2026-12-21T06:28:00")
    elevations = [solar_elevation_deg(noon + timedelta(minutes=15 * k), *KATHMANDU)
                  for k in range(0, 24)]
    assert elevations == sorted(elevations, reverse=True)
    assert any(0 < e < 5 for e in elevations)          # twilight band exists
    assert not any(is_daylight(noon + timedelta(minutes=15 * k), *KATHMANDU)
                   for k, e in enumerate(elevations) if e < 5)


def test_longitude_shifts_solar_noon():
    # Further east, solar noon arrives earlier in UTC.
    east = solar_elevation_deg(utc("2026-06-21T06:00:00"), 27.7, 88.0)
    west = solar_elevation_deg(utc("2026-06-21T06:00:00"), 27.7, 80.0)
    assert east > west


# --- illumination strata for our own photos (log.md D37) --------------------------

def test_the_three_strata_split_at_five_and_zero_degrees():
    from src.solar import sun_stratum
    assert sun_stratum(47.4) == "daylight"
    assert sun_stratum(5.0) == "daylight"      # boundary is inclusive
    assert sun_stratum(4.71) == "low_sun"      # the clear-Himalaya frame, kept
    assert sun_stratum(0.0) == "low_sun"       # boundary is inclusive
    assert sun_stratum(-1.45) == "twilight"
    assert sun_stratum(-2.80) == "twilight"


def test_strata_thresholds_can_be_overridden_from_config():
    from src.solar import sun_stratum
    assert sun_stratum(4.71, daylight_min_deg=4.0) == "daylight"
    assert sun_stratum(-1.0, include_min_deg=-5.0) == "low_sun"


def test_the_repo_config_carries_the_adopted_thresholds():
    import yaml
    from pathlib import Path
    config = yaml.safe_load(Path("configs/label_station.yaml").read_text())
    strata = config["own_photo_strata"]
    assert strata["daylight_min_deg"] == 5.0
    assert strata["include_min_deg"] == 0.0
