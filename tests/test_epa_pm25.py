import pytest

from src.label.epa_pm25 import (
    AQI_MAX,
    aqi_from_pm25,
    category_from_aqi,
    category_from_pm25,
    pm25_from_aqi,
    pm25_from_aqi_with_uncertainty,
)


def test_band_edges_match_the_legacy_table():
    assert pm25_from_aqi(50) == pytest.approx(12.0, abs=0.01)
    assert pm25_from_aqi(100) == pytest.approx(35.4, abs=0.05)
    assert pm25_from_aqi(150) == pytest.approx(55.4, abs=0.05)
    assert pm25_from_aqi(200) == pytest.approx(150.4, abs=0.05)
    assert pm25_from_aqi(300) == pytest.approx(250.4, abs=0.05)
    assert pm25_from_aqi(AQI_MAX) == pytest.approx(500.4, abs=0.05)


def test_the_two_tables_disagree_where_epa_changed_them():
    # The 2024 revision moved the annual standard from 12.0 to 9.0 ug/m3 and
    # compressed the upper bands, so the same index means a lower concentration.
    assert pm25_from_aqi(50, "epa2024") == pytest.approx(9.0, abs=0.01)
    assert pm25_from_aqi(250, "epa2024") < pm25_from_aqi(250, "legacy")
    assert pm25_from_aqi(175, "epa2024") < pm25_from_aqi(175, "legacy")
    # Only the 101-150 band (35.5-55.4 ug/m3) is identical in both tables.
    assert pm25_from_aqi(125, "epa2024") == pm25_from_aqi(125, "legacy")


@pytest.mark.parametrize("aqi", [1, 37, 50, 51, 99, 101, 167, 200, 201, 299, 350, 499, 500])
def test_inversion_round_trips(aqi):
    pm25 = pm25_from_aqi(aqi)
    assert aqi_from_pm25(pm25) == aqi


def test_rounding_uncertainty_is_small_but_band_dependent():
    # Half an AQI unit, converted to ug/m3 with the slope of the band it is in.
    # The 0-50 band is steep, so the index is finely resolved there; the
    # 151-200 band spans 95 ug/m3 in 49 index units, the coarsest case.
    assert pm25_from_aqi_with_uncertainty(50)[1] == pytest.approx(0.12, abs=0.01)
    assert pm25_from_aqi_with_uncertainty(167)[1] == pytest.approx(0.97, abs=0.01)
    # Across the whole scale, inverting never costs more than about 1 ug/m3.
    worst = max(pm25_from_aqi_with_uncertainty(a)[1] for a in range(1, 501))
    assert worst < 1.0


def test_aqi_outside_the_scale_is_rejected():
    with pytest.raises(ValueError):
        pm25_from_aqi(501)
    with pytest.raises(ValueError):
        pm25_from_aqi(-1)
    with pytest.raises(ValueError):
        aqi_from_pm25(-5)


def test_unknown_table_is_rejected():
    with pytest.raises(ValueError):
        pm25_from_aqi(100, "who2021")


def test_concentration_above_the_scale_saturates():
    assert aqi_from_pm25(900) == AQI_MAX


def test_categories():
    assert category_from_aqi(167) == "Unhealthy"
    assert category_from_aqi(45) == "Good"
    assert category_from_aqi(500) == "Hazardous"
    assert category_from_pm25(10.0) == "Good"
    assert category_from_pm25(80.0) == "Unhealthy"
