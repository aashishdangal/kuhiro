import pytest

from src.models.dataset import FEATURES
from src.models.feature_policy import check_features, violations


def test_current_features_are_allowed():
    check_features(FEATURES)
    check_features(FEATURES + ["sun_elevation_deg", "dark_channel_mean", "sky_contrast"])


@pytest.mark.parametrize("name", ["camera_model", "make", "source", "dataset", "latitude",
                                  "longitude", "station_id", "city", "taken_at_utc", "year",
                                  "iso", "exposure_time", "fnumber"])
def test_banned_names_are_caught(name):
    assert name in violations([name])
    with pytest.raises(ValueError, match="D76"):
        check_features(["temperature_2m", name])
