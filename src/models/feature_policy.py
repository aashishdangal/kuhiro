"""Which metadata a model may use as input (D76).

A model learns whatever pattern lowers its error fastest. If a column identifies the source,
place or day of a photo, the model can predict PM2.5 from that identity instead of from the
haze in the image ("shortcut learning"), score well in training, and fail on the own iPhone
test set. So these are banned as model INPUTS. They stay in the tables for breaking down
results (error by mount, city, source...), which is analysis, not prediction.

Banned and why:
  camera / make / model / source / dataset   source medians differ (Commons 55.5 vs Mapillary 27 ug/m3)
  latitude / longitude / station / site      memorises place; the test site (Imadol) is barely in training
  date / year / day / taken_at / captured_at memorises smog episodes instead of seeing haze
  iso / exposure / shutter / aperture / fnumber   present for Commons and own, absent for Mapillary
                                             thumbnails: presence itself is a source label
Allowed: weather, hour and season (cyclic), sun elevation, and features computed from pixels.
A separate, labelled experiment may test a banned column; it never enters the main model.
"""
from __future__ import annotations

# Matched against whole words of the column name (split on "_"), so "relative_humidity"
# does not trip "lat".
BANNED_WORDS = {
    "identifies the source": {"camera", "make", "model", "source", "dataset", "photographer",
                              "uploader", "outlet", "sequence"},
    "identifies the place": {"lat", "latitude", "lon", "lng", "longitude", "station", "site",
                             "city", "cell"},
    "identifies the day": {"date", "year", "taken", "captured", "timestamp", "utc", "day"},
    "only some sources carry it": {"iso", "exposure", "shutter", "aperture", "fnumber", "focal"},
}
# Allowed names that would otherwise trip a word.
ALLOWED_EXCEPTIONS = {"sun_elevation_deg"}


def violations(features: list[str]) -> dict[str, str]:
    """Map each banned feature name to the reason it is banned."""
    found = {}
    for name in features:
        if name in ALLOWED_EXCEPTIONS:
            continue
        words = set(name.lower().split("_"))
        for reason, banned in BANNED_WORDS.items():
            if words & banned:
                found[name] = reason
                break
    return found


def check_features(features: list[str]) -> None:
    """Raise if any feature is banned by D76; call this before every model fit."""
    bad = violations(features)
    if bad:
        lines = ", ".join(f"{n} ({r})" for n, r in bad.items())
        raise ValueError(f"banned model inputs (D76): {lines}")
