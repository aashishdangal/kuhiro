"""Tests for per-station validation. No network: CAMS is read from a cache fixture."""

import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.label.validate_stations import (
    WORST,
    build_report,
    check_colocation,
    check_coordinates,
    check_internal,
    check_neighbours,
    check_cams,
    flat_runs,
    haversine_km,
    percentile,
    repeated_value_anomaly,
    spearman,
)

CONFIG = {
    "internal": {
        "zero_fraction_suspect": 0.02,
        "zero_fraction_fail": 0.10,
        "flat_run_hours": 6,
        "flat_min_value": 20.0,
        "flat_run_suspect": 12,
        "flat_run_fail": 48,
        "flat_fraction_suspect": 0.02,
        "implausible_above": 1000.0,
        "implausible_count_suspect": 1,
        "repeat_value_above": 150.0,
        "repeat_value_window": 5,
        "repeat_value_count_suspect": 20,
        "repeat_value_ratio_suspect": 5.0,
        "min_hours_to_judge": 500,
    },
    "neighbour": {
        "radius_km": 10.0,
        "min_overlap_hours": 10,
        "min_neighbours": 2,
        "spearman_suspect": 0.35,
        "spearman_fail": 0.15,
        "bias_suspect": 20.0,
        "bias_fail": 35.0,
    },
    "cams": {
        "enabled": True,
        "cache_dir": "unused",
        "min_overlap_hours": 10,
        "spearman_suspect": 0.20,
    },
    "colocation": {"min_overlap_hours": 100, "same_site_spearman": 0.97},
    "coordinates": {"duplicate_tolerance_m": 50.0, "nepal_bbox": [79.9, 26.0, 88.5, 30.6]},
}


def hours(n: int, start: int = 0) -> list[str]:
    """n consecutive UTC hours as the interim table spells them."""
    base = datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(hours=start)
    return [(base + timedelta(hours=i)).strftime("%Y-%m-%dT%H:00:00Z") for i in range(n)]


def series_of(values: list[float], start: int = 0) -> dict[str, float]:
    return dict(zip(hours(len(values), start), values))


# ------------------------------------------------------------------------------- maths


def test_spearman_is_rank_based_so_one_outlier_cannot_dominate():
    xs = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert spearman(xs, [2.0, 4.0, 6.0, 8.0, 10.0]) == pytest.approx(1.0)
    assert spearman(xs, [10.0, 8.0, 6.0, 4.0, 2.0]) == pytest.approx(-1.0)
    # a monotone but wildly non-linear partner is still rank-perfect
    assert spearman(xs, [1.0, 2.0, 3.0, 4.0, 1000.0]) == pytest.approx(1.0)


def test_spearman_handles_ties_and_refuses_tiny_samples():
    assert spearman([1.0, 1.0, 1.0, 2.0], [1.0, 1.0, 1.0, 2.0]) is not None
    assert spearman([1.0], [1.0]) is None
    assert spearman([5.0, 5.0, 5.0], [1.0, 2.0, 3.0]) is None  # no variance: undefined


def test_percentile_picks_from_the_real_values():
    values = [float(v) for v in range(1, 101)]
    # nearest-rank, so p99 of 1..100 is the 99th value, not the maximum
    assert percentile(values, 0.99) == 99.0
    assert percentile(values, 1.0) == 100.0
    assert percentile(values, 0.5) == pytest.approx(50.0, abs=1.0)


def test_haversine_zero_and_known_distance():
    assert haversine_km(27.66, 85.34, 27.66, 85.34) == 0.0
    assert haversine_km(27.66167, 85.34028, 27.712464, 85.315703) == pytest.approx(6.0, abs=0.6)


# ------------------------------------------------------- flatlines (the corrected check)


def test_flat_runs_ignores_short_runs_when_counting_hours():
    """Counting runs of 2 made Phora Durbar look 15.4% flat; the real figure is 1.0%."""
    values = [50.0, 50.0, 60.0, 70.0, 70.0, 80.0]  # only pairs: no run reaches 6
    longest, value, in_runs = flat_runs(values, min_value=20.0, min_run=6)
    assert longest == 2
    assert in_runs == 0


def test_flat_runs_finds_a_stuck_sensor():
    values = [30.0] + [92.0] * 60 + [40.0]
    longest, value, in_runs = flat_runs(values, min_value=20.0, min_run=6)
    assert (longest, value, in_runs) == (60, 92.0, 60)


def test_flat_runs_ignores_repeats_of_low_clean_air():
    """Six identical hours of 4.0 ug/m3 in the monsoon is weather, not a fault."""
    longest, _, in_runs = flat_runs([4.0] * 10, min_value=20.0, min_run=6)
    assert (longest, in_runs) == (0, 0)


# ------------------------------------------------ the artefact test (the other correction)


def test_repeated_value_anomaly_ignores_ordinary_integer_rounding():
    """The real numbers that produced the false positive: 182 vs a neighbour median 146.5."""
    values = []
    for value, count in {
        96.0: 170, 97.0: 152, 98.0: 139, 99.0: 141, 100.0: 141,
        101.0: 182, 102.0: 152, 103.0: 146, 104.0: 155, 105.0: 147,
    }.items():
        values += [value] * count
    value, count, ratio = repeated_value_anomaly(values, CONFIG["internal"])
    # 101.0 is below the 150 floor anyway, and its ratio is ~1.2 either way
    assert value is None or ratio < CONFIG["internal"]["repeat_value_ratio_suspect"]


def test_repeated_value_anomaly_catches_the_d49_signature():
    """1310.7 repeating while nothing nearby ever occurs - that is a code, not air."""
    values = [float(v % 90 + 10) for v in range(3000)] + [1310.7] * 40
    value, count, ratio = repeated_value_anomaly(values, CONFIG["internal"])
    assert value == 1310.7
    assert count == 40
    assert ratio >= CONFIG["internal"]["repeat_value_ratio_suspect"]


# -------------------------------------------------------------------- internal verdicts


def test_check_internal_fails_a_long_flatline():
    values = [40.0 + (i % 17) for i in range(600)]
    values[100:600] = [92.0] * 500
    metrics, reasons, verdict = check_internal(series_of(values), CONFIG)
    assert verdict == "fail"
    assert metrics["flat_run_max_hours"] == 500
    assert "stuck on exactly 92.0" in " ".join(reasons)


def test_check_internal_fails_a_zero_reporting_sensor():
    values = [0.0] * 200 + [30.0 + (i % 11) for i in range(400)]
    metrics, reasons, verdict = check_internal(series_of(values), CONFIG)
    assert verdict == "fail"
    assert metrics["zero_fraction"] == pytest.approx(1 / 3, abs=0.01)
    assert "not clean air" in " ".join(reasons)


def test_check_internal_passes_a_healthy_series():
    values = [20.0 + (i * 7) % 60 + (i % 3) for i in range(2000)]
    metrics, reasons, verdict = check_internal(series_of(values), CONFIG)
    assert verdict == "pass"
    assert reasons == []


def test_check_internal_calls_a_short_series_insufficient_not_bad():
    metrics, reasons, verdict = check_internal(series_of([30.0] * 3 + [40.0, 50.0]), CONFIG)
    assert verdict == "insufficient_data"


def test_check_internal_on_nothing_at_all():
    metrics, reasons, verdict = check_internal({}, CONFIG)
    assert verdict == "insufficient_data"
    assert reasons == ["no readings at all"]


def test_check_internal_flags_implausible_values():
    values = [30.0 + (i % 23) for i in range(600)] + [1500.0]
    _, reasons, verdict = check_internal(series_of(values), CONFIG)
    assert verdict == "suspect"
    assert "above 1000" in " ".join(reasons)


# ------------------------------------------------------------------- neighbour agreement


def stations_fixture() -> dict[str, dict]:
    return {
        "subject": {"station_id": "subject", "name": "Subject", "latitude": "27.70", "longitude": "85.30"},
        "n1": {"station_id": "n1", "name": "N1", "latitude": "27.71", "longitude": "85.31"},
        "n2": {"station_id": "n2", "name": "N2", "latitude": "27.72", "longitude": "85.32"},
        "far": {"station_id": "far", "name": "Far", "latitude": "28.50", "longitude": "83.90"},
    }


def test_check_neighbours_passes_a_station_that_tracks_its_neighbours():
    base = [20.0 + (i * 13) % 70 for i in range(100)]
    series = {
        "subject": series_of(base),
        "n1": series_of([v + 2 for v in base]),
        "n2": series_of([v - 1 for v in base]),
    }
    metrics, reasons, verdict = check_neighbours("subject", stations_fixture(), series, CONFIG)
    assert verdict == "pass"
    assert metrics["n_neighbours"] == 2
    assert metrics["neighbour_spearman"] == pytest.approx(1.0, abs=0.01)


def test_check_neighbours_fails_the_kalikasthan_pattern():
    """High bias AND no correlation with nearby monitors - D19's finding, generalised."""
    base = [20.0 + (i * 13) % 70 for i in range(100)]
    noise = [60.0 + (i * 37) % 11 for i in range(100)]
    series = {
        "subject": series_of([v + 30 for v in noise]),
        "n1": series_of(base),
        "n2": series_of([v + 1 for v in base]),
    }
    metrics, reasons, verdict = check_neighbours("subject", stations_fixture(), series, CONFIG)
    assert verdict == "fail"
    assert "does not track" in " ".join(reasons)


def test_check_neighbours_stays_silent_without_enough_neighbours():
    """No neighbours is not a pass mark, and must not be reported as evidence."""
    series = {"subject": series_of([30.0] * 50), "far": series_of([30.0] * 50)}
    metrics, reasons, verdict = check_neighbours("subject", stations_fixture(), series, CONFIG)
    assert verdict == "pass"
    assert reasons == []
    assert metrics["n_neighbours"] == 0


def test_a_bias_alone_does_not_fail_a_station():
    """A kerbside monitor really is dirtier than a rooftop 3 km away."""
    base = [20.0 + (i * 13) % 70 for i in range(100)]
    series = {
        "subject": series_of([v + 40 for v in base]),  # big bias, perfect correlation
        "n1": series_of(base),
        "n2": series_of([v + 1 for v in base]),
    }
    _, reasons, verdict = check_neighbours("subject", stations_fixture(), series, CONFIG)
    assert verdict == "suspect"
    assert "ug/m3 against the local median" in " ".join(reasons)


# -------------------------------------------------------------------------- coordinates


def test_check_coordinates_finds_a_shared_position():
    stations = {
        "a": {"station_id": "a", "name": "A", "latitude": "27.70", "longitude": "85.30"},
        "b": {"station_id": "b", "name": "B", "latitude": "27.70", "longitude": "85.30"},
        "c": {"station_id": "c", "name": "C", "latitude": "27.80", "longitude": "85.40"},
    }
    found = check_coordinates(stations, CONFIG)
    assert "B (b)" in found["a"]["coord_duplicate_of"]
    assert found["c"] == {}


def test_check_coordinates_records_twins_for_the_data_test():
    stations = {
        "a": {"station_id": "a", "name": "Tarakeswor (SC-14)-GD Labs", "latitude": "27.70", "longitude": "85.30"},
        "b": {"station_id": "b", "name": "Tarakeswor (SC-15)- GD Labs", "latitude": "27.70", "longitude": "85.30"},
    }
    found = check_coordinates(stations, CONFIG)
    assert found["a"]["coord_twin_ids"] == "b"


# ----------------------------------------------- co-location: the DATA decides, not names


COLOCATED = {
    "a": {"station_id": "a", "name": "Bagdol", "latitude": "27.70", "longitude": "85.30"},
    "b": {
        "station_id": "b",
        "name": "Kathmandu Institute of Applied Sciences (KIAS)",
        "latitude": "27.70",
        "longitude": "85.30",
    },
}


def test_differently_named_but_near_perfect_agreement_is_one_site():
    """The real KIAS/Bagdol numbers: rho +0.9938 over 5,432 hours. One roof, no error."""
    base = [10.0 + (i * 17) % 90 for i in range(400)]
    series = {"a": series_of(base), "b": series_of([v * 1.1 + 1 for v in base])}
    classification, reasons, verdict = check_colocation("a", ["b"], COLOCATED, series, CONFIG)
    assert classification == "same_site_two_instruments"
    assert verdict == "pass"
    assert reasons == []


def test_similarly_named_but_poor_agreement_is_a_coordinate_error():
    """The real FHI-OU-05/06 numbers: rho +0.929 while claiming the identical point."""
    stations = {
        "a": {"station_id": "a", "name": "FHI-OU-05: Nayagaun Secondary School", "latitude": "27.70", "longitude": "85.30"},
        "b": {"station_id": "b", "name": "FHI-OU-06: Semlar Health Post", "latitude": "27.70", "longitude": "85.30"},
    }
    base = [10.0 + (i * 17) % 90 for i in range(400)]
    scrambled = [base[(i * 7 + 3) % 400] for i in range(400)]
    series = {
        "a": series_of(base),
        # mostly the same, but shuffled often enough to fall below 0.97
        "b": series_of([base[i] if i % 3 else scrambled[i] for i in range(400)]),
    }
    classification, reasons, verdict = check_colocation("a", ["b"], COLOCATED, series, CONFIG)
    assert classification == "coordinate_error"
    assert verdict == "suspect"
    assert "one position is wrong" in reasons[0]


def test_too_little_overlap_falls_back_to_names_and_says_so():
    series = {"a": series_of([30.0] * 10), "b": series_of([31.0] * 10)}
    classification, reasons, verdict = check_colocation("a", ["b"], COLOCATED, series, CONFIG)
    assert classification == "untested_different_names"
    assert "overlap too little to test" in reasons[0]


def test_same_name_and_no_overlap_is_left_alone():
    stations = {
        "a": {"station_id": "a", "name": "Kathmandu University", "latitude": "27.6", "longitude": "85.5"},
        "b": {"station_id": "b", "name": "Kathmandu University", "latitude": "27.6", "longitude": "85.5"},
    }
    series = {"a": series_of([30.0] * 3), "b": series_of([31.0] * 3)}
    classification, reasons, verdict = check_colocation("a", ["b"], stations, series, CONFIG)
    assert (classification, reasons, verdict) == ("untested_same_name", [], "pass")


def test_normalise_name_separates_unit_codes_from_places():
    from src.label.validate_stations import normalise_name

    assert normalise_name("Tarakeswor (SC-14)-GD Labs") == normalise_name("Tarakeswor (SC-15)- GD Labs")
    assert normalise_name("Pulchowk (SC-44) - GD Labs") == normalise_name("Pulchowk (SC-15)-GD Labs")
    # the false negative the first version produced: both collapsed to "fhi"
    assert normalise_name("FHI-OU-05: Nayagaun Secondary School, BSMC") != normalise_name(
        "FHI-OU-06: Semlar Health Post, BSMC"
    )


def test_check_coordinates_finds_a_station_outside_nepal():
    stations = {
        "a": {"station_id": "a", "name": "Mislabelled", "latitude": "-0.95", "longitude": "-87.79"}
    }
    assert check_coordinates(stations, CONFIG)["a"]["coord_outside_nepal"] == "yes"


def test_check_coordinates_tolerates_a_missing_position():
    stations = {"a": {"station_id": "a", "name": "A", "latitude": "", "longitude": ""}}
    assert check_coordinates(stations, CONFIG)["a"] == {}


# -------------------------------------------------------------------------------- CAMS


def write_cams(tmp_path: Path, station_id: str, values: list[float]) -> None:
    path = tmp_path / f"station_{station_id}.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["hour_utc", "pm25_ugm3_cams", "model", "fetched_at_utc"])
        for hour, value in zip(hours(len(values)), values):
            writer.writerow([hour, value, "cams_global", "2026-12-10T00:00:00Z"])


def test_check_cams_only_ever_raises_suspect(tmp_path: Path):
    """CAMS is a 40 km model: it may not condemn a station on its own."""
    write_cams(tmp_path, "x", [10.0 + (i * 31) % 40 for i in range(100)])
    own = series_of([80.0 + (i * 29) % 7 for i in range(100)])
    metrics, reasons, verdict = check_cams("x", own, CONFIG, tmp_path)
    assert verdict in ("pass", "suspect")  # never "fail", whatever the disagreement
    assert metrics["cams_overlap_hours"] == 100


def test_cams_bias_alone_never_flags_a_station():
    """The terai lesson: CAMS under-predicts the Indo-Gangetic Plain by 30-65 ug/m3.

    Birgunj read +64.7 above CAMS with a CAMS correlation of 0.63 and neighbour agreement
    of 0.95. Flagging that bias condemned every terai city - the exact cities
    leave-one-city-out depends on - for a limitation of a 40 km global model.
    """
    from src.label.validate_stations import load_config

    assert "bias_suspect" not in load_config()["cams"]


def test_check_cams_flags_only_a_station_ignoring_the_signal(tmp_path: Path):
    """Tracking the regional signal is what CAMS can test; the level is not."""
    regional = [10.0 + (i * 31) % 40 for i in range(100)]
    write_cams(tmp_path, "tracks", regional)
    # same shape, much higher level: a big bias but perfect agreement -> not flagged
    own = series_of([v + 50 for v in regional])
    _, reasons, verdict = check_cams("tracks", own, CONFIG, tmp_path)
    assert verdict == "pass"
    assert reasons == []


def test_check_cams_without_a_cache_is_silent(tmp_path: Path):
    metrics, reasons, verdict = check_cams("absent", series_of([30.0] * 50), CONFIG, tmp_path)
    assert (metrics, reasons, verdict) == ({}, [], "pass")


# ------------------------------------------------------------------------------ report


def test_verdict_ordering_is_worst_wins():
    assert WORST["fail"] > WORST["suspect"] > WORST["insufficient_data"] > WORST["pass"]


def test_report_states_it_is_not_an_exclusion_list():
    rows = [
        {
            "station_id": "1", "name": "Bad", "station_type": "lowcost", "provider": "p",
            "city": "c", "region": "valley", "verdict": "fail", "reasons": "stuck",
            "n_hours": 1000, "pm25_median": 40.0,
        }
    ]
    report = build_report(rows, CONFIG)
    assert "NOT AN EXCLUSION LIST" in report
    assert "log.md decision" in report
    assert "Bad" in report
