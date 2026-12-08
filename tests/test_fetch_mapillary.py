import json

from src.ingest.fetch_mapillary import (captured_at_to_utc, dedupe_images, image_row,
                                        load_cache, search_cells)


def test_captured_at_is_milliseconds_not_seconds():
    # Mapillary sends UTC milliseconds. Reading it as seconds would land in 1970.
    assert captured_at_to_utc(1733644800000) == "2024-12-08T08:00:00Z"
    assert captured_at_to_utc("1733644800000") == "2024-12-08T08:00:00Z"


def test_computed_geometry_is_preferred_over_raw():
    row = image_row({
        "id": 7, "captured_at": 1733644800000, "sequence": "s1",
        "computed_geometry": {"coordinates": [85.34, 27.66]},
        "geometry": {"coordinates": [85.00, 27.00]},
    })
    assert row["longitude"] == "85.340000"
    assert row["geometry_source"] == "computed"


def test_raw_geometry_is_the_fallback_and_is_recorded():
    row = image_row({
        "id": 7, "captured_at": 1733644800000,
        "geometry": {"coordinates": [85.00, 27.00]},
    })
    assert row["geometry_source"] == "raw"
    assert row["latitude"] == "27.000000"


def test_geojson_coordinate_order_is_lon_lat():
    # A swap here would put Nepal in the Indian Ocean and silently ruin every
    # distance, so it is worth pinning.
    row = image_row({"id": 1, "captured_at": 1733644800000,
                     "geometry": {"coordinates": [85.34, 27.66]}})
    assert row["latitude"].startswith("27.")
    assert row["longitude"].startswith("85.")


def test_an_image_without_position_or_time_is_dropped():
    assert image_row({"id": 1, "captured_at": 1733644800000}) is None
    assert image_row({"id": 1, "geometry": {"coordinates": [85.0, 27.0]}}) is None
    assert image_row({"captured_at": 1733644800000,
                      "geometry": {"coordinates": [85.0, 27.0]}}) is None


def test_panoramas_are_flagged_not_dropped_here():
    # The exclusion happens in the coverage step, so the metadata keeps the flag.
    row = image_row({"id": 1, "captured_at": 1733644800000, "is_pano": True,
                     "geometry": {"coordinates": [85.0, 27.0]}})
    assert row["is_pano"] == "true"


def test_overlapping_stations_do_not_double_the_cells():
    one = search_cells([{"latitude": "27.66167", "longitude": "85.34028"}], 5.0, 0.02)
    two = search_cells([{"latitude": "27.66167", "longitude": "85.34028"},
                        {"latitude": "27.67000", "longitude": "85.34500"}], 5.0, 0.02)
    assert len(one) == 36
    assert len(two) < 2 * len(one)        # the overlap is queried once, not twice


def test_a_station_without_coordinates_is_skipped():
    assert search_cells([{"latitude": "", "longitude": ""}], 5.0, 0.02) == []


def test_distant_stations_produce_separate_cells():
    far = search_cells([{"latitude": "27.66", "longitude": "85.34"},
                        {"latitude": "26.80", "longitude": "87.28"}], 5.0, 0.02)
    assert len(far) == 72                 # no overlap: 36 each


def test_the_cache_makes_a_run_resumable(tmp_path):
    path = tmp_path / "cells.jsonl"
    rows = [{"image_id": "1", "sequence": "s"}]
    path.write_text(json.dumps({"cell": "a", "images": rows}) + "\n"
                    + json.dumps({"cell": "b", "images": []}) + "\n")
    done, cached = load_cache(path)
    assert done == {"a", "b"}
    assert cached == rows


def test_a_truncated_final_line_does_not_crash_the_cache(tmp_path):
    # A run killed mid-write leaves a half line. It must be ignored, not fatal.
    path = tmp_path / "cells.jsonl"
    path.write_text(json.dumps({"cell": "a", "images": []}) + "\n" + '{"cell": "b", "ima')
    done, _ = load_cache(path)
    assert done == {"a"}


def test_a_missing_cache_is_empty(tmp_path):
    assert load_cache(tmp_path / "nope.jsonl") == (set(), [])


def test_images_repeated_across_touching_cells_are_deduped():
    rows = [{"image_id": "1", "sequence": "s"}, {"image_id": "1", "sequence": "s"},
            {"image_id": "2", "sequence": "s"}]
    assert len(dedupe_images(rows)) == 2
