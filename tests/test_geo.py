import math

import pytest

from src.geo import (box_around, cell_key, cell_width_m, grid_cells, haversine_km,
                     in_bbox, km_to_deg_lat, km_to_deg_lon, split_cell)

IMADOL = (27.66167, 85.34028)


def test_haversine_against_a_known_distance():
    # Imadol to Kalikasthan, measured in log.md D20 as 4.61 km.
    assert haversine_km(*IMADOL, 27.701371, 85.32681) == pytest.approx(4.6, abs=0.2)


def test_haversine_is_zero_for_the_same_point():
    assert haversine_km(*IMADOL, *IMADOL) == pytest.approx(0.0, abs=1e-9)


def test_longitude_degrees_shrink_with_latitude():
    # One degree of longitude is ~111 km at the equator but only ~98 km here.
    assert km_to_deg_lon(111.32, 0.0) == pytest.approx(1.0, abs=0.01)
    assert km_to_deg_lon(111.32, 27.66) > 1.0
    assert km_to_deg_lat(110.574) == pytest.approx(1.0, abs=0.01)


def test_box_around_has_the_requested_half_width():
    box = box_around(*IMADOL, 5.0)
    min_lon, min_lat, max_lon, max_lat = box
    assert haversine_km(IMADOL[0], min_lon, IMADOL[0], max_lon) / 2 == pytest.approx(5.0, abs=0.1)
    assert haversine_km(min_lat, IMADOL[1], max_lat, IMADOL[1]) / 2 == pytest.approx(5.0, abs=0.1)
    assert in_bbox(*IMADOL, box)


def test_a_point_outside_the_box_is_rejected():
    assert not in_bbox(27.75, 85.34, box_around(*IMADOL, 5.0))


def test_grid_cells_cover_the_box_and_snap_to_a_lattice():
    cells = grid_cells(box_around(*IMADOL, 5.0), 0.02)
    assert len(cells) == 36
    # Snapped to the lattice: every edge is a whole multiple of the step.
    for cell in cells:
        for value in cell:
            assert abs(value / 0.02 - round(value / 0.02)) < 1e-6


def test_two_nearby_stations_share_their_overlapping_cells():
    # This is what replaces the plan's "merge overlapping squares": identical
    # cells, so a set de-duplicates them exactly.
    a = {cell_key(c) for c in grid_cells(box_around(27.66167, 85.34028, 5.0), 0.02)}
    b = {cell_key(c) for c in grid_cells(box_around(27.67000, 85.34500, 5.0), 0.02)}
    assert a & b                       # they overlap
    assert len(a | b) < len(a) + len(b)


def test_split_cell_quarters_the_area():
    cell = (85.30, 27.66, 85.32, 27.68)
    quarters = split_cell(cell)
    assert len(quarters) == 4
    assert cell_width_m(quarters[0]) == pytest.approx(cell_width_m(cell) / 2, rel=0.01)
    # The four quarters together span the original box.
    assert min(q[0] for q in quarters) == cell[0]
    assert max(q[2] for q in quarters) == cell[2]


def test_cell_width_at_this_latitude():
    # 0.02 degrees of longitude at 27.7 N is about 2 km.
    assert cell_width_m((85.30, 27.66, 85.32, 27.68)) == pytest.approx(1970, abs=50)
