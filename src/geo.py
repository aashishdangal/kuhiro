"""Geographic helpers shared by the fetchers and the dataset build.

Distances are great-circle (haversine). Bounding boxes are (min_lon, min_lat,
max_lon, max_lat) in degrees, the order the Mapillary API expects.
"""

from __future__ import annotations

import math

EARTH_RADIUS_KM = 6371.0088

Bbox = tuple[float, float, float, float]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km between two points given in degrees."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = phi2 - phi1
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def km_to_deg_lat(km: float) -> float:
    """Degrees of latitude spanned by `km`. Constant everywhere."""
    return km / 110.574


def km_to_deg_lon(km: float, at_latitude: float) -> float:
    """Degrees of longitude spanned by `km` at a given latitude.

    Lines of longitude converge toward the poles, so this shrinks as you go
    north. At Kathmandu's 27.7 deg N one degree of longitude is about 98 km,
    not 111.
    """
    scale = 111.320 * math.cos(math.radians(at_latitude))
    return km / max(scale, 1e-9)


def box_around(latitude: float, longitude: float, radius_km: float) -> Bbox:
    """A square bbox of half-width `radius_km` around a point.

    This is the search area for one station (plan 4). It is a square rather
    than a circle on purpose: the API takes rectangles. Photos in the corners
    are up to radius*sqrt(2) away, so the distance filter still has to run
    afterwards.
    """
    d_lat = km_to_deg_lat(radius_km)
    d_lon = km_to_deg_lon(radius_km, latitude)
    return (longitude - d_lon, latitude - d_lat, longitude + d_lon, latitude + d_lat)


def in_bbox(latitude: float, longitude: float, bbox: Bbox) -> bool:
    """True if the point falls inside the bbox (edges count as inside)."""
    min_lon, min_lat, max_lon, max_lat = bbox
    return min_lon <= longitude <= max_lon and min_lat <= latitude <= max_lat


def grid_cells(bbox: Bbox, step_deg: float) -> list[Bbox]:
    """Cover a bbox with a grid of cells of about `step_deg` on a side.

    Cells are snapped to a global lattice of multiples of `step_deg`, so two
    overlapping station boxes produce *identical* cells where they overlap
    rather than two offset ones. That is what makes de-duplication possible
    later: the same ground is always the same cell.
    """
    min_lon, min_lat, max_lon, max_lat = bbox
    cells: list[Bbox] = []
    i0, i1 = math.floor(min_lon / step_deg), math.floor(max_lon / step_deg)
    j0, j1 = math.floor(min_lat / step_deg), math.floor(max_lat / step_deg)
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            cells.append((i * step_deg, j * step_deg, (i + 1) * step_deg, (j + 1) * step_deg))
    return cells


def split_cell(bbox: Bbox) -> list[Bbox]:
    """Split one cell into four quarters (the quadtree step, plan 4).

    Used when the API returns a full page for a cell, which means it truncated
    the results and we cannot know what was left out.
    """
    min_lon, min_lat, max_lon, max_lat = bbox
    mid_lon = (min_lon + max_lon) / 2
    mid_lat = (min_lat + max_lat) / 2
    return [
        (min_lon, min_lat, mid_lon, mid_lat),
        (mid_lon, min_lat, max_lon, mid_lat),
        (min_lon, mid_lat, mid_lon, max_lat),
        (mid_lon, mid_lat, max_lon, max_lat),
    ]


def cell_width_m(bbox: Bbox) -> float:
    """Approximate width of a cell in metres, at its own latitude."""
    min_lon, min_lat, max_lon, max_lat = bbox
    mid_lat = (min_lat + max_lat) / 2
    return haversine_km(mid_lat, min_lon, mid_lat, max_lon) * 1000.0


def cell_key(bbox: Bbox, places: int = 6) -> str:
    """A stable string id for a cell, used to skip cells already fetched."""
    return ",".join(f"{v:.{places}f}" for v in bbox)
