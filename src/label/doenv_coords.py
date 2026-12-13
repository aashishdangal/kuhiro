"""Put DoENV's own station coordinates into `data/interim/doenv_stations.csv`.

The coordinates come from the portal's station list (`/gss/api/station/`) as
the Wayback Machine captured it on 2022-06-18
(`data/raw/aqms/pollution_gov_np_wayback/`, log.md D86). Before this, nine
stations were placed by an OpenStreetMap name search and were 0.5-2.7 km off.
Surkhet was 16.7 km off, even though it was tagged as published.

Run after anything that rebuilds the station table:

    python -m src.label.doenv_coords

The script is idempotent: a second run changes nothing. Every moved station keeps
its old coordinate and the size of the shift in `geocode_note`, so the change
can be audited.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from src.geo import haversine_km

DEFAULT_ARCHIVE = Path("data/raw/aqms/pollution_gov_np_wayback/gss_api_station_20220618102808.json")
DEFAULT_TABLE = Path("data/interim/doenv_stations.csv")
COORD_SOURCE = "doenv_portal_wayback_2022"

#: Portal name -> our station names. The portal listed a single "TU Kritipur"
#: in June 2022 while our "Kirtipur" sheet was recording, and the "TU" sheet
#: covers only 2021, so the two sheets are one site under two names.
ALIASES = {
    "TU Kritipur": ["TU", "Kirtipur"],
    "Shankapark": ["Shankhapark"],
    "GBS, Pkr": ["GBS Pokhara"],
    "DHM, Pkr": ["DHM Pokhara"],
    "PU Pkr": ["PU Pokhara"],
    "Bhaisipati": ["Bhaisepati"],
    "Bhimdatta (Mahendranagar)": ["Mahendranagar"],
}


def official_coordinates(archive: list[dict]) -> dict[str, tuple[float, float]]:
    """Our station name -> (lat, lon) from the portal's station list."""
    out: dict[str, tuple[float, float]] = {}
    for entry in archive:
        lat, lon = entry.get("latitude"), entry.get("longitude")
        if lat is None or lon is None:
            continue
        name = re.sub(r"\s+", " ", str(entry["name"])).strip()
        for ours in ALIASES.get(name, [name]):
            # 6 decimals (~0.1 m) is what the table stores; unrounded, a second
            # run would see a difference and rewrite every note.
            out[ours] = (round(float(lat), 6), round(float(lon), 6))
    return out


def apply(table: pd.DataFrame, official: dict[str, tuple[float, float]]) -> tuple[pd.DataFrame, list[dict]]:
    """A copy of `table` with official coordinates, plus a list of what changed."""
    table = table.copy()
    changes = []
    for index, row in table.iterrows():
        if row["name"] not in official:
            continue
        lat, lon = official[row["name"]]
        if row.get("coord_source") == COORD_SOURCE and abs(row.latitude - lat) < 1e-9 and abs(row.longitude - lon) < 1e-9:
            continue                                     # already applied
        shift = haversine_km(row.latitude, row.longitude, lat, lon)
        changes.append({"name": row["name"], "shift_km": round(shift, 3),
                        "old": f"{row.latitude:.6f},{row.longitude:.6f}",
                        "old_precision": row.get("geocode_precision", "")})
        table.at[index, "geocode_note"] = (
            f"official portal coordinate (pollution.gov.np station list, Wayback 2022-06-18); "
            f"moved {shift:.2f} km from {row.latitude:.6f},{row.longitude:.6f} "
            f"({row.get('geocode_precision', '')}, {row.get('coord_source', '')})")
        table.at[index, "latitude"] = lat
        table.at[index, "longitude"] = lon
        table.at[index, "geocode_precision"] = "station_published"
        table.at[index, "coord_source"] = COORD_SOURCE
    return table, changes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    args = parser.parse_args()

    official = official_coordinates(json.loads(args.archive.read_text(encoding="utf-8")))
    table = pd.read_csv(args.table, dtype=str, keep_default_na=False)
    numeric = table.copy()
    numeric["latitude"] = numeric.latitude.astype(float)
    numeric["longitude"] = numeric.longitude.astype(float)
    updated, changes = apply(numeric, official)
    unmatched = sorted(set(table.name) - set(official))

    for column in ("latitude", "longitude"):
        updated[column] = updated[column].map(lambda v: f"{float(v):.6f}")
    updated.to_csv(args.table, index=False)

    print(f"{len(changes)} station(s) moved to the official coordinate:")
    for c in sorted(changes, key=lambda c: -c["shift_km"]):
        print(f"  {c['name']:15s} {c['shift_km']:7.3f} km   (was {c['old']}, {c['old_precision']})")
    print(f"No portal coordinate (kept as is): {', '.join(unmatched) or 'none'}")


if __name__ == "__main__":
    main()
