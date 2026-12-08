"""Screen a folder of photos for label-ability, WITHOUT ingesting anything.

Answers one question per photo: if this were ingested, could it carry a defensible
PM2.5 label, and at what tier? Nothing is copied, written or modified - this exists
so a pile of old phone photos can be triaged before any of it is uploaded.

It reads EXIF headers only and never decodes pixels, so it is fast on large folders.

    python -m src.ingest.screen_photos --source ~/Pictures/2020 --year 2020

Three things decide the answer:
  * **Time.** No EXIF DateTimeOriginal, no label. WhatsApp and Instagram copies have
    their metadata stripped, so they fail here - use the originals.
  * **Place.** No GPS, no distance to a station, no label. Same cause, same fix.
  * **Coverage.** A station only helps if it was reporting at the time. The low-cost
    network is recent, so for older photos only the official stations can help, and
    only if they are close enough.
"""

from __future__ import annotations

import argparse
import collections
import csv
from datetime import datetime
from pathlib import Path

import yaml

from src.geo import haversine_km
from src.ingest.add_photos import PHOTO_SUFFIXES, exif_moment, find_photos, read_exif
from src.nepal_time import to_local
from src.solar import solar_elevation_deg, sun_stratum

STATIONS = Path("data/interim/stations.csv")


def load_stations(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"no station table at {path}; run src.label.fetch_aq first")
    with path.open(newline="", encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle)
                if row.get("latitude") and row.get("longitude")]


def covers(station: dict, moment: datetime) -> bool | None:
    """Was this station reporting then? None when the date range is not known yet."""
    first, last = station.get("first_hour_utc"), station.get("last_hour_utc")
    if not first or not last:
        return None
    stamp = moment.strftime("%Y-%m-%dT%H:%M:%SZ")
    return first <= stamp <= last


def best_tier(distance_km: float, station_type: str, tiers: dict) -> str | None:
    """The best tier this distance could earn, ignoring the time gap (0 at ingest)."""
    for letter in ("A", "B", "C", "L"):
        rule = tiers.get(letter)
        if not rule or distance_km > rule["max_distance_km"]:
            continue
        if rule.get("station_type") == "official" and station_type != "official":
            continue
        return letter
    return None


def nearest(stations: list[dict], latitude: float, longitude: float,
            official_only: bool = False) -> tuple[dict | None, float]:
    best, best_km = None, float("inf")
    for station in stations:
        if official_only and station.get("station_type") != "official":
            continue
        km = haversine_km(latitude, longitude,
                          float(station["latitude"]), float(station["longitude"]))
        if km < best_km:
            best, best_km = station, km
    return best, best_km


def screen(photos: list[Path], stations: list[dict], tiers: dict,
           max_km: float) -> tuple[list[dict], list[str]]:
    results, problems = [], []
    for path in photos:
        try:
            exif = read_exif(path)
            moment, assumed = exif_moment(str(exif["datetime"]), str(exif["offset"]))
        except Exception as error:
            problems.append(f"{path.name}: {error}")
            continue
        latitude, longitude = exif["latitude"], exif["longitude"]
        if latitude is None or longitude is None:
            problems.append(f"{path.name}: no GPS in EXIF (a stripped copy?)")
            continue

        close, close_km = nearest(stations, latitude, longitude)
        official, official_km = nearest(stations, latitude, longitude, official_only=True)
        elevation = solar_elevation_deg(moment, latitude, longitude)
        tier = None
        if close and close_km <= max_km:
            tier = best_tier(close_km, close.get("station_type", "lowcost"), tiers)
        official_tier = None
        if official and official_km <= max_km:
            official_tier = best_tier(official_km, "official", tiers)

        results.append({
            "path": path,
            "moment": moment,
            "tz_assumed": assumed,
            "latitude": latitude,
            "longitude": longitude,
            "nearest": close,
            "nearest_km": close_km,
            "covered": covers(close, moment) if close else None,
            "official": official,
            "official_km": official_km,
            "official_covered": covers(official, moment) if official else None,
            "tier": tier,
            "official_tier": official_tier,
            "elevation": elevation,
            "stratum": sun_stratum(elevation),
        })
    return results, problems


def report(results: list[dict], problems: list[str], max_km: float,
           show: int, year: str | None) -> None:
    if year:
        results = [r for r in results if r["moment"].strftime("%Y") == year]
        print(f"filtered to {year}: {len(results)} photo(s)\n")
    if not results:
        print("no photos with usable time and GPS")
    else:
        print(f"{'local time':<17} {'stratum':<9} {'nearest station':<34} "
              f"{'km':>6} {'tier':>5}  {'official':>9} {'cover'}")
        print("-" * 100)
        for row in sorted(results, key=lambda r: r["moment"])[:show]:
            station = (row["nearest"] or {}).get("name", "-")[:33]
            cover = {True: "yes", False: "NO", None: "?"}[row["covered"]]
            official = (f"{row['official_km']:.1f} km" if row["official"] else "-")
            print(f"{to_local(row['moment']).strftime('%Y-%m-%d %H:%M'):<17} "
                  f"{row['stratum']:<9} {station:<34} {row['nearest_km']:>6.2f} "
                  f"{row['tier'] or '-':>5}  {official:>9} {cover:>5}")
        if len(results) > show:
            print(f"... and {len(results) - show} more (use --show)")

    print()
    print("=" * 70)
    labelable = [r for r in results if r["tier"]]
    official = [r for r in results if r["official_tier"]]
    print(f"  {len(results):>4} photo(s) with usable time and GPS")
    print(f"  {len(labelable):>4} within {max_km:g} km of ANY station "
          f"-> a label is possible")
    print(f"  {len(official):>4} within {max_km:g} km of an OFFICIAL station "
          f"-> tier A/B/C possible, which nothing we collect today can reach")
    unknown = [r for r in labelable if r["covered"] is None]
    if unknown:
        print(f"  {len(unknown):>4} whose station date-range is not known yet "
              f"(the history fetch writes it on completion)")
    missing = [r for r in labelable if r["covered"] is False]
    if missing:
        print(f"  {len(missing):>4} whose nearest station was NOT reporting then "
              f"-> no label after all")

    if labelable:
        print("\n  by month (the distribution that decides whether this is worth it):")
        months = collections.Counter(
            to_local(r["moment"]).strftime("%Y-%m") for r in labelable)
        for month, count in sorted(months.items()):
            print(f"    {month}  {'#' * min(count, 40)} {count}")
        print("\n  by illumination:")
        for stratum, count in collections.Counter(
                r["stratum"] for r in labelable).most_common():
            print(f"    {stratum:<9} {count}")

    if problems:
        print(f"\n  {len(problems)} photo(s) cannot be screened:")
        for note in problems[:12]:
            print(f"    {note}")
        if len(problems) > 12:
            print(f"    ... and {len(problems) - 12} more")

    print()
    print("Nothing was copied, written or ingested. This is a triage report only.")
    print("Prefer the HAZY photos: the dataset is starved at the dirty end of the")
    print("scale, and pleasant-day photos deepen the bias the paper has to defend.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--stations", type=Path, default=STATIONS)
    parser.add_argument("--config", type=Path, default=Path("configs/label_station.yaml"))
    parser.add_argument("--year", help="only report photos from this year")
    parser.add_argument("--show", type=int, default=40, help="rows to list")
    args = parser.parse_args()

    if not args.source.is_dir():
        print(f"not a folder: {args.source}")
        return 2
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    stations = load_stations(args.stations)
    max_km = float(config["matching"]["max_distance_km"])

    photos = find_photos(args.source)
    print(f"{len(photos)} photo file(s) under {args.source}")
    print(f"{len(stations)} station(s); "
          f"{sum(1 for s in stations if s.get('station_type') == 'official')} official\n")
    if not photos:
        return 0

    results, problems = screen(photos, stations, config["tiers"], max_km)
    report(results, problems, max_km, args.show, args.year)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
