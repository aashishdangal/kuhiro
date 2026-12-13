"""Weather request points for news photos (D79).

News photos carry a date but no position or hour, and their PM2.5 label is a day mean.
So the matching weather is the DAY MEAN at the Kathmandu Valley centre. This writes one
point per news day (valley centre, local noon) so that fetch_weather caches that day; the
modelling table then averages the cached hours of the local day.

    python -m src.label.news_weather_points      # -> data/interim/news_weather_points.csv
"""
from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

VALLEY_CENTRE = (27.70, 85.32)          # lat, lon: centre of the CLAUDE.md valley bbox
NOON_NPT_AS_UTC = "06:15:00Z"           # 12:00 Nepal time (UTC+05:45)
OUT = Path("data/interim/news_weather_points.csv")


def main() -> None:
    news = pd.read_csv("data/processed/news_photos.csv", dtype=str)
    days = sorted(news.article_date.dropna().unique())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "latitude", "longitude", "taken_at_utc"])
        for d in days:
            w.writerow([f"news_{d}", *VALLEY_CENTRE, f"{d}T{NOON_NPT_AS_UTC}"])
    print(f"wrote {OUT} ({len(days)} news days)")


if __name__ == "__main__":
    main()
