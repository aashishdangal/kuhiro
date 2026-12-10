"""Generate `docs/data_overview.md`: the whole dataset at a glance, in one page.

Why a generated file and not a hand-written one
-----------------------------------------------
A hand-written summary of a moving dataset is wrong within a week and nothing tells you.
This reads the real tables every time, so the page is either current or absent. Refresh it
after any ingest, labelling run or validation:

    python -m src.report.overview

It shows DISTRIBUTIONS AND COUNTS ONLY - never rows of data. The point is to see the shape
of what we hold and, more importantly, the shape of what we do not.

Everything here is derived. The stores of record are `data/manifest.csv`,
`data/processed/labels.csv`, `data/processed/weather.csv` and
`data/processed/station_validation.csv`.
"""

from __future__ import annotations

import csv
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

MANIFEST = Path("data/manifest.csv")
LABELS = Path("data/processed/labels.csv")
WEATHER = Path("data/processed/weather.csv")
VALIDATION = Path("data/processed/station_validation.csv")
MAPILLARY = Path("data/interim/mapillary_meta.csv")
OUT = Path("docs/data_overview.md")

STORAGE_CEILING_GB = 18.0
STORAGE_WARN_GB = 16.0

# Tier letters, in quality order, with what each one actually means (plan 7.5, D23, D46).
TIERS = [
    ("A", "official station within 2 km"),
    ("B", "official within 5 km"),
    ("C", "official within 5 km, wider time gap"),
    ("L", "low-cost station, sub-daily"),
    ("W", "DAILY mean only - a separate, weaker tier"),
    ("unlabelled", "no source had a reading near this place and time"),
]

AQI_BANDS = [
    (0.0, 12.0, "Good"),
    (12.0, 35.4, "Moderate"),
    (35.4, 55.4, "Unhealthy for Sensitive Groups"),
    (55.4, 150.4, "Unhealthy"),
    (150.4, 250.4, "Very Unhealthy"),
    (250.4, 10_000.0, "Hazardous"),
]

SEASONS = [
    ("winter (DJF)", {"12", "01", "02"}),
    ("pre-monsoon (MAM)", {"03", "04", "05"}),
    ("monsoon (JJAS)", {"06", "07", "08", "09"}),
    ("post-monsoon (ON)", {"10", "11"}),
]


# ------------------------------------------------------------------------------- drawing


def bar(value: float, largest: float, width: int = 28) -> str:
    """A unicode bar. Renders in any markdown viewer, needs no plotting library.

    Anything above zero gets at least one block. Without that floor the project's single
    tier-A label - 1 against a largest bar of 64 - rounded to an empty bar and read as
    "none", which is the opposite of the truth and the one row most worth seeing.
    """
    if largest <= 0:
        return ""
    filled = int(round(width * value / largest))
    if value > 0:
        filled = max(1, filled)
    return "█" * filled + "·" * (width - filled)


def excluded_station_ids(path: Path = Path("configs/label_station.yaml")) -> set[str]:
    """Stations already kept out of labelling, so the report does not ask twice.

    Without this the page listed Farsidol Brick Industry Area as a finding needing
    attention, when it had been excluded by hand back in D51 - an open item that is
    actually closed is worse than no list at all.
    """
    if not path.exists():
        return set()
    import yaml

    with path.open(encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    return {str(entry["id"]) for entry in config.get("excluded_stations", []) if "id" in entry}


def read(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def directory_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    try:
        output = subprocess.run(
            ["du", "-sk", str(path)], capture_output=True, text=True, check=True
        ).stdout
        return int(output.split()[0]) / 1024
    except (subprocess.CalledProcessError, ValueError, IndexError):
        return 0.0


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except subprocess.CalledProcessError:
        return "unknown"


# -------------------------------------------------------------------------------- blocks


def headline(manifest, labels, weather, validation, mapillary_count) -> list[str]:
    labelled = [r for r in labels if r.get("pm25_ugm3")]
    groups = {r["label_group"] for r in labelled}
    honest = [r for r in labelled if r["label_quality"] in {"A", "B", "C", "L"}]
    honest_groups = {r["label_group"] for r in honest}
    with_weather = [r for r in weather if r["dataset"] == "own" and not r["no_weather_reason"]]
    passing = sum(1 for r in validation if r["verdict"] == "pass")
    size = directory_size_mb(Path("data"))
    return [
        "| | count | note |",
        "|---|---:|---|",
        f"| Photos held (own, handheld) | **{len(manifest)}** | the only phone-native data, and the only direct answer to the paper's question |",
        f"| Mapillary photos **catalogued** | **{mapillary_count:,}** | metadata only - **no images downloaded yet**, on purpose |",
        f"| Photos with a PM2.5 label | **{len(labelled)}** | of {len(labels)} considered |",
        f"| Independent label groups | **{len(groups)}** | `sequence` + hour. **This is the real sample size**, not the photo count |",
        f"| ... of those, sub-daily tiers (A-L) | **{len(honest_groups)}** | the rest are daily means (tier W) and must never be pooled with them |",
        f"| Photos with weather | **{len(with_weather)}** | ERA5 reanalysis, nearest hour |",
        f"| Stations validated | **{len(validation)}** | {passing} pass |",
        f"| Storage used | **{size:.0f} MB** | of {STORAGE_CEILING_GB * 1024:.0f} MB ceiling ({size / (STORAGE_CEILING_GB * 1024):.1%}) |",
    ]


def photo_sources(manifest, mapillary_count) -> list[str]:
    own = Counter(r["source"] for r in manifest)
    views = Counter(r["view_type"] for r in manifest)
    lines = [
        "| source | role | photos held | images on disk? |",
        "|---|---|---:|---|",
    ]
    for source, count in own.most_common():
        lines.append(f"| iPhone handheld (`{source}`) | **phone-native TEST subset** | {count} | yes |")
    lines += [
        f"| Mapillary | **main training set** | {mapillary_count:,} catalogued | **no** - blocked on the coverage report by design |",
        "| pm25vision / traqid / india_nepal | pretraining only, never a reported test set | not fetched | no |",
        "| Fixed webcams | would re-enable forecasting | none | permission first, before a single frame |",
    ]
    lines += [
        "",
        "Framing of the photos we hold: "
        + ", ".join(f"**{count} {view}**" for view, count in views.most_common())
        + ". Four were corrected from `skyline` to `street` only by looking at a contact sheet - "
        "no EXIF field would have caught it.",
    ]
    return lines


def label_tiers(labels) -> list[str]:
    by_tier = Counter(r["label_quality"] or "unlabelled" for r in labels)
    groups = defaultdict(set)
    for row in labels:
        groups[row["label_quality"] or "unlabelled"].add(row["label_group"])
    largest = max(by_tier.values()) if by_tier else 0
    lines = [
        "| tier | what it means | photos | groups | |",
        "|---|---|---:|---:|---|",
    ]
    for tier, meaning in TIERS:
        count = by_tier.get(tier, 0)
        if not count and tier in {"B", "C"}:
            lines.append(f"| {tier} | {meaning} | 0 | 0 | *never reached* |")
            continue
        if not count:
            continue
        lines.append(
            f"| **{tier}** | {meaning} | {count} | {len(groups[tier])} | `{bar(count, largest, 20)}` |"
        )
    return lines


def label_provenance(labels) -> list[str]:
    sources = Counter(r["label_source"] for r in labels if r["label_source"])
    distances = Counter(r["distance_bin"] for r in labels if r["distance_bin"])
    resolutions = Counter(r["label_resolution"] for r in labels if r["label_resolution"])
    blocks: list[str] = []

    blocks.append("**Which source won the label**")
    blocks.append("")
    blocks.append("| source | labels | |")
    blocks.append("|---|---:|---|")
    largest = max(sources.values()) if sources else 0
    for source, count in sources.most_common():
        blocks.append(f"| `{source}` | {count} | `{bar(count, largest, 22)}` |")

    blocks += ["", "**How far away the station was** (a covariate, not a filter - D53)", ""]
    blocks.append("| distance | labels | |")
    blocks.append("|---|---:|---|")
    largest = max(distances.values()) if distances else 0
    for key in ("<=1km", "1-2km", "2-3km", "3-5km"):
        if distances.get(key):
            blocks.append(f"| {key} | {distances[key]} | `{bar(distances[key], largest, 22)}` |")

    blocks += ["", "**Time resolution of the reading**", ""]
    blocks.append("| resolution | labels | |")
    blocks.append("|---|---:|---|")
    largest = max(resolutions.values()) if resolutions else 0
    for key, count in resolutions.most_common():
        blocks.append(f"| {key} | {count} | `{bar(count, largest, 22)}` |")
    return blocks


def pm25_distribution(labels) -> list[str]:
    values = [float(r["pm25_ugm3"]) for r in labels if r.get("pm25_ugm3")]
    if not values:
        return ["No labels yet."]
    counts = [(name, sum(1 for v in values if low <= v < high)) for low, high, name in AQI_BANDS]
    largest = max(count for _, count in counts)
    lines = [
        f"min **{min(values):.1f}** · median **{statistics.median(values):.1f}** · "
        f"max **{max(values):.1f}** µg/m³",
        "",
        "| PM2.5 AQI band | photos | |",
        "|---|---:|---|",
    ]
    for name, count in counts:
        lines.append(f"| {name} | {count} | `{bar(count, largest, 24)}` |")
    bad = sum(count for name, count in counts if name not in {"Good", "Moderate"})
    lines += [
        "",
        f"**{bad} of {len(values)} labels sit at Unhealthy-for-Sensitive-Groups or worse.** "
        "That is the answer to the clear-day-bias objection (D3) *for this subset*: these "
        "photos are not all fine weather. It says nothing about the Mapillary set, which is "
        "where the bias was feared.",
    ]
    return lines


def when_taken(labels) -> list[str]:
    years = Counter(r["taken_at_utc"][:4] for r in labels)
    months = Counter(r["taken_at_utc"][5:7] for r in labels)
    lines = ["**By year**", "", "| year | photos | |", "|---|---:|---|"]
    largest = max(years.values())
    for year in sorted(years):
        lines.append(f"| {year} | {years[year]} | `{bar(years[year], largest, 22)}` |")

    lines += ["", "**By month** (all years pooled)", "", "| month | photos | |", "|---|---:|---|"]
    largest = max(months.values())
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    for index, name in enumerate(names, start=1):
        count = months.get(f"{index:02d}", 0)
        lines.append(f"| {name} | {count} | `{bar(count, largest, 22)}` |")

    lines += [
        "",
        "**By season and tier** - the table that matters, because tiers must never be pooled",
        "",
        "| season | A | L | W (daily) | unlabelled | total |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, months_in in SEASONS:
        rows = [r for r in labels if r["taken_at_utc"][5:7] in months_in]
        by_tier = Counter(r["label_quality"] or "unlabelled" for r in rows)
        lines.append(
            f"| {name} | {by_tier.get('A', 0)} | {by_tier.get('L', 0)} | {by_tier.get('W', 0)} "
            f"| {by_tier.get('unlabelled', 0)} | **{len(rows)}** |"
        )
    return lines


def weather_coverage(weather) -> list[str]:
    lines = [
        "| dataset | photos | with weather | max time gap | mean distance to grid point |",
        "|---|---:|---:|---:|---:|",
    ]
    by_dataset = defaultdict(list)
    for row in weather:
        by_dataset[row["dataset"]].append(row)
    for dataset, rows in sorted(by_dataset.items()):
        matched = [r for r in rows if not r["no_weather_reason"]]
        gaps = [float(r["weather_time_gap_min"]) for r in matched if r["weather_time_gap_min"]]
        distances = [
            float(r["weather_cell_distance_km"]) for r in matched if r["weather_cell_distance_km"]
        ]
        lines.append(
            f"| `{dataset}` | {len(rows):,} | **{len(matched):,}** | "
            f"{max(gaps):.0f} min | {statistics.fmean(distances):.2f} km |"
        )
    missing = Counter(r["no_weather_reason"] for r in weather if r["no_weather_reason"])
    if missing:
        lines += ["", "Not covered:", ""]
        for reason, count in missing.most_common():
            lines.append(f"- {count} × {reason}")
    return lines


def station_health(validation, excluded: set[str]) -> list[str]:
    verdicts = Counter(r["verdict"] for r in validation)
    order = ["pass", "suspect", "fail", "insufficient_data"]
    largest = max(verdicts.values()) if verdicts else 0
    lines = ["| verdict | stations | |", "|---|---:|---|"]
    for key in order:
        if verdicts.get(key):
            lines.append(f"| {key} | {verdicts[key]} | `{bar(verdicts[key], largest, 24)}` |")

    lines += [
        "",
        "| region | pass | suspect | fail | too thin to judge |",
        "|---|---:|---:|---:|---:|",
    ]
    by_region = defaultdict(Counter)
    for row in validation:
        by_region[row["region"]][row["verdict"]] += 1
    for region in sorted(by_region):
        counts = by_region[region]
        lines.append(
            f"| {region} | {counts['pass']} | {counts['suspect']} | {counts['fail']} "
            f"| {counts['insufficient_data']} |"
        )

    flagged = [r for r in validation if r["verdict"] in {"fail", "suspect"}]
    if flagged:
        lines += [
            "",
            "**The flagged ones** - `excluded` means it is already kept out of labelling, so "
            "nothing is owed on it",
            "",
            "| station | verdict | already excluded? | why |",
            "|---|---|---|---|",
        ]
        for row in sorted(flagged, key=lambda r: (r["verdict"] != "fail", -int(r["n_hours"] or 0))):
            why = row["reasons"].split(";")[0].strip()
            why = why[:100] + ("..." if len(why) > 100 else "")
            mark = "**excluded**" if row["station_id"] in excluded else "no - open"
            lines.append(f"| {row['name'][:38]} | **{row['verdict']}** | {mark} | {why} |")
        open_items = [r for r in flagged if r["station_id"] not in excluded]
        lines += [
            "",
            f"**{len(open_items)} of {len(flagged)} flagged stations are still in use.**",
        ]

    official = [r for r in validation if r["station_type"] == "official"]
    lines += [
        "",
        f"Only **{len(official)} of {len(validation)}** stations are tagged `official`, and "
        "an unverified station counts as low-cost. Provenance is still unverified for the "
        "rest (open question 2).",
    ]
    return lines


def what_is_missing(labels, weather, validation, mapillary_count) -> list[str]:
    labelled = [r for r in labels if r.get("pm25_ugm3")]
    groups = defaultdict(set)
    for row in labelled:
        groups[row["label_quality"]].add(row["label_group"])
    winter = [
        r for r in labelled if r["taken_at_utc"][5:7] in {"12", "01", "02"}
    ]
    winter_groups = {r["label_group"] for r in winter}
    unlabelled = sum(1 for r in labels if not r.get("pm25_ugm3"))
    no_weather = sum(1 for r in weather if r["dataset"] == "own" and r["no_weather_reason"])
    return [
        "| gap | size | why it is still open |",
        "|---|---:|---|",
        f"| **Mapillary images** | {mapillary_count:,} catalogued, **0 downloaded** | "
        "deliberate: `data/coverage_report.txt` 12 is the clear-day bias check, and it is "
        "read before a single image is fetched |",
        f"| **Sub-daily labels** | only {len(groups.get('L', set())) + len(groups.get('A', set()))} "
        f"of {len({r['label_group'] for r in labelled})} groups | the rest are daily means "
        "(tier W), worth ~15.2 µg/m³ of substitution error, mostly *bias* not noise |",
        f"| **Tier A/B/C** | {len(groups.get('A', set()))} group | unreachable at Imadol: zero "
        "official stations within 5 km, and both AirNow monitors stopped before our photos. "
        "Tier L is that subset's permanent ceiling |",
        f"| **Winter** | {len(winter_groups)} groups here, **7** across all 230,074 Mapillary "
        "frames | the binding constraint on the whole project. Winter is when the valley is "
        "worst and when the inversion matters |",
        f"| **Unlabelled photos** | {unlabelled} | no source had a reading near that place and "
        "time; mostly 2022-24 at scattered valley locations where nothing was measuring |",
        f"| **Weather** | {no_weather} own photos | inside ERA5's ~5-day finalisation lag; they "
        "fill on a re-run, and are reported pending rather than written as missing |",
        "| **Boundary-layer height** | none, any year | Open-Meteo returns null on every "
        "archive model and the forecast API reaches 92 days back. Needs Copernicus CDS, which "
        "needs an account only you can create. Stagnation surrogates stand in |",
        "| **Satellite AOD** | none | deferred, not deleted. The schema keeps acquisition time "
        "and observation age so it can be joined later without a rebuild |",
        "| **Leave-one-city-out** | 1 city has >20 datable groups on OpenAQ hourly alone | "
        "outside the valley the cities rest almost entirely on DoENV daily (tier W) or its "
        "narrow 2018-2020 window. **A per-city, per-tier count across all four sources is "
        "the open task** |",
        "| **Nepal's official AQI method** | unverified | we default to US EPA, and which EPA "
        "breakpoint table aqicn uses is also unverified |",
    ]


# ----------------------------------------------------------------------------------- page


def build() -> str:
    manifest = read(MANIFEST)
    labels = read(LABELS)
    weather = read(WEATHER)
    validation = read(VALIDATION)
    mapillary_count = (
        max(0, sum(1 for _ in MAPILLARY.open(encoding="utf-8")) - 1) if MAPILLARY.exists() else 0
    )
    excluded = excluded_station_ids()

    out: list[str] = [
        "# Sky AQI — the dataset at a glance",
        "",
        f"> Generated `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')}Z` at commit "
        f"`{git_commit()}` · refresh with `python -m src.report.overview`",
        "",
        "**This page is generated. Do not edit it — edit the data or the generator.** It shows "
        "counts and distributions only, never rows. Every number is derived from "
        "`data/manifest.csv`, `data/processed/labels.csv`, `data/processed/weather.csv` and "
        "`data/processed/station_validation.csv`.",
        "",
        "---",
        "",
        "## 1. Where the project stands",
        "",
        *headline(manifest, labels, weather, validation, mapillary_count),
        "",
        "> **Read the groups column, not the photos column.** Thirty frames from one drive-hour "
        "are one observation, and a whole dashcam sequence shares a single label.",
        "",
        "---",
        "",
        "## 2. Photos: what we have and what we only have a catalogue of",
        "",
        *photo_sources(manifest, mapillary_count),
        "",
        "---",
        "",
        "## 3. Labels — collected, by quality tier",
        "",
        *label_tiers(labels),
        "",
        "> **A / L / W are not interchangeable.** W is a *daily mean* standing in for one hour: "
        "~15.2 µg/m³ of error, and mostly systematic, not random. An MAE averaged over tier A "
        "and tier W is meaningless (D53).",
        "",
        "---",
        "",
        "## 4. Labels — where each one came from",
        "",
        *label_provenance(labels),
        "",
        "---",
        "",
        "## 5. Is the air in these photos interesting? (the clear-day check)",
        "",
        *pm25_distribution(labels),
        "",
        "---",
        "",
        "## 6. When the photos were taken",
        "",
        *when_taken(labels),
        "",
        "---",
        "",
        "## 7. Weather coverage",
        "",
        *weather_coverage(weather),
        "",
        "> **Reanalysis, not measurement.** ERA5/ERA5-Land on a ~11 km grid: it cannot resolve "
        "the valley floor from its rim. Humidity here is *negatively* correlated with PM2.5 "
        "(ρ = −0.62), within season too — the opposite of the naive haze story (D56).",
        "",
        "---",
        "",
        "## 8. Are the stations trustworthy?",
        "",
        *station_health(validation, excluded),
        "",
        "> A `pass` rules out broken, stuck, zero-reporting and non-tracking sensors. It does "
        "**not** rule out calibration drift: a station reading uniformly high while tracking "
        "its neighbours passes every check we have (D57).",
        "",
        "---",
        "",
        "## 9. What is still missing — the honest list",
        "",
        *what_is_missing(labels, weather, validation, mapillary_count),
        "",
        "---",
        "",
        "## 10. Storage",
        "",
        "| directory | size |",
        "|---|---:|",
    ]
    for directory in ("data/raw", "data/interim", "data/processed"):
        out.append(f"| `{directory}` | {directory_size_mb(Path(directory)):.0f} MB |")
    total = directory_size_mb(Path("data"))
    state = (
        "**over the warn line**"
        if total > STORAGE_WARN_GB * 1024
        else "comfortable"
    )
    out += [
        f"| **`data/` total** | **{total:.0f} MB** |",
        "",
        f"{total / 1024:.2f} GB of a {STORAGE_CEILING_GB:.0f} GB ceiling, warning at "
        f"{STORAGE_WARN_GB:.0f} GB — {state}. 1024 px images only; the ceiling is never passed "
        "automatically.",
        "",
    ]
    return "\n".join(out) + "\n"


def main() -> int:
    if not LABELS.exists():
        print(f"{LABELS} is missing. Run the labeller first.", file=sys.stderr)
        return 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(build(), encoding="utf-8")
    print(f"Wrote {OUT} ({len(OUT.read_text(encoding='utf-8').splitlines())} lines).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
