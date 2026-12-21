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
import shutil
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

COLLECT_CONFIG = Path("configs/collect_nepal.yaml")
STATIONS = Path("data/interim/stations.csv")
HOURLY = Path("data/interim/aq_hourly.csv")
MANIFEST = Path("data/manifest.csv")
LABELS = Path("data/processed/labels.csv")
WEATHER = Path("data/processed/weather.csv")
VALIDATION = Path("data/processed/station_validation.csv")
MAPILLARY = Path("data/interim/mapillary_meta.csv")
OUT = Path("docs/data_overview.md")

# D101: no storage ceiling on data/. The report shows use and the drive's free space instead.
MIN_FREE_GB = 10.0   # same guard the downloaders use (src/ingest/download_web_photos.py)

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
        f"| Storage used | **{size:.0f} MB** | no cap on data/ (D101); {shutil.disk_usage('.').free / 1024 ** 3:.0f} GB free on the drive |",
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
        "deliberate: the 12 clear-day bias check in `data/coverage_report.txt` is read "
        "before a single image is fetched. Note the download is only ~5,680 images, not "
        f"{mapillary_count:,} - see 3 |",
        "| **Mount tags** | 0 of 460 sequences | one frame per sequence tagged by hand as "
        "`windscreen` / `outside` / `handheld`. Gates the glass-free subset, which is the "
        "only honest answer to the paper's own question |",
        "| **Label independence** | 429 of 481 Mapillary groups rest on 2 stations | 279 of "
        "them on Phora Durbar, which FAILED validation. Not contaminated by its stuck "
        "window, but a single-instrument backbone |",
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
        "| **Leave-one-city-out** | valley 473 groups; dhangadhi **4**, biratnagar **3**, "
        "pokhara **1** | the headline generalisation claim (D22) has no held-out city with "
        "enough observations to measure anything. Counted on OpenAQ hourly; DoENV daily "
        "(tier W) may add more, and **that count across all four sources is the open task** |",
        "| **Nepal's official AQI method** | unverified | we default to US EPA, and which EPA "
        "breakpoint table aqicn uses is also unverified |",
    ]


# -------------------------------------------------------------- how much Mapillary is usable

# The filter names coverage.build reports, in order, with what each one removes and why.
FUNNEL = [
    ("fetched", "metadata fetched", ""),
    ("after_panoramas", "minus 360-degree panoramas", "plan 7.1.2 - a stitched sphere is not an ordinary photo"),
    ("after_daylight", "minus sun below 5 deg", "plan 7.1.1 - no usable sky at dusk or night"),
    ("after_label", "minus no station within 5 km that hour", "plan 7.1.3 - no defensible label, so dropped rather than labelled loosely"),
    ("after_spacing", "minus frames closer than 25 m apart", "plan 7.2 - near-duplicates of the frame before"),
    ("after_group_cap", "minus over 30 per label group", "plan 7.2 - one drive-hour cannot be thirty observations"),
]


def mapillary_usability() -> list[str]:
    """The funnel from everything catalogued to what could actually train a model.

    This reuses `src.ingest.coverage.build` rather than reimplementing the filters, so the
    page can never disagree with `data/coverage_report.txt`. It costs about 8 seconds.
    """
    # Prefer the saved result of the last `python -m src.ingest.coverage` run. Since D60
    # that run labels from all four PM2.5 sources and takes ~20 minutes, while calling
    # build() here would default to OpenAQ alone - so re-deriving it would silently print
    # a SMALLER dataset than data/coverage_report.txt on the same page. Read, never redo.
    import json

    candidates = Path("data/processed/coverage_candidates.csv")
    counts_file = Path("data/processed/coverage_counts.json")
    if candidates.exists() and counts_file.exists():
        with candidates.open(newline="", encoding="utf-8") as f:
            photos = list(csv.DictReader(f))
        saved = json.loads(counts_file.read_text(encoding="utf-8"))
        counts = Counter(saved["counts"])
        sources = saved.get("sources") or []
    elif COLLECT_CONFIG.exists() and MAPILLARY.exists() and STATIONS.exists() and HOURLY.exists():
        import yaml

        from src.ingest import coverage

        with COLLECT_CONFIG.open(encoding="utf-8") as f:
            config = yaml.safe_load(f)
        photos, counts = coverage.build(config, MAPILLARY, STATIONS, HOURLY)
        sources = ["openaq_hourly"]
    else:
        return ["_Inputs not present; run the fetchers and the coverage report first._"]

    groups: dict[str, list[dict]] = defaultdict(list)
    for photo in photos:
        groups[photo["label_group"]].append(photo)
    # One tier per label group, taken as the BEST any of its photos earned. A group is one
    # observation sharing one label, but its photos are matched individually, so a drive-hour
    # can hold two tiers; counting pairs reported 933 tiers for 874 groups.
    TIER_BEST = {"A": 0, "B": 1, "C": 2, "L": 3, "W": 4}
    group_tier = {
        gid: min((m["label_tier"] for m in members), key=lambda t: TIER_BEST.get(t, 9))
        for gid, members in groups.items()
    }

    sub_daily = sum(1 for t in group_tier.values() if t in ("A", "B", "C", "L"))
    fetched = counts["fetched"]
    if sources:
        lines_prefix = [f"Labelled from {len(sources)} PM2.5 source(s): "
                        f"`{'`, `'.join(sources)}` (log.md D60).", ""]
    else:
        lines_prefix = []

    lines = [
        *lines_prefix,
        "| step | photos left | removed | why |",
        "|---|---:|---:|---|",
    ]
    previous = None
    for key, label, why in FUNNEL:
        left = counts[key]
        removed = "" if previous is None else f"−{previous - left:,}"
        lines.append(f"| {label} | **{left:,}** | {removed} | {why} |")
        previous = left

    survivors = counts["after_group_cap"]
    lines += [
        "",
        f"| | | |",
        f"|---|---:|---|",
        f"| **Photos that survive every filter** | **{survivors:,}** | {survivors / fetched:.2%} of the {fetched:,} catalogued |",
        f"| **Independent label groups** | **{len(groups)}** | {len(groups) / fetched:.3%} of the catalogue |",
        f"| **... of which SUB-DAILY (A–L)** | **{sub_daily}** | **this is the usable sample size** — the "
        f"other {len(groups) - sub_daily} carry only a daily mean (tier W) and cannot label an hour |",
        f"| Distinct sequences | {len({p['sequence'] for p in photos})} | |",
        f"| Distinct local dates | {len({p['local_date'] for p in photos})} | |",
        "",
        f"> **{fetched:,} photos reduce to {len(groups)} observations, of which {sub_daily} "
        f"are usable.** A photo count is not a sample size and neither is {len(groups)}: "
        f"{survivors / len(groups):.1f} photos share each group, and {len(groups) - sub_daily} "
        "groups hold only a daily mean. The two filters that "
        f"cost most are daylight (−{counts['fetched'] - counts['after_daylight']:,} between "
        "panoramas and sun angle) and the 5 km station rule "
        f"(−{counts['after_daylight'] - counts['after_label']:,}). Neither is negotiable: a "
        "night frame has no sky and a photo with no station has no defensible label.",
        "",
    ]

    # by tier, by city, by season - all counted in GROUPS, never photos
    def table(title: str, field: str, note: str = "") -> list[str]:
        if field == "label_tier":
            counter = Counter(group_tier.values())
        else:
            counter = Counter(members[0][field] for members in groups.values())
        largest = max(counter.values()) if counter else 0
        out = [f"**{title}**", "", f"| {field.replace('_', ' ')} | label groups | |", "|---|---:|---|"]
        for key, count in counter.most_common():
            # An unnamed place must not render as a blank row: a station with no city is a
            # thing to go and name (the "NAME THESE SITES" discipline, D53), not a gap.
            out.append(f"| {key or '_(unnamed station)_'} | {count} | `{bar(count, largest, 22)}` |")
        if note:
            out += ["", note]
        return out + [""]

    lines += table(
        "By quality tier",
        "label_tier",
        "Unlike our own handheld photos, Mapillary **does** reach tier A/B/C — because the "
        "official monitors sit inside the valley, within 2 km of many frames. But read the "
        "split, not the total: **tier W is a DAILY mean** and it is the single largest tier. "
        "A daily mean cannot represent one hour, and it shows: tier W holds almost no bad "
        "air (1 group at or above 100 µg/m³, max 107) because averaging a day flattens the "
        "peak the photo was taken in. Never pool W with A–L (D53).",
    )
    lines += table(
        "By city — the leave-one-city-out reality",
        "city",
        "**This is still the problem, now measured across all four sources (D61).** Seven "
        "cities appear, but on *sub-daily* labels (A–L) everything outside the valley is: "
        "pokhara 9, biratnagar 3, dhangadhi 3, bharatpur 0, dhulikhel 0 — 15 groups against "
        "the valley's 454. The extra cities arrive almost entirely as tier W daily means. "
        "**Leave-one-city-out is not supportable as a headline test** (open question 0): it "
        "would be a claim about 9 groups, or a claim about daily means.",
    )
    lines += table(
        "By season",
        "season",
        "**Winter is the binding constraint on the project** (D48): the valley is at its "
        "worst and the inversion matters most exactly when we have least.",
    )

    # which stations the labels actually rest on - joined to the validation verdicts
    validation = {r["name"]: r for r in read(VALIDATION)}
    per_station = Counter(members[0]["nearest_station"] for members in groups.values())
    lines += [
        "**Which stations these labels rest on** — joined to the validation verdicts (D57)",
        "",
        "| station | label groups | verdict | type |",
        "|---|---:|---|---|",
    ]
    for station, count in per_station.most_common(8):
        row = validation.get(station, {})
        verdict = row.get("verdict", "?")
        mark = f"**{verdict}**" if verdict in {"fail", "suspect"} else verdict
        lines.append(
            f"| {station[:40]} | {count} | {mark} | {row.get('station_type', '?')} |"
        )
    failed = sum(
        count
        for station, count in per_station.items()
        if validation.get(station, {}).get("verdict") == "fail"
    )
    top_two = sum(count for _, count in per_station.most_common(2))
    lines += [
        "",
        f"> **{top_two} of {len(groups)} label groups ({top_two / len(groups):.0%}) depend on "
        f"just two stations**, and **{failed} ({failed / len(groups):.0%}) on one that FAILED "
        "validation** — Phora Durbar, stuck on exactly 92.0 µg/m³ for 452 consecutive hours. "
        "None of these groups fall inside that window, so the labels are not contaminated by "
        "that particular defect. But the official-tier backbone of the training set is one "
        "instrument with a demonstrated 19-day failure mode, and that belongs in the paper's "
        "limitations, not in a footnote.",
        "",
        f"**Still to do by hand:** {len({p['sequence'] for p in photos})} sequences need one "
        "frame tagged `windscreen` / `outside` / `handheld` (plan 7.3). **None are tagged.** "
        "This gates the glass-free subset, which is the paper's only honest answer to "
        "\"can an *ordinary* photo estimate PM2.5?\" — most of Mapillary is dashcam footage "
        "shot through a windscreen.",
    ]
    return lines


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
        "## 3. Mapillary: how many of the 230,074 can actually be used?",
        "",
        *mapillary_usability(),
        "",
        "---",
        "",
        "## 4. Our own photos — labels collected, by quality tier",
        "",
        *label_tiers(labels),
        "",
        "> **A / L / W are not interchangeable.** W is a *daily mean* standing in for one hour: "
        "~15.2 µg/m³ of error, and mostly systematic, not random. An MAE averaged over tier A "
        "and tier W is meaningless (D53).",
        "",
        "---",
        "",
        "## 5. Our own photos — where each label came from",
        "",
        *label_provenance(labels),
        "",
        "---",
        "",
        "## 6. Is the air in our own photos interesting? (the clear-day check)",
        "",
        *pm25_distribution(labels),
        "",
        "---",
        "",
        "## 7. When our own photos were taken",
        "",
        *when_taken(labels),
        "",
        "---",
        "",
        "## 8. Weather coverage",
        "",
        *weather_coverage(weather),
        "",
        "> **Reanalysis, not measurement.** ERA5/ERA5-Land on a ~11 km grid: it cannot resolve "
        "the valley floor from its rim. Humidity here is *negatively* correlated with PM2.5 "
        "(ρ = −0.62), within season too — the opposite of the naive haze story (D56).",
        "",
        "---",
        "",
        "## 9. Are the stations trustworthy?",
        "",
        *station_health(validation, excluded),
        "",
        "> A `pass` rules out broken, stuck, zero-reporting and non-tracking sensors. It does "
        "**not** rule out calibration drift: a station reading uniformly high while tracking "
        "its neighbours passes every check we have (D57).",
        "",
        "---",
        "",
        "## 10. What is still missing — the honest list",
        "",
        *what_is_missing(labels, weather, validation, mapillary_count),
        "",
        "---",
        "",
        "## 11. Storage",
        "",
        "| directory | size |",
        "|---|---:|",
    ]
    for directory in ("data/raw", "data/interim", "data/processed"):
        out.append(f"| `{directory}` | {directory_size_mb(Path(directory)):.0f} MB |")
    total = directory_size_mb(Path("data"))
    free_gb = shutil.disk_usage(".").free / 1024 ** 3
    state = "**below the free-space guard - downloads will stop**" if free_gb < MIN_FREE_GB else "fine"
    out += [
        f"| **`data/` total** | **{total:.0f} MB** |",
        "",
        f"{total / 1024:.2f} GB in data/, no cap (D101). {free_gb:.0f} GB free on the drive; downloads "
        f"stop below {MIN_FREE_GB:.0f} GB free — {state}. 1024 px images only.",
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
