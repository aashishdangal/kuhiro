"""Build a local HTML contact sheet of the own-photo set, for judging it by eye.

Deliberately a LOCAL file. These are personal photographs carrying the user's home
location and timestamps, so they are not uploaded anywhere: the page points at the
derivatives already on disk and opens straight from the filesystem.

    python -m src.ingest.contact_sheet            # writes temp/contact_sheet.html
    open temp/contact_sheet.html

Photos are ordered by sun elevation, lowest first, so the exclusion boundary is a
line you can see rather than a number you have to trust.
"""

from __future__ import annotations

import argparse
import csv
import html
from pathlib import Path

SIDECAR = Path("data/interim/own_photo_meta.csv")
OUTPUT = Path("temp/contact_sheet.html")

CSS = """
:root { color-scheme: dark; }
* { box-sizing: border-box; }
body { margin: 0; padding: 2.5rem clamp(1rem, 4vw, 3rem);
       background: #0d1117; color: #e6edf3;
       font: 15px/1.6 ui-sans-serif, -apple-system, "Segoe UI", system-ui, sans-serif; }
h1 { font-size: 1.6rem; margin: 0 0 .4rem; letter-spacing: -.02em; }
.lede { color: #9aa7b4; max-width: 62ch; margin: 0 0 1.5rem; }
.legend { display: flex; gap: 1.25rem; flex-wrap: wrap; margin-bottom: 2rem;
          padding: .9rem 1.1rem; background: #161b22; border: 1px solid #272e38;
          border-radius: 10px; font-size: .86rem; }
.legend b { font-weight: 600; }
.swatch { display: inline-block; width: .7rem; height: .7rem; border-radius: 2px;
          margin-right: .4rem; vertical-align: baseline; }
.grid { display: grid; gap: 1.5rem;
        grid-template-columns: repeat(auto-fill, minmax(330px, 1fr)); }
figure { margin: 0; background: #161b22; border: 1px solid #272e38;
         border-radius: 12px; overflow: hidden; }
figure.excluded { border-color: #6b3b2e; }
figure.twilight { border-color: #7a5a1f; }
img { display: block; width: 100%; aspect-ratio: 4 / 3; object-fit: cover;
      background: #000; }
figcaption { padding: .85rem 1rem 1rem; }
.row { display: flex; justify-content: space-between; align-items: baseline;
       gap: .75rem; }
.elev { font-variant-numeric: tabular-nums; font-weight: 650; font-size: 1.05rem; }
.ok   { color: #5fcf80; } .near { color: #e3b341; } .bad { color: #f0795a; }
.name { font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: .76rem; color: #8b98a5; word-break: break-all; }
dl { display: grid; grid-template-columns: auto 1fr; gap: .15rem .7rem;
     margin: .7rem 0 0; font-size: .82rem; }
dt { color: #8b98a5; } dd { margin: 0; }
.tag { display: inline-block; padding: .1rem .45rem; border-radius: 4px;
       font-size: .72rem; font-weight: 600; letter-spacing: .02em; }
.tag.keep { background: #16351f; color: #5fcf80; }
.tag.drop { background: #3a1d16; color: #f0795a; }
.tag.dusk { background: #3a2e12; color: #e3b341; }
footer { margin-top: 2.5rem; color: #8b98a5; font-size: .84rem; max-width: 70ch; }
"""


#: How each stratum is drawn. Keys are src.solar.sun_stratum's return values, so the
#: page follows the adopted rule (D37) rather than restating a threshold of its own.
BANDS = {
    "daylight": ("", "keep", "daylight", "ok"),
    "low_sun": ("twilight", "dusk", "low sun", "near"),
    "twilight": ("excluded", "drop", "twilight", "bad"),
}


def band(stratum: str) -> tuple[str, str, str, str]:
    """(figure class, tag class, tag text, elevation colour) for one stratum."""
    return BANDS.get(stratum, ("", "keep", stratum or "unknown", "ok"))


def build(sidecar: Path, output: Path) -> int:
    rows = list(csv.DictReader(sidecar.open(encoding="utf-8")))
    rows.sort(key=lambda r: float(r["solar_elevation_deg"] or 0))
    repo = output.resolve().parent

    counts = {"daylight": 0, "low sun": 0, "twilight": 0}
    cards = []
    for row in rows:
        elevation = float(row["solar_elevation_deg"] or 0)
        figure_class, tag_class, tag_text, elev_class = band(row["sun_stratum"])
        counts[tag_text] += 1
        # Relative path so the page works wherever the repo sits.
        import os
        src = os.path.relpath(Path(row["stored_path"]).resolve(), repo)

        def cell(label: str, value: str) -> str:
            return f"<dt>{html.escape(label)}</dt><dd>{html.escape(value or '-')}</dd>"

        cards.append(f"""
      <figure class="{figure_class}">
        <img src="{html.escape(src)}" loading="lazy"
             alt="{html.escape(row['original_filename'])}">
        <figcaption>
          <div class="row">
            <span class="elev {elev_class}">{elevation:.2f}&deg;</span>
            <span class="tag {tag_class}">{tag_text}</span>
          </div>
          <div class="name">{html.escape(row['original_filename'])}</div>
          <dl>
            {cell("taken", row["taken_at_utc"].replace("T", " ").rstrip("Z") + " UTC")}
            {cell("session", row["session_id"])}
            {cell("visibility", row["visibility_level"])}
            {cell("sky", row["sky_condition"])}
            {cell("farthest", row["farthest_landmark"])}
            {cell("sun az", (row["solar_azimuth_deg"] or "") and row["solar_azimuth_deg"] + "°")}
            {cell("compass", (row["compass_heading_deg"] or "") and row["compass_heading_deg"] + "°")}
            {cell("notes", row["session_notes"])}
          </dl>
        </figcaption>
      </figure>""")

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Own photos &mdash; contact sheet</title>
<style>{CSS}</style>
</head>
<body>
<h1>Own photos: {len(rows)} frames, ordered by sun elevation</h1>
<p class="lede">Lowest sun first. All three strata are kept (log.md D37); the bands
say how each is reported, not whether it survives. Nothing here is discarded.</p>
<div class="legend">
  <span><span class="swatch" style="background:#5fcf80"></span>
        <b>{counts['daylight']}</b> daylight &mdash; sun at or above 5&deg;, the headline set</span>
  <span><span class="swatch" style="background:#e3b341"></span>
        <b>{counts['low sun']}</b> low sun &mdash; 0&deg; to 5&deg;, included and reported separately</span>
  <span><span class="swatch" style="background:#f0795a"></span>
        <b>{counts['twilight']}</b> twilight &mdash; sun below the horizon, kept and flagged</span>
</div>
<div class="grid">{"".join(cards)}
</div>
<footer>
Local file: the images stay on this machine and are not uploaded. Mapillary keeps the
plan's single 5&deg; cutoff (&sect;7.1.1), where low sun means windscreen glare and
auto-exposure chaos in dashcam footage. Our own rooftop frames are stratified instead:
below 5&deg; the risk is confounding, not unusability, so those photos are reported
apart rather than discarded.
</footer>
</body>
</html>
"""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf-8")
    print(f"wrote {output}  ({len(rows)} photos: "
          + ", ".join(f"{v} {k}" for k, v in counts.items()) + ")")
    print(f"open {output}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sidecar", type=Path, default=SIDECAR)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if not args.sidecar.exists():
        print(f"no side-car table at {args.sidecar}; run src.ingest.add_photos first")
        return 2
    return build(args.sidecar, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
