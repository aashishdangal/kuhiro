# Can the photo model be improved? Three diagnostics — 2026-12-19 (D100)

All three re-score the **existing** out-of-fold predictions of split v3 (official layout; CNNs
seed-averaged over 3 seeds); no model is retrained on a subset unless stated. Day-bootstrap
intervals, positive = the second model is better.

## 1. Label distance (is station distance hiding the photo signal?) — NO

Distance from the photo to the station that gave the label (`nearest_km` in
coverage_candidates for Mapillary; `station_distance_km` in labels.csv otherwise), group median;
known for 812 of 835 groups.

| subset | n | calendar | weather | CNN photo | haze+weather | calendar - CNN photo | weather - haze+weather |
|---|---:|---:|---:|---:|---:|---|---|
| all | 835 | 20.45 | 16.00 | 22.22 | 16.22 | -1.78 [-4.18, 0.77] | -0.22 [-1.58, 0.86] |
| <= 1 km | 139 | 22.86 | 16.96 | 23.23 | 18.98 | -0.37 [-4.89, 5.33] | -2.02 [-4.09, 0.25] |
| <= 2 km | 324 | 18.26 | 14.19 | 19.80 | 14.54 | -1.54 [-4.45, 1.59] | -0.35 [-1.86, 0.82] |
| tier A <= 2 km | 270 | 18.18 | 14.41 | 19.23 | 14.84 | -1.06 [-4.30, 2.62] | -0.43 [-2.15, 0.86] |

Close labels do not uncover a photo signal; weather stays ahead and the photo adds nothing.

## 2. View distance (do open views carry the signal?) — A HINT, NOT ESTABLISHED

Instrument: CLIP ViT-B/32 zero-shot `view_far` (0 = closed-in street, 1 = open vista),
`src/features/view_distance.py`, checked by eye on a 64-image sheet. Group median; closed < 0.2,
open >= 0.6. A monocular depth model (Depth Anything V2 Small, relative disparity) was tried first
and **failed the by-eye check** in two anchorings (foreground percentile; bottom-centre ground):
without a fixed scale, vistas scored near and dashboards made everything far.

| view | n | calendar | weather | CNN photo | haze only | CNN photo rho (calendar rho) | calendar - CNN photo |
|---|---:|---:|---:|---:|---:|---|---|
| closed | 332 | 17.39 | 15.19 | 21.01 | 20.75 | 0.28 (0.65) | -3.62 [-7.68, 0.87] |
| mixed | 212 | 22.88 | 18.20 | 25.02 | 27.57 | 0.40 (0.65) | -2.15 [-5.47, 1.70] |
| open | 291 | 22.17 | 15.31 | 21.57 | 26.07 | 0.48 (0.55) | **+0.60** [-2.45, 3.73] |

- The learned photo model improves steadily with view openness, as Koschmieder predicts: from 3.6
  worse than the calendar on closed streets to 0.6 better on open views. Trend open - closed
  **+4.22 [-0.92, 8.74]**: suggestive, not established. The hand-made haze features show no trend
  (-0.54 [-5.48, 3.47]).
- Photo + weather adds nothing to weather in any view bin (-0.48 to +0.60, all spanning zero).
- `view_far` as an extra XGBoost input: haze-only 24.34 -> 24.56, haze+weather 16.22 -> 16.13; no gain.

## 3. Same place, different days (does the photo track day-to-day change at a fixed scene?) — UNDECIDED

Pairs of label groups <= 100 m apart on different days, PM2.5 differing by a threshold; share of
pairs each model orders correctly, each location (connected cluster of pairs) weighted once,
bootstrap over locations.

| pairs | locations | calendar | weather | haze only | CNN photo | haze+weather | CNN photo+weather |
|---|---:|---:|---:|---:|---:|---:|---:|
| any season, dPM >= 10 | 48 | 0.69 | 0.67 | 0.54 | 0.61 | 0.69 | 0.68 |
| within 1 month of year, dPM >= 10 | 31 | 0.47 | 0.54 | 0.43 | 0.53 | 0.58 | 0.54 |
| within 1 month, dPM >= 25 | 14 | 0.67 | 0.70 | 0.59 | 0.65 | 0.70 | 0.70 |
| within 1 month, dPM >= 40 | 9 | 0.60 | 0.65 | 0.56 | 0.55 | 0.65 | 0.70 |

Intervals are about +/-0.2 everywhere. Within a season at one place, **no model, weather
included, orders days clearly better than chance**, and the photo is not better than the others.
Mapillary revisits too few places on enough days to test this properly: the design needs one
scene on many days (own photos from a fixed viewpoint, or the plan's section 11 fixed cameras).

## Overall

None of the three levers turns the photo into a useful estimator on this data. The one physical
signal that does show is the right one, a photo of an open view carries more PM2.5 information
than a closed street, but it is not significant and it still does not beat reanalysis weather.
The data that could test it properly does not exist yet: many days at one open scene.
