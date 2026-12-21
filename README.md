# Sky AQI (`kuhiro`)

**Can an ordinary ground-level photo estimate PM2.5 in Nepal?**

An independent research project at Kathmandu University. The question is narrow on
purpose: not "can a satellite or a sensor network measure air quality", but whether the
kind of photo anyone already has on their phone carries enough information about haze to
estimate the PM2.5 concentration at the moment it was taken — in a valley where winter
inversions, humidity and fog all make clean air look dirty.

## The result so far: a small, consistent gain over weather alone

Measured over **835 independent label groups** (a dashcam sequence in one clock hour is one
observation, however many frames it has), with month-block cross-validation split by day and
by label group. Out-of-fold MAE on the official fold layout:

| Model | MAE (µg/m³) | RMSE | R² | Spearman ρ |
|---|---|---|---|---|
| month × hour mean (calendar only) | 20.45 | 33.82 | 0.141 | 0.61 |
| **weather-only XGBoost** (the bar to beat) | **16.00** | 25.37 | 0.517 | 0.77 |
| hand-crafted haze features + time (photo, no weather) | 17.95 | 30.16 | 0.317 | 0.71 |
| haze features + weather | 16.22 | 26.69 | 0.466 | 0.77 |
| fine-tuned ResNet-50, photo + weather (mean of 3 seeds) | 15.89 | 27.30 | 0.441 | 0.78 |
| **50/50 average of weather XGBoost and the CNN** | **15.00** | | | |

- **The photo carries real PM2.5 information**: haze features alone beat the calendar by
  2.5 µg/m³ (95% day-bootstrap interval excludes zero).
- **On its own it does not beat weather.** The CNN ties weather-only XGBoost
  (+0.10 [−1.69, +1.71]).
- **Averaged with the weather model, it does.** The 50/50 ensemble is better than weather
  alone by about **1.1 µg/m³** on all four fold layouts tested, with every interval
  excluding zero (e.g. +1.00 [0.14, 1.82] on the official layout). Weather-only ensembles
  (seed bags, XGBoost + random forest) gain about 0.2, so the gain comes from the photo,
  not from averaging. In category terms: exact category 55% → 60%, within one category 94% → 96%.

Why fold layouts matter here: re-dealing the same months into different folds moves a
photo-vs-weather difference by about 0.45 µg/m³ (sd over 20 layouts), as much as most
effects in this field. Any single-layout result under ~1 µg/m³ is reported as not established.

### What did not help (all tested over 20 fold layouts)

- **Satellite fire detections** (NASA FIRMS VIIRS): a small gain for the weather model in
  spring, none on top of the photo ensemble.
- **A reanalysis inversion index** (ridge minus valley temperature): no signal. The ERA5 grid
  has the valley floor *higher* than two of its ridges; it cannot see a lid a few hundred
  metres deep.
- **Fixes for the high-PM underestimate** (sample weights, calibration, other targets): each
  catches a few more Unhealthy days only by adding false alarms. Days above 100 µg/m³ are
  still underestimated by ~50 — the inputs do not separate bad days from ordinary ones.
- **Better labels**: correcting low-cost sensors to official monitors, or blending all
  stations within 5 km, changes MAE on official-labelled groups by −0.2 to +0.4 once a
  shift in the label level is accounted for.

### What limits it

- **The labels.** Stations a kilometre apart disagree by 7.5–10.7 µg/m³, and low-cost sensors
  read about **1.4×** the official monitors near them (with no general humidity effect).
  The official monitors themselves disagree with one another.
- **The photos are mostly dashcam footage shot through a windscreen.** Mapillary is the only
  source with enough coverage, and glass changes exactly the thing being measured. The
  glass-free subset is reported separately: the ensemble gain has the same size there, but
  the intervals are wider.
- **The real test is still being collected.** Our own handheld iPhone photos from
  December 2026 onward are held out as the phone-native test set and are not used for
  any result above.

## What is actually in here

```
src/ingest/    fetch Mapillary metadata, download frames, add own photos, build the manifest
src/label/     stations, PM2.5 readings, weather, fires, and the matcher that labels a photo
src/features/  hand-crafted haze features (dark channel, contrast, sky statistics), fire features
src/models/    baselines, splits, CNN fine-tuning, fold-layout repeats, ensembles, evaluation
src/report/    generated summaries (dataset overview, own-photo labels)
configs/       every run is reproducible from a YAML config plus a git commit
experiments/   one folder per run: config, metrics.json, out-of-fold predictions, notes
tests/         530 tests
paper/         the draft
docs/          the data-collection plan and generated overviews of the dataset
```

`data/` is **not** in this repository and never will be. It holds photographs of public
streets, and Mapillary's automatic face and plate blurring is imperfect; redistributing
the images would be redistributing the faces. The code publishes image **ids** and the
scripts that fetch them instead.

## Where the data comes from

| | |
|---|---|
| Photos | [Mapillary](https://www.mapillary.com) street-level imagery (CC-BY-SA), 2017–present, within 5 km of an air-quality station; a small set of our own handheld iPhone photos; a few hand-reviewed Wikimedia Commons and news photos |
| PM2.5 | [OpenAQ](https://openaq.org) hourly means (US Embassy AirNow monitors and AirGradient low-cost sensors), Nepal DoENV hourly and daily data, and the aqicn feed as a cross-check. Every station is tagged `official` or `lowcost`, and every label records which station, how far away, how large the time gap was, and every other reading that was considered |
| Weather | [Open-Meteo](https://open-meteo.com) ERA5 reanalysis — a model estimate on a ~11 km grid, not a measurement at the camera |
| Fires | [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov) VIIRS active-fire detections (tested, not used in the final model) |

Boundary-layer height, the variable that would most directly capture the winter
inversion, is **not** available for these years from Open-Meteo, and the reanalysis grid
is too coarse to resolve the valley anyway. Observed temperatures at two heights
(valley floor and a ridge station) are the route being pursued. The gap is named in the
paper rather than papered over.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # macOS also needs: brew install libomp
python -m pytest -q
```

The collection pipeline needs free API keys in the environment (see `.env.example`):

```bash
python -m src.label.fetch_aq         --config configs/collect_nepal.yaml   # full station history (~1 h)
python -m src.label.update_aq        --config configs/collect_nepal.yaml   # top-up since the last run
python -m src.ingest.fetch_mapillary --config configs/collect_nepal.yaml
python -m src.ingest.coverage        --config configs/collect_nepal.yaml
python -m src.label.match_all        --config configs/label_all.yaml       # label every photo
python -m src.label.fetch_weather    --config configs/weather.yaml
python -m src.label.match_weather    --config configs/weather.yaml
```

Order matters: the Mapillary search is driven by the station table, because it only looks
within 5 km of a station.

## Scope, stated plainly

- **Kathmandu Valley.** Outside it there are 15 sub-daily label groups for the whole rest
  of Nepal against the valley's 454. Leave-one-city-out is not a test this dataset can
  support yet, and any sentence reporting it has to state n.
- **Estimation, not forecasting.** The model estimates PM2.5 at the time the photo was
  taken. Predicting tomorrow's air is a different problem and out of scope.
- **Nothing here is an official AQI.** PM2.5 in µg/m³ is the target; the AQI sub-index is
  derived from it, and which breakpoint table Nepal officially uses is still unconfirmed.
- Results are reported next to the baselines, per label-quality tier (never pooled), and
  broken down by season, humidity, mount (windscreen vs glass-free) and distance to station.
  A model that does not beat "month × hour" and weather-only is not reported as a result.

## Status

Active and pre-publication. The current headline is modest: a photo helps only in
combination with weather, by about 1 µg/m³, and bad-air days remain underestimated.
Issues and corrections are welcome — especially from anyone working on air quality in
Nepal who can point at a station record, a method document, or a mistake in how a label
was built.
