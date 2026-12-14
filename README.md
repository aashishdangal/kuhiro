# Sky AQI (`kuhiro`)

**Can an ordinary ground-level photo estimate PM2.5 in Nepal?**

An independent research project at Kathmandu University. The question is narrow on
purpose: not "can a satellite or a sensor network measure air quality", but whether the
kind of photo anyone already has on their phone carries enough information about haze to
estimate the PM2.5 concentration at the moment it was taken — in a valley where winter
inversions, humidity and fog all make clean air look dirty.

## The result so far: mostly no

Measured over **544 independent label groups** with month-block cross-validation, split
by day and by label group so that frames minutes apart never straddle the boundary:

| Model | MAE (µg/m³) | RMSE | R² | Spearman ρ |
|---|---|---|---|---|
| month × hour mean (calendar only) | 20.61 | 33.17 | 0.215 | 0.60 |
| **weather-only XGBoost** | **16.65** | 27.18 | 0.473 | 0.76 |
| hand-crafted haze features + time (photo, no weather) | 18.71 | 29.45 | 0.381 | 0.68 |
| haze features + weather | 16.22 | 26.77 | 0.488 | 0.77 |
| fine-tuned ResNet-50 + weather (mean of 3 seeds) | 17.14 | 29.66 | 0.372 | 0.79 |

**No photo model beats weather alone.** Adding the photo to the weather model improves
MAE by 0.43 µg/m³ with a 95% day-bootstrap interval of [−0.70, +1.87] — it does not
exclude zero. Pretraining on PM25Vision, adding a Dhaka set, and fine-tuning a CNN end to
end all failed to change that.

Two things make this a floor rather than a verdict on the idea:

- **About half the error is in the labels.** Two reference stations a kilometre apart
  disagree by 7.5–10.7 µg/m³, so a model trained against them cannot do much better than
  that no matter how good the photo is.
- **The photos are mostly dashcam footage shot through a windscreen.** Mapillary is the
  only source with enough coverage, and glass changes exactly the thing being measured.
  The glass-free subset is reported separately for this reason.

## What is actually in here

```
src/ingest/    fetch Mapillary metadata, download frames, build the manifest
src/label/     stations, PM2.5 readings, weather, and the matcher that labels a photo
src/features/  hand-crafted haze features (dark channel, contrast, sky statistics)
src/models/    baselines, splits, CNN fine-tuning, evaluation
src/report/    generated summaries
configs/       every run is reproducible from a YAML config plus a git commit
experiments/   one folder per run: config, metrics.json, out-of-fold predictions
tests/         457 tests
paper/         the draft
docs/          the data-collection plan and a generated overview of the dataset
```

`data/` is **not** in this repository and never will be. It holds photographs of public
streets, and Mapillary's automatic face and plate blurring is imperfect; redistributing
the images would be redistributing the faces. The code publishes image **ids** and the
scripts that fetch them instead.

## Where the data comes from

| | |
|---|---|
| Photos | [Mapillary](https://www.mapillary.com) street-level imagery (CC-BY-SA), 2017–present, within 5 km of an air-quality station; plus a small set of our own handheld iPhone photos |
| PM2.5 | [OpenAQ](https://openaq.org) hourly means, Nepal DoENV published data, and low-cost sensors. Every station is tagged `official` or `lowcost`, and every label records which station, how far away, and how large the time gap was |
| Weather | [Open-Meteo](https://open-meteo.com) ERA5 reanalysis — a model estimate on a ~11 km grid, not a measurement at the camera |

Boundary-layer height, the variable that would most directly capture the winter
inversion, is **not** available for these years from Open-Meteo and is currently stood in
for by surrogates. That gap is open, and it is named in the paper rather than papered over.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # macOS also needs: brew install libomp
python -m pytest -q
```

The collection pipeline needs two free API keys in `.env` (see `.env.example`):

```bash
python -m src.label.fetch_aq         --config configs/collect_nepal.yaml
python -m src.ingest.fetch_mapillary --config configs/collect_nepal.yaml
python -m src.ingest.coverage        --config configs/collect_nepal.yaml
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
- Results are reported next to the baselines, broken down by city, season, humidity,
  mount (windscreen vs glass-free), distance to station and label quality. A model that
  does not beat "month × hour" and weather-only is not reported as a result.

## Status

Active, pre-publication, and the negative result above is the current headline. Issues
and corrections are welcome — especially from anyone working on air quality in Nepal who
can point at a station record, a method document, or a mistake in how a label was built.
