> **Status:** adopted as the project's data-collection plan on 2026-12-08 (`log.md` D22).
> It supersedes D3 (which rejected Mapillary) and D15 (the Raspberry Pi rig).
> Four points were reconciled with this repo's hard rules when it was adopted, and the
> reconciliation wins where the two disagree: the **split** holds out a contiguous month
> as well as hashing dates (D22), the **AQI method** must be checked against Nepal's
> official one before falling back to US EPA (D18), **satellite AOD** is deferred rather
> than deleted, and **privacy** rules for street-level imagery were added (D22).
> §7 was settled with the user and is not changed here.

# Data Collection Plan: Mapillary + Station PM2.5 (All of Nepal)

This file covers how the dataset gets collected. Follow these decisions unless the user says otherwise, and ask before changing them. **§7 (inclusion and labelling rules) was settled in discussion with the user. Do not change it on your own.**

## 1. Overview of sources

| Source | Role |
|---|---|
| **Mapillary** street-level photos + nearest-station PM2.5, **across Nepal** | **Main training data**, if coverage is sufficient (see §6) |
| Foreign public datasets (PM25Vision, TRAQID) | Pretraining |
| OpenAQ + manual station CSVs | PM2.5 labels |
| Open-Meteo archive | Hourly weather, fetched for each station location |
| **Future:** fixed webcams in Nepal + weather-station cameras (§11) | Fixed-scene data: one place, many moments. Collected separately from Mapillary |

Collection covers **all of Nepal**, but **only around air-quality stations** (see §4). The Kathmandu Valley stays the main focus and must be reportable as its own subset.

## 2. Config defaults

- Nepal bounding box (only for finding stations): about `80.0, 26.3, 88.3, 30.5` (min_lon, min_lat, max_lon, max_lat)
- Kathmandu Valley bounding box (for the subset tag): `85.20, 27.60, 85.45, 27.80`
- Date range: 2017-01-01 to present
- Search radius around each station / max photo-to-station distance: **5 km**
- Minimum sun elevation: 5°
- Thinning: keep one photo per **~25 m** along a sequence, with at most **30 photos per (sequence, hour)** group
- Store tokens in environment variables and never commit them: `MAPILLARY_TOKEN`, `OPENAQ_API_KEY`
- Python with requests, pandas and numpy. Keep dependencies light.

## 3. Air-quality labels (fetch_aq)

- **OpenAQ v3** (header `X-API-Key`):
  - Call `/v3/locations` with the Nepal bbox (or `countries_id` for Nepal) and the pm25 filter, and collect the PM2.5 sensors.
  - Call `/v3/sensors/{id}/hours` with `datetime_from` and `datetime_to` to get hourly means. Results are paginated, so loop over pages.
  - The rate limit is roughly 60 requests per minute. Add pauses, and retry on 429 errors.
- **Manual CSVs** go in `data/raw/extra_aq/*.csv`, with columns `station_id, lat, lon, hour_utc, pm25`, plus `station_type` if known. Use these for DoEnv (pollution.gov.np) or US Embassy Kathmandu data downloaded by hand.
- **Station type:** tag every station as `official` (government, embassy or reference-grade monitors) or `lowcost` (sensor.community, PurpleAir-type, AirNet and similar). Decide from the OpenAQ provider and instrument metadata. If it's unclear, mark it `lowcost` and list those stations for the user to review.
- **Station metadata:** `station_id, name, lat, lon, station_type, city, region` (region = `valley` / `hills` / `terai`).
- Cleaning:
  - Round timestamps down to the hour in UTC.
  - Drop PM2.5 values below 0 or above 1000.
  - Keep one value per station-hour (average if a station has several sensors).
- Output: `data/aq_hourly.csv` and `data/stations.csv`.
- Expect stations outside Kathmandu to have **gaps and shorter histories**. Report hours of data per station.

## 4. Mapillary metadata (fetch_mapillary)

Fetch metadata only. Do not download any images in this step.

- **Search around stations, not the whole country.** For each station, take a 5 km square around it and **merge overlapping squares** so no area is queried twice. Then cover each merged area with a grid of about 0.02° cells.
- Endpoint: `https://graph.mapillary.com/images`, with auth header `Authorization: OAuth <token>`.
- Fields: `id, captured_at, computed_geometry, geometry, sequence, is_pano, computed_compass_angle, make, model, width, height`.
- Parameters: a bbox, `start_captured_at` / `end_captured_at`, and `limit=2000`.
- **The API caps the number of results per bbox.** When a cell returns the full limit, **split it into 4 and query each part again** (quadtree), down to about 150 m. Log a warning if a cell is still at the limit at that size.
- **Make it resumable.** Write each finished cell's results to `data/raw/mapillary_cells.jsonl`, and skip those cells on the next run.
- `captured_at` is in **UTC milliseconds**. Use `computed_geometry`, and fall back to `geometry` if it's missing.
- Output: `data/mapillary_meta.csv`.

## 5. Weather (fetch_weather)

- Open-Meteo archive API (`archive-api.open-meteo.com/v1/archive`), no key needed.
- Fetch hourly data **for each station's location** with `timezone=GMT`. Stations close together (within about 3 km) can share one point.
- Variables: temperature, relative humidity, dew point, precipitation, cloud cover, wind speed and direction, pressure. **Humidity is essential** because it separates fog from smog.
- Request one year at a time per point. Join weather to each photo using the weather point of its nearest station.
- Output: `data/weather_hourly.csv` (`point_id, hour_utc, ...`).

## 6. Building the dataset (build_dataset)

1. **Apply the inclusion rules in §7.1** (hard exclusions), then thinning (§7.2).
2. **Match each photo to stations and assign labels following §7.4–7.5.**
3. **Merge the weather** for that hour.
4. **Add the tags in §7.3.** The depth, sky and mount tags are added after download (§8).
5. **Splits:**
   - **Date split:** by local calendar date (Asia/Kathmandu, UTC+5:45), 70/15/15, using a deterministic hash of the date. **Never split randomly by photo.**
   - **Leave-one-city-out:** add a `city` column so any city can be held out as a test set for generalisation experiments.
6. Add `label_group = sequence + "_" + hour_utc`. **This is the real sample size.**
7. Write `data/dataset.csv` and `data/coverage_report.txt`.

### Coverage report: run this BEFORE downloading any images
The report should show:
- photo counts after each filter step, and after thinning
- the number of **independent (sequence, hour) labels**, distinct days and sequences, **in total and per city and region**, with the Kathmandu Valley shown separately
- labels per month and per year, to check season balance
- labels per tier (§7.5)
- the station-distance distribution: median, 90th percentile, and how many photos are within 2 km
- the PM2.5 range per region: minimum, median and maximum
- a list of sequences that still need mount tagging (§7.3)

### Deciding the data strategy from the report
Count independent labels, not photos.
- **Over ~1,000, spread across seasons:** train mostly on Mapillary.
- **~300–1,000:** pretrain on foreign data, then fine-tune on Mapillary.
- **Under ~300:** use Mapillary mainly as a test set for models trained on foreign data, and discuss with the user how to get more Nepali data.

Also check that winter (high PM) and monsoon (low PM) are both covered, that clean and very bad days are both present, and which cities have too little data to use. A single mapping drive in one month is not enough. **Share the report with the user before going further.**

## 7. Inclusion and labelling rules (agreed with the user)

### 7.1 Hard exclusions: drop the photo
1. **Night or twilight:** sun elevation below 5° (NOAA formula, from UTC time and lat/lon).
2. **360° panoramas**, for now.
3. **No usable label:** no station with data for that hour within 5 km.
4. **Broken image:** corrupt, mostly black or white, or very blurry (checked after download).
5. **Rain behind glass:** the sequence is tagged `mount = windscreen` and precipitation > 0 at that hour. Water drops on the glass make the photo useless. Rain photos from outside-mounted cameras are **kept**.

Galli and other short-sightline photos are **not** excluded.

### 7.2 Thinning within a sequence
Dashcam drives capture a frame every 2–3 m, which gives hundreds of near-identical photos with the same label.
- Walk each sequence in capture order and keep a photo only if it is **at least ~25 m** from the last kept photo (haversine distance).
- Then cap each `label_group` (sequence + hour) at **30 photos**, chosen evenly across the group.
- Thin **before** downloading.

### 7.3 Tags: keep the photo, record these
| Tag | How | Values |
|---|---|---|
| `depth_bin` (+ `max_sightline_m`) | monocular depth model, after download | `galli` <30 m, `street` 30–200 m, `open` 200 m–1 km, `skyline` >1 km |
| `sky_fraction` | segmentation model, after download | 0–1 |
| `mount` | **tagged by hand, once per sequence**: look at one frame | `windscreen` / `outside` (roof or helmet) / `handheld` / `unknown` |
| `glass_condition` | **by hand, once per sequence**, only if windscreen | `clean` / `dirty` / `glare_heavy` |
| `dashboard_visible` | by hand, once per sequence | yes / no |
| `rain` | precipitation > 0 at that hour | bool |
| `likely_fog` | relative humidity ≥ 95% | bool |
| `obstructed` | a vehicle or wall fills most of the frame (detection or segmentation) | bool |
| `camera` | Mapillary make/model | text |
| `season` | local month: Dec–Feb winter, Mar–May pre-monsoon, Jun–Sep monsoon, Oct–Nov post-monsoon | text |
| `city`, `region`, `in_kathmandu_valley` | from the nearest station / bbox | text / bool |

**The mount tagging tool:** build a small script or local web page that shows one frame per untagged sequence, with keyboard shortcuts for each value, and saves to `data/sequence_tags.csv` (`sequence, mount, glass_condition, dashboard_visible`). Tagging is per sequence because a windscreen stays the same for a whole drive.

**Dashboard crop:** for sequences with `dashboard_visible = yes`, crop the image to roughly the top 70% before feature extraction and training, so dashboard reflections are removed. Keep the original file, and apply the crop as a preprocessing step.

### 7.4 Air-quality label
- **The main label is the nearest station's PM2.5** for that hour:
  - Use the nearest **official** station within 5 km if one has data.
  - Otherwise use the nearest **low-cost** sensor within 5 km, and give it tier L (§7.5).
- **Amendment, agreed with the user 2026-12-09 (log.md D51).** "Nearest" means nearest
  *eligible* station: a monitor sited to measure a specific emission source is excluded by
  `excluded_stations` in `configs/label_station.yaml`, before distance is considered. A
  brick-kiln monitor was otherwise going to label 7 of our 18 handheld photos with a plume
  reading. This is the §7 rule that open question 3 warns about; **only hand-found sites are
  excluded so far, and nothing yet screens the Mapillary stations across Nepal.**
- **Also D51:** our own handheld photos are labelled from OpenAQ hourly means
  (`src/label/match_openaq.py`), not the aqicn station log, which is kept as a cross-check.
  The nearest eligible station to Imadol is 0.74 km away and reports native µg/m³, so no AQI
  inversion enters the label. Tiers A–C are unreachable there: no official station is within
  5 km and both AirNow monitors stopped before the photos were taken.
- Columns:
  - `pm25`: the main label (µg/m³)
  - `log_pm25` = ln(1 + pm25), used as the training target
  - `nearest_station`, `nearest_station_type`, `nearest_km`: the **distance to the station is stored as its own column**
  - `hour_gap`
  - `pm25_idw`, `n_stations`, `station_spread`: extra columns for analysis only. They are not the label.
  - `pm25_nearest_lowcost`, `lowcost_km`: the nearest low-cost reading, even when an official station supplied the label, for later comparison
- **AQI scale: US EPA.** `us_aqi` and `aqi_category` are computed from `pm25` using the current US EPA PM2.5 breakpoints: Good / Moderate / Unhealthy for Sensitive Groups / Unhealthy / Very Unhealthy / Hazardous. PM2.5 stays the real target. Categories are for classification experiments and reporting.

### 7.5 Label-quality tiers
| Tier | Source | Distance | Hour | Agreement |
|---|---|---|---|---|
| **A** | official | ≤ 2 km | exact | single station in range, or spread < 20% of the mean |
| **B** | official | ≤ 5 km | exact | any |
| **C** | official | ≤ 5 km | ±1 h | any |
| **L** | low-cost sensor only | ≤ 5 km | exact or ±1 h | any |

Store `label_tier`. Training may use all tiers. The paper reports results on tier A (and A+B) separately. Tier L labels read high in humid conditions; a humidity correction may be added later, but store raw values.

## 8. Downloading images (download_images)

- Download only photos that are still in `dataset.csv` after exclusions and thinning.
- **Thumbnail URLs expire.** For each image, request a fresh `thumb_1024_url` from `graph.mapillary.com/{id}` immediately before downloading it. **Only 1024px**; see §12.
- Save to `data/images/<sequence>/<image_id>.jpg`. Skip files that already exist, so the download can resume.
- Download several images in parallel (about 6 workers), retry on failures, and support `--limit`, `--split` and `--city` options.
- **After downloading:** run the broken-image check (§7.1.4), depth and sky features, the obstruction check, and the mount tagging tool (§7.3).

## 9. External datasets: cautions

- **PM25Vision** and **TRAQID** are fine for pretraining. Neither is US EPA-native in every case, so convert their labels to PM2.5 / US AQI as needed.
- **India–Nepal Air Pollution Image Dataset** (Kaggle): its 12,240 images contain only about 125 distinct photos, and the Nepal labels come from tomorrow.io forecasts, not a monitoring station. Deduplicate it before use, or skip it.

## 10. No rig: independent test data

**No camera rig is used in this project.** All Nepali data comes from Mapillary. Independent testing therefore relies on:
- **Held-out cities** (leave-one-city-out split): the strongest independent test.
- **Held-out dates** (date split).
- **Non-windscreen sequences** (`mount = outside` or `handheld`), used as the glass-free reference subset. Report how many there are. If there are very few, tell the user, because results on glass-free photos will then be weak.

## 11. Future data collection: fixed cameras

These are **later** additions, not part of the first Mapillary pipeline. They complement Mapillary: Mapillary gives many places at a few moments each, while a fixed camera gives one place at thousands of moments. Keep this data in its own subset (`source = webcam` / `station_camera`) so it can be reported separately or combined.

### 11.1 Live webcams in Nepal
**Candidate cameras** (confirm each is still online before building anything):
- **Webcam Nepal Live** (YouTube channel): about 21 streams across Nepal, mostly mountains and nature, at least one showing a town (Kagbeni).
- **Kathmandu Dharahara cam** (Skyline Webcams): a fixed city view near the Ratna Park station. **This is the top priority.**
- Others listed on Windy Webcams, EarthCam, WorldCam, webcamtaxi and tabi.cam (Pokhara, Ghandruk, Lukla, Jomsom and others).

**Permission comes first.** Do not start capturing a camera until the user has contacted its owner or operator and permission is recorded. Follow each site's terms of use. Webcam Nepal Live is run by one person, so contacting him directly may also give better or archived footage.

**Camera registry:** `data/webcams/cameras.csv` with columns `camera_id, name, url, lat, lon, view_direction, approx_view_distance_m, city, region, operator, permission_status, permission_date, notes`.

**Capture script:**
- Every **30 minutes, during daylight only** (sun elevation ≥ 5°), grab **one frame** from each camera with `permission_status = granted`. For YouTube streams use yt-dlp + ffmpeg. Save one still frame per capture, never the full video.
- Save to `data/webcams/<camera_id>/<YYYYMMDDTHHMMZ>.jpg`, using the **UTC capture time** taken from the machine clock at capture.
- Log every attempt in `data/webcams/capture_log.csv` (`camera_id, ts_utc, status, file`). Skip and log a camera if it's offline, and don't crash.
- It must run unattended for months: retries, backoff, and a daily summary of frames captured per camera.
- Detect bad frames: a frozen stream (same frame repeated), black or grey frames, "offline" placeholder images, and **camera moved or zoomed** (compare each frame with a per-camera reference image and flag large changes).

**Labels and tags:** use the same rules as Mapillary (§7.1 and §7.3–7.5), with nearest-station PM2.5 and the same tiers. Set `mount = fixed_webcam`. Usually no thinning is needed, since 30-minute spacing already gives distinct moments. Measure depth once per camera (the scene is fixed) and store it in the registry.

**Splits:** use the date split as for Mapillary, **plus hold out whole cameras** (leave-one-camera-out). Otherwise the model can memorise each scene.

**Timing:** winter is the high-PM season, so start capturing as soon as possible once permission is granted.

### 11.2 Weather-station and observatory cameras
Some research and weather stations in Nepal run automatic cameras. Their images are usually not public, so **these need a data request**:
- **Everest Base Camp automatic weather station:** an automatic camera takes photos twice a day alongside the weather data (described in an ICIMOD library record). The air there is very clean, so this is mainly useful as clean-air reference images and as an altitude contrast.
- **ICIMOD atmospheric observatories** and the Department of Environment stations: ask whether any site has a sky or visibility camera, and whether old images are archived. This could be part of the user's emails to professors and researchers.

**Requirements:** for each source, record the provider, licence or usage terms, the camera position and view direction, the capture schedule, and the timezone of the timestamps. Store everything under `data/station_cameras/<source>/`, and add it to the same registry format as §11.1 with `source = station_camera`. Labels: if the station measures PM2.5 at the same site, use that value directly (`label_source = co_located`); otherwise use the §7.4 rules.

**Getting these images depends on outside approval**, so treat this as optional. Nothing in the main pipeline should depend on it.

## 12. Storage rules (MacBook, max 20 GB)

The project runs on the user's **MacBook**, and the whole dataset must fit in **20 GB**. The chosen option is **1024px for everything, with Mapillary photos taking about 6–10 GB**.

### 12.1 Budget
| Part | Budget |
|---|---|
| Metadata, station data, weather, API caches | ~1 GB |
| Mapillary photos (1024px, after exclusions and thinning) | **~6–10 GB** |
| Webcam frames (§11, later) | ~5 GB |
| Per-photo features (depth, sky) | < 0.5 GB |
| Model checkpoints | ~2 GB |
| Spare | the rest, up to 20 GB |

### 12.2 Rules
1. **Download nothing until the coverage report has been reviewed** with the user (§6). Then download only photos that pass §7.1 and §7.2.
2. **Mapillary: `thumb_1024_url` only.** Never download `thumb_2048_url` or `thumb_original_url`. If higher resolution is needed later, re-download it by `image_id`.
3. **Webcams: save frames at most 1024px wide**, JPEG quality ~85. Resize at capture time and never keep the full-resolution frame.
4. **Drop failed images right away.** Delete files that fail the broken-image check (§7.1.4) and record them in a `rejected.csv` log. Don't keep them.
5. **Store features compactly.** Depth is stored as numbers per photo (`max_sightline_m`, `depth_bin`, and optionally percentiles) in the CSV, plus at most a 64×64 depth map as compressed `.npz`. **Never save full-size depth or segmentation maps.** The same applies to sky masks: keep `sky_fraction` only.
6. **Checkpoints: keep only `best` and `last`** for each experiment, never one per epoch. Delete checkpoints of abandoned experiments.
7. **~~Hard size limit~~ - removed 2026-12-21 (log.md D101).** The 16 GB warning and 18 GB stop were sized for a MacBook disk; the project now runs on a PC with ample space. There is no cap on `data/`. Download scripts still check before each batch, but only stop if the drive itself has **under 10 GB free**, to protect the machine. Rules 2-6 (1024 px only, compact features, few checkpoints) still apply: they keep the data tidy, not just small.
8. **Configurable data path:** set the data folder with an environment variable (`AQI_DATA_DIR`, default `./data`). If the user later moves the data to an external SSD or to the cloud, only that one setting changes.
9. **Keep raw caches small.** The Mapillary cell cache (JSONL) and the OpenAQ responses are kept, since they're small, but they're never duplicated. Don't save raw API JSON for every single image.
10. **Space report:** add `python storage_report.py`, which prints the size of each part (photos, webcams, features, checkpoints, caches) against the budget above.

Leave a few GB free on the Mac beyond the 20 GB. macOS slows down when the disk is nearly full.

**Webcam capture (§11)** needs a machine that's always on. The MacBook sleeps when closed, so plan to run capture somewhere else (e.g. a free cloud VM) when that stage starts. It still has to follow the 1024px rule and its share of the budget.

## 13. Licensing

Mapillary imagery is CC-BY-SA, so credit Mapillary in any released dataset or paper. Cite OpenAQ and the original station providers, and cite Open-Meteo. For webcams and station cameras, follow the terms each owner gave when granting permission, and **do not redistribute their images in a public dataset without explicit permission**.
