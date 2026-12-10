# Sky AQI — the dataset at a glance

> Generated `2026-12-10 16:05Z` at commit `9370402` · refresh with `python -m src.report.overview`

**This page is generated. Do not edit it — edit the data or the generator.** It shows counts and distributions only, never rows. Every number is derived from `data/manifest.csv`, `data/processed/labels.csv`, `data/processed/weather.csv` and `data/processed/station_validation.csv`.

---

## 1. Where the project stands

| | count | note |
|---|---:|---|
| Photos held (own, handheld) | **127** | the only phone-native data, and the only direct answer to the paper's question |
| Mapillary photos **catalogued** | **230,074** | metadata only - **no images downloaded yet**, on purpose |
| Photos with a PM2.5 label | **109** | of 127 considered |
| Independent label groups | **79** | `sequence` + hour. **This is the real sample size**, not the photo count |
| ... of those, sub-daily tiers (A-L) | **32** | the rest are daily means (tier W) and must never be pooled with them |
| Photos with weather | **120** | ERA5 reanalysis, nearest hour |
| Stations validated | **92** | 73 pass |
| Storage used | **397 MB** | of 18432 MB ceiling (2.2%) |

> **Read the groups column, not the photos column.** Thirty frames from one drive-hour are one observation, and a whole dashcam sequence shares a single label.

---

## 2. Photos: what we have and what we only have a catalogue of

| source | role | photos held | images on disk? |
|---|---|---:|---|
| iPhone handheld (`iphone`) | **phone-native TEST subset** | 127 | yes |
| Mapillary | **main training set** | 230,074 catalogued | **no** - blocked on the coverage report by design |
| pm25vision / traqid / india_nepal | pretraining only, never a reported test set | not fetched | no |
| Fixed webcams | would re-enable forecasting | none | permission first, before a single frame |

Framing of the photos we hold: **123 skyline**, **4 street**. Four were corrected from `skyline` to `street` only by looking at a contact sheet - no EXIF field would have caught it.

---

## 3. Labels — collected, by quality tier

| tier | what it means | photos | groups | |
|---|---|---:|---:|---|
| **A** | official station within 2 km | 1 | 1 | `█···················` |
| B | official within 5 km | 0 | 0 | *never reached* |
| C | official within 5 km, wider time gap | 0 | 0 | *never reached* |
| **L** | low-cost station, sub-daily | 44 | 31 | `██████████████······` |
| **W** | DAILY mean only - a separate, weaker tier | 64 | 47 | `████████████████████` |
| **unlabelled** | no source had a reading near this place and time | 18 | 12 | `██████··············` |

> **A / L / W are not interchangeable.** W is a *daily mean* standing in for one hour: ~15.2 µg/m³ of error, and mostly systematic, not random. An MAE averaged over tier A and tier W is meaningless (D53).

---

## 4. Labels — where each one came from

**Which source won the label**

| source | labels | |
|---|---:|---|
| `doenv_daily` | 64 | `██████████████████████` |
| `openaq_hourly` | 45 | `███████████████·······` |

**How far away the station was** (a covariate, not a filter - D53)

| distance | labels | |
|---|---:|---|
| <=1km | 14 | `████··················` |
| 1-2km | 81 | `██████████████████████` |
| 3-5km | 14 | `████··················` |

**Time resolution of the reading**

| resolution | labels | |
|---|---:|---|
| daily | 64 | `██████████████████████` |
| hourly | 45 | `███████████████·······` |

---

## 5. Is the air in these photos interesting? (the clear-day check)

min **1.9** · median **28.2** · max **115.0** µg/m³

| PM2.5 AQI band | photos | |
|---|---:|---|
| Good | 18 | `█████████···············` |
| Moderate | 48 | `████████████████████████` |
| Unhealthy for Sensitive Groups | 17 | `████████················` |
| Unhealthy | 26 | `█████████████···········` |
| Very Unhealthy | 0 | `························` |
| Hazardous | 0 | `························` |

**43 of 109 labels sit at Unhealthy-for-Sensitive-Groups or worse.** That is the answer to the clear-day-bias objection (D3) *for this subset*: these photos are not all fine weather. It says nothing about the Mapillary set, which is where the bias was feared.

---

## 6. When the photos were taken

**By year**

| year | photos | |
|---|---:|---|
| 2022 | 2 | `█·····················` |
| 2023 | 13 | `█████·················` |
| 2024 | 62 | `██████████████████████` |
| 2025 | 25 | `█████████·············` |
| 2026 | 25 | `█████████·············` |

**By month** (all years pooled)

| month | photos | |
|---|---:|---|
| Jan | 7 | `██████················` |
| Feb | 6 | `█████·················` |
| Mar | 11 | `██████████············` |
| Apr | 1 | `█·····················` |
| May | 9 | `████████··············` |
| Jun | 7 | `██████················` |
| Jul | 11 | `██████████············` |
| Aug | 10 | `█████████·············` |
| Sep | 15 | `█████████████·········` |
| Oct | 15 | `█████████████·········` |
| Nov | 10 | `█████████·············` |
| Dec | 25 | `██████████████████████` |

**By season and tier** - the table that matters, because tiers must never be pooled

| season | A | L | W (daily) | unlabelled | total |
|---|---:|---:|---:|---:|---:|
| winter (DJF) | 0 | 13 | 23 | 2 | **38** |
| pre-monsoon (MAM) | 1 | 4 | 13 | 3 | **21** |
| monsoon (JJAS) | 0 | 11 | 26 | 6 | **43** |
| post-monsoon (ON) | 0 | 16 | 2 | 7 | **25** |

---

## 7. Weather coverage

| dataset | photos | with weather | max time gap | mean distance to grid point |
|---|---:|---:|---:|---:|
| `mapillary` | 230,071 | **230,071** | 30 min | 5.57 km |
| `own` | 127 | **120** | 30 min | 2.12 km |

Not covered:

- 2 × nearest cached hour is 12.2 h away
- 2 × nearest cached hour is 27.7 h away
- 2 × nearest cached hour is 34.0 h away
- 1 × nearest cached hour is 10.2 h away

> **Reanalysis, not measurement.** ERA5/ERA5-Land on a ~11 km grid: it cannot resolve the valley floor from its rim. Humidity here is *negatively* correlated with PM2.5 (ρ = −0.62), within season too — the opposite of the naive haze story (D56).

---

## 8. Are the stations trustworthy?

| verdict | stations | |
|---|---:|---|
| pass | 73 | `████████████████████████` |
| suspect | 7 | `██······················` |
| fail | 2 | `█·······················` |
| insufficient_data | 10 | `███·····················` |

| region | pass | suspect | fail | too thin to judge |
|---|---:|---:|---:|---:|
| hills | 2 | 2 | 0 | 3 |
| terai | 22 | 3 | 0 | 1 |
| valley | 49 | 2 | 2 | 6 |

**The flagged ones** - `excluded` means it is already kept out of labelling, so nothing is owed on it

| station | verdict | already excluded? | why |
|---|---|---|---|
| Phora Durbar Kathman | **fail** | no - open | stuck on exactly 92.0 for 452 consecutive hours (18.8 days) |
| Sundarighat (SC-23) - GD Labs | **fail** | **excluded** | reports exactly 0.0 in 25.9% of hours (a fault, not clean air) |
|  Shree Vindhyavasini Secondary School, | **suspect** | no - open | reports exactly 0.0 in 2.1% of hours |
|  Pokhara Metropolitan City Ward No. 7  | **suspect** | no - open | reports exactly 0.0 in 2.1% of hours |
| FHI-OU-05: Nayagaun Secondary School,  | **suspect** | no - open | shares a coordinate with FHI-OU-06: Semlar Health Post, BSMC (6446759) but agrees with it at only rh... |
| FHI-OU-01: Butwal Sub-metro City Offic | **suspect** | no - open | reports exactly 0.0 in 2.5% of hours |
| FHI-OU-06: Semlar Health Post, BSMC | **suspect** | no - open | shares a coordinate with FHI-OU-05: Nayagaun Secondary School, BSMC (6439605) but agrees with it at ... |
| Farsidol Relocated | **suspect** | **excluded** | shares a coordinate with a differently named place, and the two series overlap too little to test wh... |
| Farsidol Brick Industry Area | **suspect** | **excluded** | no readings at all |

**6 of 9 flagged stations are still in use.**

Only **2 of 92** stations are tagged `official`, and an unverified station counts as low-cost. Provenance is still unverified for the rest (open question 2).

> A `pass` rules out broken, stuck, zero-reporting and non-tracking sensors. It does **not** rule out calibration drift: a station reading uniformly high while tracking its neighbours passes every check we have (D57).

---

## 9. What is still missing — the honest list

| gap | size | why it is still open |
|---|---:|---|
| **Mapillary images** | 230,074 catalogued, **0 downloaded** | deliberate: `data/coverage_report.txt` 12 is the clear-day bias check, and it is read before a single image is fetched |
| **Sub-daily labels** | only 32 of 79 groups | the rest are daily means (tier W), worth ~15.2 µg/m³ of substitution error, mostly *bias* not noise |
| **Tier A/B/C** | 1 group | unreachable at Imadol: zero official stations within 5 km, and both AirNow monitors stopped before our photos. Tier L is that subset's permanent ceiling |
| **Winter** | 25 groups here, **7** across all 230,074 Mapillary frames | the binding constraint on the whole project. Winter is when the valley is worst and when the inversion matters |
| **Unlabelled photos** | 18 | no source had a reading near that place and time; mostly 2022-24 at scattered valley locations where nothing was measuring |
| **Weather** | 7 own photos | inside ERA5's ~5-day finalisation lag; they fill on a re-run, and are reported pending rather than written as missing |
| **Boundary-layer height** | none, any year | Open-Meteo returns null on every archive model and the forecast API reaches 92 days back. Needs Copernicus CDS, which needs an account only you can create. Stagnation surrogates stand in |
| **Satellite AOD** | none | deferred, not deleted. The schema keeps acquisition time and observation age so it can be joined later without a rebuild |
| **Leave-one-city-out** | 1 city has >20 datable groups on OpenAQ hourly alone | outside the valley the cities rest almost entirely on DoENV daily (tier W) or its narrow 2018-2020 window. **A per-city, per-tier count across all four sources is the open task** |
| **Nepal's official AQI method** | unverified | we default to US EPA, and which EPA breakpoint table aqicn uses is also unverified |

---

## 10. Storage

| directory | size |
|---|---:|
| `data/raw` | 229 MB |
| `data/interim` | 83 MB |
| `data/processed` | 85 MB |
| **`data/` total** | **397 MB** |

0.39 GB of a 18 GB ceiling, warning at 16 GB — comfortable. 1024 px images only; the ceiling is never passed automatically.

