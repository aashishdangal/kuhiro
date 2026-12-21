# Sky AQI — the dataset at a glance

> Generated `2026-12-21 14:54Z` at commit `dd745a9` · refresh with `python -m src.report.overview`

**This page is generated. Do not edit it — edit the data or the generator.** It shows counts and distributions only, never rows. Every number is derived from `data/manifest.csv`, `data/processed/labels.csv`, `data/processed/weather.csv` and `data/processed/station_validation.csv`.

---

## 1. Where the project stands

| | count | note |
|---|---:|---|
| Photos held (own, handheld) | **301** | the only phone-native data, and the only direct answer to the paper's question |
| Mapillary photos **catalogued** | **230,074** | metadata only - **no images downloaded yet**, on purpose |
| Photos with a PM2.5 label | **291** | of 301 considered |
| Independent label groups | **163** | `sequence` + hour. **This is the real sample size**, not the photo count |
| ... of those, sub-daily tiers (A-L) | **158** | the rest are daily means (tier W) and must never be pooled with them |
| Photos with weather | **136** | ERA5 reanalysis, nearest hour |
| Stations validated | **92** | 73 pass |
| Storage used | **15718 MB** | no cap on data/ (D101); 75 GB free on the drive |

> **Read the groups column, not the photos column.** Thirty frames from one drive-hour are one observation, and a whole dashcam sequence shares a single label.

---

## 2. Photos: what we have and what we only have a catalogue of

| source | role | photos held | images on disk? |
|---|---|---:|---|
| iPhone handheld (`commons`) | **phone-native TEST subset** | 165 | yes |
| iPhone handheld (`iphone`) | **phone-native TEST subset** | 136 | yes |
| Mapillary | **main training set** | 230,074 catalogued | **no** - blocked on the coverage report by design |
| pm25vision / traqid / india_nepal | pretraining only, never a reported test set | not fetched | no |
| Fixed webcams | would re-enable forecasting | none | permission first, before a single frame |

Framing of the photos we hold: **164 skyline**, **137 street**. Four were corrected from `skyline` to `street` only by looking at a contact sheet - no EXIF field would have caught it.

---

## 3. Mapillary: how many of the 230,074 can actually be used?

Labelled from 5 PM2.5 source(s): `aqicn_log`, `doenv_daily`, `doenv_hourly`, `doenv_realtime`, `openaq_hourly` (log.md D60).

| step | photos left | removed | why |
|---|---:|---:|---|
| metadata fetched | **230,074** |  |  |
| minus 360-degree panoramas | **211,460** | −18,614 | plan 7.1.2 - a stitched sphere is not an ordinary photo |
| minus sun below 5 deg | **144,211** | −67,249 | plan 7.1.1 - no usable sky at dusk or night |
| minus no station within 5 km that hour | **76,786** | −67,425 | plan 7.1.3 - no defensible label, so dropped rather than labelled loosely |
| minus frames closer than 25 m apart | **18,867** | −57,919 | plan 7.2 - near-duplicates of the frame before |
| minus over 30 per label group | **11,183** | −7,684 | plan 7.2 - one drive-hour cannot be thirty observations |

| | | |
|---|---:|---|
| **Photos that survive every filter** | **11,183** | 4.86% of the 230,074 catalogued |
| **Independent label groups** | **1014** | 0.441% of the catalogue |
| **... of which SUB-DAILY (A–L)** | **838** | **this is the usable sample size** — the other 176 carry only a daily mean (tier W) and cannot label an hour |
| Distinct sequences | 967 | |
| Distinct local dates | 164 | |

> **230,074 photos reduce to 1014 observations, of which 838 are usable.** A photo count is not a sample size and neither is 1014: 11.0 photos share each group, and 176 groups hold only a daily mean. The two filters that cost most are daylight (−85,863 between panoramas and sun angle) and the 5 km station rule (−67,425). Neither is negotiable: a night frame has no sky and a photo with no station has no defensible label.

**By quality tier**

| label tier | label groups | |
|---|---:|---|
| B | 457 | `██████████████████████` |
| A | 323 | `████████████████······` |
| W | 176 | `████████··············` |
| L | 43 | `██····················` |
| C | 15 | `█·····················` |

Unlike our own handheld photos, Mapillary **does** reach tier A/B/C — because the official monitors sit inside the valley, within 2 km of many frames. But read the split, not the total: **tier W is a DAILY mean** and it is the single largest tier. A daily mean cannot represent one hour, and it shows: tier W holds almost no bad air (1 group at or above 100 µg/m³, max 107) because averaging a day flattens the peak the photo was taken in. Never pool W with A–L (D53).

**By city — the leave-one-city-out reality**

| city | label groups | |
|---|---:|---|
| kathmandu_valley | 916 | `██████████████████████` |
| pokhara | 78 | `██····················` |
| birendranagar | 6 | `█·····················` |
| dhulikhel | 3 | `█·····················` |
| bharatpur | 3 | `█·····················` |
| biratnagar | 3 | `█·····················` |
| dhangadhi | 3 | `█·····················` |
| _(unnamed station)_ | 2 | `█·····················` |

**This is still the problem, now measured across all four sources (D61).** Seven cities appear, but on *sub-daily* labels (A–L) everything outside the valley is: pokhara 9, biratnagar 3, dhangadhi 3, bharatpur 0, dhulikhel 0 — 15 groups against the valley's 454. The extra cities arrive almost entirely as tier W daily means. **Leave-one-city-out is not supportable as a headline test** (open question 0): it would be a claim about 9 groups, or a claim about daily means.

**By season**

| season | label groups | |
|---|---:|---|
| monsoon | 364 | `██████████████████████` |
| post-monsoon | 313 | `███████████████████···` |
| pre-monsoon | 311 | `███████████████████···` |
| winter | 26 | `██····················` |

**Winter is the binding constraint on the project** (D48): the valley is at its worst and the inversion matters most exactly when we have least.

**Which stations these labels rest on** — joined to the validation verdicts (D57)

| station | label groups | verdict | type |
|---|---:|---|---|
| Kirtipur | 189 | ? | ? |
| Phora Durbar Kathman | 186 | **fail** | official |
| Bhaisepati | 123 | ? | ? |
| Embassy Kathmandu | 114 | pass | official |
| Ratnapark | 109 | ? | ? |
| Pulchowk | 70 | ? | ? |
| GBS Pokhara | 55 | ? | ? |
| Khumaltar | 54 | ? | ? |

> **375 of 1014 label groups (37%) depend on just two stations**, and **186 (18%) on one that FAILED validation** — Phora Durbar, stuck on exactly 92.0 µg/m³ for 452 consecutive hours. None of these groups fall inside that window, so the labels are not contaminated by that particular defect. But the official-tier backbone of the training set is one instrument with a demonstrated 19-day failure mode, and that belongs in the paper's limitations, not in a footnote.

**Still to do by hand:** 967 sequences need one frame tagged `windscreen` / `outside` / `handheld` (plan 7.3). **None are tagged.** This gates the glass-free subset, which is the paper's only honest answer to "can an *ordinary* photo estimate PM2.5?" — most of Mapillary is dashcam footage shot through a windscreen.

---

## 4. Our own photos — labels collected, by quality tier

| tier | what it means | photos | groups | |
|---|---|---:|---:|---|
| **A** | official station within 2 km | 36 | 20 | `████················` |
| **B** | official within 5 km | 202 | 115 | `████████████████████` |
| **C** | official within 5 km, wider time gap | 2 | 1 | `█···················` |
| **L** | low-cost station, sub-daily | 45 | 22 | `████················` |
| **W** | DAILY mean only - a separate, weaker tier | 6 | 5 | `█···················` |
| **unlabelled** | no source had a reading near this place and time | 10 | 5 | `█···················` |

> **A / L / W are not interchangeable.** W is a *daily mean* standing in for one hour: ~15.2 µg/m³ of error, and mostly systematic, not random. An MAE averaged over tier A and tier W is meaningless (D53).

---

## 5. Our own photos — where each label came from

**Which source won the label**

| source | labels | |
|---|---:|---|
| `doenv_hourly` | 158 | `██████████████████████` |
| `openaq_hourly` | 104 | `██████████████········` |
| `doenv_realtime` | 14 | `██····················` |
| `aqicn_log` | 9 | `█·····················` |
| `doenv_daily` | 6 | `█·····················` |

**How far away the station was** (a covariate, not a filter - D53)

| distance | labels | |
|---|---:|---|
| <=1km | 31 | `██████················` |
| 1-2km | 42 | `████████··············` |
| 2-3km | 118 | `██████████████████████` |
| 3-5km | 100 | `███████████████████···` |

**Time resolution of the reading**

| resolution | labels | |
|---|---:|---|
| hourly | 262 | `██████████████████████` |
| instant | 23 | `██····················` |
| daily | 6 | `█·····················` |

---

## 6. Is the air in our own photos interesting? (the clear-day check)

min **4.3** · median **34.5** · max **228.0** µg/m³

| PM2.5 AQI band | photos | |
|---|---:|---|
| Good | 31 | `██████··················` |
| Moderate | 122 | `████████████████████████` |
| Unhealthy for Sensitive Groups | 39 | `████████················` |
| Unhealthy | 88 | `█████████████████·······` |
| Very Unhealthy | 11 | `██······················` |
| Hazardous | 0 | `························` |

**138 of 291 labels sit at Unhealthy-for-Sensitive-Groups or worse.** That is the answer to the clear-day-bias objection (D3) *for this subset*: these photos are not all fine weather. It says nothing about the Mapillary set, which is where the bias was feared.

---

## 7. When our own photos were taken

**By year**

| year | photos | |
|---|---:|---|
| 2017 | 18 | `████··················` |
| 2018 | 12 | `███···················` |
| 2019 | 16 | `███···················` |
| 2020 | 6 | `█·····················` |
| 2021 | 3 | `█·····················` |
| 2022 | 6 | `█·····················` |
| 2023 | 50 | `███████████···········` |
| 2024 | 103 | `██████████████████████` |
| 2025 | 25 | `█████·················` |
| 2026 | 62 | `█████████████·········` |

**By month** (all years pooled)

| month | photos | |
|---|---:|---|
| Jan | 72 | `██████████████████····` |
| Feb | 52 | `█████████████·········` |
| Mar | 11 | `███···················` |
| Apr | 1 | `█·····················` |
| May | 9 | `██····················` |
| Jun | 7 | `██····················` |
| Jul | 11 | `███···················` |
| Aug | 10 | `██····················` |
| Sep | 15 | `████··················` |
| Oct | 15 | `████··················` |
| Nov | 10 | `██····················` |
| Dec | 88 | `██████████████████████` |

**By season and tier** - the table that matters, because tiers must never be pooled

| season | A | L | W (daily) | unlabelled | total |
|---|---:|---:|---:|---:|---:|
| winter (DJF) | 35 | 29 | 6 | 0 | **212** |
| pre-monsoon (MAM) | 1 | 2 | 0 | 0 | **21** |
| monsoon (JJAS) | 0 | 2 | 0 | 6 | **43** |
| post-monsoon (ON) | 0 | 12 | 0 | 4 | **25** |

---

## 8. Weather coverage

| dataset | photos | with weather | max time gap | mean distance to grid point |
|---|---:|---:|---:|---:|
| `commons` | 1,400 | **1,400** | 30 min | 4.78 km |
| `mapillary` | 230,071 | **230,071** | 30 min | 5.57 km |
| `news` | 116 | **116** | 15 min | 8.05 km |
| `own` | 136 | **136** | 30 min | 2.03 km |

> **Reanalysis, not measurement.** ERA5/ERA5-Land on a ~11 km grid: it cannot resolve the valley floor from its rim. Humidity here is *negatively* correlated with PM2.5 (ρ = −0.62), within season too — the opposite of the naive haze story (D56).

---

## 9. Are the stations trustworthy?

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

## 10. What is still missing — the honest list

| gap | size | why it is still open |
|---|---:|---|
| **Mapillary images** | 230,074 catalogued, **0 downloaded** | deliberate: the 12 clear-day bias check in `data/coverage_report.txt` is read before a single image is fetched. Note the download is only ~5,680 images, not 230,074 - see 3 |
| **Mount tags** | 0 of 460 sequences | one frame per sequence tagged by hand as `windscreen` / `outside` / `handheld`. Gates the glass-free subset, which is the only honest answer to the paper's own question |
| **Label independence** | 429 of 481 Mapillary groups rest on 2 stations | 279 of them on Phora Durbar, which FAILED validation. Not contaminated by its stuck window, but a single-instrument backbone |
| **Sub-daily labels** | only 42 of 163 groups | the rest are daily means (tier W), worth ~15.2 µg/m³ of substitution error, mostly *bias* not noise |
| **Tier A/B/C** | 20 group | unreachable at Imadol: zero official stations within 5 km, and both AirNow monitors stopped before our photos. Tier L is that subset's permanent ceiling |
| **Winter** | 104 groups here, **7** across all 230,074 Mapillary frames | the binding constraint on the whole project. Winter is when the valley is worst and when the inversion matters |
| **Unlabelled photos** | 10 | no source had a reading near that place and time; mostly 2022-24 at scattered valley locations where nothing was measuring |
| **Weather** | 0 own photos | inside ERA5's ~5-day finalisation lag; they fill on a re-run, and are reported pending rather than written as missing |
| **Boundary-layer height** | none, any year | Open-Meteo returns null on every archive model and the forecast API reaches 92 days back. Needs Copernicus CDS, which needs an account only you can create. Stagnation surrogates stand in |
| **Satellite AOD** | none | deferred, not deleted. The schema keeps acquisition time and observation age so it can be joined later without a rebuild |
| **Leave-one-city-out** | valley 473 groups; dhangadhi **4**, biratnagar **3**, pokhara **1** | the headline generalisation claim (D22) has no held-out city with enough observations to measure anything. Counted on OpenAQ hourly; DoENV daily (tier W) may add more, and **that count across all four sources is the open task** |
| **Nepal's official AQI method** | unverified | we default to US EPA, and which EPA breakpoint table aqicn uses is also unverified |

---

## 11. Storage

| directory | size |
|---|---:|
| `data/raw` | 12376 MB |
| `data/interim` | 3268 MB |
| `data/processed` | 74 MB |
| **`data/` total** | **15718 MB** |

15.35 GB in data/, no cap (D101). 75 GB free on the drive; downloads stop below 10 GB free — fine. 1024 px images only.

