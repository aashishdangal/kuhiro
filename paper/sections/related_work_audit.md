# Audit of image-based PM2.5 papers — 2026-12-14

> **What this file is.** Internal working notes, not a section of the paper and not a
> published critique. It exists so the related-work prose can be checked against what
> the sources actually say, and so that no number enters the paper unverified. The
> assessments here are methodological and are about study design, not about the
> researchers. Several of these papers are careful work that reports its own negative
> findings plainly, and the strongest of them reaches the same conclusion this project
> does. Where an arithmetic discrepancy is noted, it is recorded because it affects
> whether a figure can be cited, not as a criticism of the authors.

Purpose: decide whether the claim "image-based air-quality results are routinely
reported without a weather-only control, and often without a leak-free split" is
defensible, or whether it is us mis-remembering the field. Written before any
related-work prose, so the prose has to answer to it.

**Verification status is tracked per row and must survive into the paper.**
- `OK` = read verbatim from the paper's own text (PDF text layer or article HTML).
- `!`  = from a model summary of a truncated fetch, or from a search snippet. **Not
  citable until checked against the source.**

Papers 1–2 were the first pass. Papers 3–7 were added on 2026-12-14. One intended
target (En3C-AQI-Net, Mohan & Abraham, *Earth Sci. Inform.*, DOI 10.1007/s12145-023-01210-5)
is **not audited**: a search returned arXiv:2210.15923 for it, which is a different
paper entirely (DELFI, a station time-series forecaster). The Springer version is
paywalled. **Do not cite En3C-AQI-Net from the snippet numbers.** That near-miss is
itself the reason for the `!` convention.

## 1–2. First pass

| | AQIFormer (arXiv 2606.07648, ICVGIP 2025) | Ma et al. 2025, Lanzhou (Front. Earth Sci. 10.3389/feart.2025.1509489) |
|---|---|---|
| Task | Classification, 6 CPCB AQI categories | Regression, hourly PM2.5 |
| Images | 26,678 front/rear pairs (Hyderabad) + 2,371 (Nagpur) | 2,400, daytime only |
| Sites | not reported | **one camera**, Guanyun Building, Lanzhou University |
| Span | 5 months across 2022–2024 | 2021-10-21 to 2022-05-16, hourly |
| Label | CPCB AQI from co-located PM; Nagpur: on-board SDS011 | hourly PM2.5 at the nearest station (RDI) |
| Camera-to-station distance | not reported | not reported |
| Split | **not described** | 1,600 / 400 / 400 `!`; basis (random vs chronological) **not reported** |
| Near-duplicate control | **none described**; Nagpur is 30-second intervals | **none described**; hourly frames from one 7-month series |
| Weather inputs | yes | TEM, RHU, PRS_Sea |
| **Weather-only baseline** | **no** | **no** |
| Climatology / persistence baseline | no | no |
| Neighbouring-station PM2.5 as a predictor | no | **yes — four other stations** |
| Label noise quantified | no | no |
| Image-as-proxy discussed | no; weather framed as a *modifier* of the image-AQI relation | no; signal attributed to visibility |
| Headline | 89.96% acc / 0.88 F1 `!` | test R² 0.83 `!` |

AQIFormer's ablation `!`: complete 89.96%, no-weather 68.52%, image-only 61.42%.
Removing weather costs 21.4 points — the largest drop of any component — and the paper
does not remark on it. TRAQID is one of our own pretraining sets (D82/D83).

## 3. Liu, Tsow, Zou & Tao 2016 — *PLoS ONE* 11(2):e0145955 — the founding paper
Verified `OK`, full text.

- **Data:** three cities, all **fixed scenes**. Beijing 327 photos of the TV Tower,
  "captured at almost the same time every morning in 2014". Shanghai 1,954 photos of the
  Oriental Pearl Tower (AMOS webcam), hourly 08:00–16:00, May–Dec 2014. Phoenix 4,306
  (AMOS), every half hour 09:00–16:30, 2014.
- **Label:** US consulate (Beijing, Shanghai) and US EPA (Phoenix) — **one station per
  city**; camera-to-station distance **not reported**.
- **Split:** "we randomly selected half of the samples as training data, and the other
  half as the testing data" — **2-fold random CV**. Shanghai contributes ~9 frames per
  day of the same scene; a random split puts frames an hour apart on both sides.
  Leave-one-out CV was also tried, "found similar results" — which makes the leakage
  worse, not better. **No near-duplicate control.**
- **Features:** transmission (dark channel), ROI contrast, image contrast, entropy, sky
  smoothness, sky colour, solar zenith angle → SVR. This is the ancestor of our
  `src/features/haze.py`.
- **Weather:** humidity added as a feature. Table 3, with vs without humidity —
  Beijing RMSE 42.69 → 40.43 (R² 0.65 → 0.68); **Shanghai 19.23 → 14.05 (R² 0.57 →
  0.72)**. Table 2, clear vs cloudy days — Beijing 38.90 vs 58.52, Shanghai 13.11 vs
  25.18. **No weather-only baseline**: humidity is only ever added on top of images.
- **A result that is rarely quoted:** Phoenix, where PM2.5 spans only 0–40 µg/m³, gets
  **R² = 0.22**. Beijing, spanning 0–340, gets 0.65. The method works where the
  dynamic range is huge and fails where it is not.
- Solar zenith angle correlates with PM2.5 at DC 0.13 / PC −0.01 — essentially zero.

## 4. Zhu, Zhao, Ni & Zhang 2019 — ICIP 2019, pp. 3427–3430 — the best weather case
Verified `OK`, full text via `pdftotext`. NSF copy: par.nsf.gov/servlets/purl/10114065.

- **Data:** the field's shared benchmark — **1,460 street-view images, Beijing,
  2013–2016**, also used by refs [6], [8], [9]. Labels: hourly PM2.5 "provided by the
  U.S. embassy in Beijing" — again one station for a city of images "captured at various
  locations". Weather "collected from a weather forecast website". Distance never
  reported.
- **Split:** "evaluated by a 4-fold cross validation. The training dataset has 1095
  images and the test dataset has 365 images." **Random; no date or location blocking,
  no near-duplicate control.**
- **Ablation (Table 4) `OK`:** ImgFeat 56.82 RMSE / R² 0.583 → +Spectrum 51.19 / 0.661 →
  +Weather 48.37 / 0.697. From the comparison table, ResNet50 59.15 / 0.558 →
  ResNet50+Weather 56.03 / 0.605.
- **Weather-only baseline: no.** Weather enters only as a "fine regression" refinement
  on top of the four image-feature regressors. Its contribution is reported as 5.5% RMSE,
  never as a model of its own.
- **They identify the same confound this project addresses, without testing it directly.** Verbatim: "Without humidity
  weather information, it is very difficult to separate foggy images and images with high
  PM2.5 concentrations by using only image features." That sentence states the premise of our
  paper. Their response is to add humidity to the image model; a weather-only
  comparison is not reported.
- They also report that high-PM2.5 images have the largest errors, blamed on a
  non-uniform PM2.5 distribution — the same failure mode as our ≥100 µg/m³ band.

## 5. Nathvani et al. 2023 — *Sci. Total Environ.* 903:166168 — the counter-example
Verified `OK` (abstract, methods, key results read verbatim). **The most important paper
in this audit.** Imperial College / Accra, Ghana.

- **Data:** 2.1 M time-lapse images at 5-min intervals over 15 months (Apr 2019–Jun
  2020) at **145 locations** — 10 fixed sites plus 135 one-week rotating sites. 1.6 M
  images matched to PM2.5. Co-located monitors, image matched to the measurement
  **within ±30 s**. Task framed as classification into 11 PM2.5 bands.
- **They run a null-model benchmark.** Verbatim: "We evaluated all our models against a
  null model which measures whether the models do better than simply taking the average
  from a distribution of training data." That is a non-image baseline, and it is the
  precedent we were looking for — though it is the training mean, not weather.
- **They split by location on purpose,** as the research question: same-site (Q1a),
  trained-at-one-site-tested-at-another (Q1b), nine-fixed-sites-to-the-tenth (Q2a), 90%
  of rotating sites to the other 10% (Q2b).
- **The numbers that matter `OK`:**
  - Same site: PM2.5 accuracy **30–55% (CNN)**, 15–25% (GBM), both beating the null.
  - **Unseen site: PM2.5 accuracy 7–20%, and CNNs "performed similar to null model
    benchmarks" — an improvement of +0.9% over the null, GBMs +0.7%.** The paper's
    words: "demonstrating the inability of models to generalise from the measurements at
    a single site."
  - Accuracy tracks the Bhattacharyya coefficient between train and test pollution
    distributions — i.e. it predicts well exactly when the target distribution already
    matches.
  - Training on more locations with less data beats more data from fewer locations.
- **Conclusion, verbatim:** "robust, environmental modelling with images requires
  integration with traditional sensor networks."
- Weather is **not** an input; the PM2.5 signal is attributed to "characteristics of
  images associated with atmospheric visibility".

## 6. Ahmed et al. 2022 — *Remote Sensing* 14(22):5732, DOI 10.3390/rs14225732 (AQE-Net)
Verified `OK` (verbatim quotes; Tables 1–2 unreadable in the fetch).

- **Data:** "a total of 1001 photographs", one **fixed** phone — "installed a mobile
  device with a camera in a firm position and orientation nearby the US Consulate
  General's monitoring station", Clifton, Karachi. Hourly 08:00–18:00; station data
  1 Aug–30 Oct 2021. One viewpoint. Distance to station: **not reported** ("nearby").
- **Split, verbatim:** "For the model training, 70% of the photos were chosen at random,
  with the remaining 30% being the testing set." **Random over hourly frames from a
  single fixed camera.** Consecutive hours in both sets: not addressed. Augmentation is
  applied per image; leakage is not discussed.
- **Baselines (Table 3) `OK`:** SVM 56.2%, VGG16 59.2%, InceptionV3 64.6%, AQE-Net
  70.1%. **All four are image models. No non-image baseline of any kind** — no
  weather, no time-of-day, no majority class.
- **Weather:** not an input. Discussed only as affecting photo appearance, with this
  claim: "Humidity, however, has no discernible influence on photos of air pollution,
  even though it may impact air quality." Our ρ = −0.62 (D56) does not agree with
  that — in our data humidity is one of the strongest covariates of
  PM2.5, with the sign opposite to the naive haze story.
- **Figures that do not reconcile, so take care if citing:** the test set is "a total of 201
  photos", but 30% of 1001 is ~300. The confusion matrix gives AQE-Net 144/201 = 71.6%,
  not the stated 70.1%, and a reported error rate of 0.03 against 57 misclassified
  images. Collection hours are given as both 08:00–18:00 and 07:00–19:00.

## 7. Madokoro & Nix 2025 — *Sensors* 25(13):4053, DOI 10.3390/s25134053
Partially verified: abstract and related work `OK`; their own protocol **not read** `!`.

- CLIP-based multimodal estimation of PM from smartphone images, Japan.
- **Headline, verbatim from the abstract: "Top-1 accuracy of 0.24 and a Top-5 accuracy
  of 0.52".** A 2025 transformer paper reporting near-chance image performance, stated
  plainly. Useful precedent that honest weak results do get published here.
- Their related-work table is a map of the field's recent image-based work
  (PMEstimatingNet, En3C-AQI-Net, AQE-Net, AQP-Mamba) and is where leads 6 and the
  unverified En3C came from.

## What the seven say together

1. **The weather-only control is essentially absent.** Five of the seven use weather or
   humidity as an input (1, 2, 3, 4) or discuss it (6); **none reports a model with
   weather and no image.** The nearest thing in the literature is Nathvani's
   training-mean null model. So the gap we are claiming is real — but the honest form of
   the claim is "no weather-only baseline", not "no baseline at all", because paper 5
   does run a null and paper 6 runs four image baselines.
2. **Leak-free splitting is the weaker point, not the stronger one.** Verbatim evidence
   of a random split over temporally dense frames from a fixed camera now exists for
   papers 3, 4 and 6; papers 1 and 2 do not describe their split at all. Only paper 5
   splits deliberately, and it is the only one that reports what happens when you do.
3. **The one paper that tests generalisation finds what we find.** Nathvani et al. go
   from 30–55% at a known site to 7–20% at an unseen one, landing on the null model.
   Our result — a photo model that does not beat weather-only, and a weak
   leave-one-city-out (D61) — is the same phenomenon, reached from a different
   direction. **We are not contradicting the field; we are agreeing with the one study
   that looked.**
4. **Reported R² is inflated by dynamic range, and this is measurable.** Liu et al. get
   R² 0.65 in Beijing (range 0–340) and 0.22 in Phoenix (range 0–40) with the same
   method. Zhu et al.'s best RMSE on Beijing is 48.37 µg/m³; **our RMSE is 26.77 on a
   lower-variance target.** Our absolute error is better than the benchmark's and our R²
   is lower, because R² is scaled by a variance we do not have. Any comparison table in
   the paper must carry the target's range and SD, or it misleads.
5. **The glass problem is ours alone.** None of the seven uses dashcam-through-windscreen
   imagery. Papers 3, 5, 6 are fixed cameras; 1 and 2 are near-fixed. Mapillary's mount
   distribution is a limitation we cannot pass off as standard practice.
6. **Nobody quantifies label noise.** None of the seven reports a monitor-disagreement
   floor. Our 7.5–10.7 µg/m³ (D89) appears to be novel in this literature.
7. **The fixed-camera point cuts against us and must be conceded.** Papers 3, 5 and 6
   hold the scene constant, which isolates the optical signal far better than
   many-places-one-moment Mapillary data. Part of our negative result may be our data
   source rather than the task. That is an argument for §11 webcam capture, and it
   belongs in Limitations, not buried.

## Verdict on the title claim

"Three ways image-based PM2.5 results are overstated" is **still not supportable as
stated** — paper 5 is a careful, honest study that overstates nothing, and papers 3 and
7 report their own failures plainly. A claim that the field as a whole overstates would
be contradicted by the best paper in it.

What **is** supportable, and now has verbatim evidence behind every clause:

> Image-based PM2.5 estimates are typically validated without a weather-only control and
> often without a split that separates near-duplicate frames; where spatial
> generalisation has been tested, accuracy falls to the level of a null model.

That sentence is defensible, cites papers 3/4/6 for the first clause and paper 5 for the
second, and does not require calling anyone's result overstated. **Recommend framing the
paper as a replication-and-control study in agreement with Nathvani et al., not as a
correction of the field.** It is a stronger position and a more honest one.

## To do before the related-work section is written

- [ ] Verify every `!` row against the source. The AQIFormer and Ma et al. ablation
      tables are still summary-only, and the AQIFormer no-weather number (68.52%) is
      load-bearing if cited.
- [ ] Get En3C-AQI-Net properly (Springer DOI 10.1007/s12145-023-01210-5). Its
      meteorology branch is the last plausible weather-only control in the field. Until
      then it does not appear in the paper at all.
- [ ] BibTeX entries with DOIs for papers 3–6 (all confirmed, details in the sections
      above). Paper 4 has no DOI in hand — ICIP 2019, pp. 3427–3430, ISBN
      978-1-5386-6249-6.
- [ ] Add the target range and SD to every row of the comparison table, per point 4.
- [ ] Decide where point 7 goes. It is the strongest objection to our own design and it
      came out of this audit, not out of review.
