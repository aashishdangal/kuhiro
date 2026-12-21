# Fire features (NASA FIRMS VIIRS S-NPP) — 2026-12-21 (D106)

Data: 280 FIRMS area requests (<= 5 days each), box 74-92 E, 22.5-32 N, every photo day + 7 days
before; 1.04 M detections, 78 MB raw. SP archive to 2026-09-30, NRT 2026-10-01..11-02; 7 requests after
that not yet published (own winter test dates only). Features (`src/features/fire_features.py`): past-only
counts and FRP sums of vegetation fires (type 0, confidence n/h) within 25/100/300 km over 24/72/168 h;
static sources (type 2) kept out of the inputs (place identity, D76). 828 of 836 groups covered.

Pre-check: rho(PM2.5, fires 100 km/72 h) +0.60 overall (largely season); rho(weather-model error, fires
300 km/72 h) +0.46 in Oct-Nov, ~0 in spring and winter.

## 20 layouts, XGBoost (MAE mean; bias = prediction - truth)

| subset | n | weather | + fire (6) | + fire (all 18) |
|---|---:|---|---|---|
| all | 835 | 16.8 (-7.3) | **16.1** (-6.5) | 16.3 |
| sub-daily | 807 | 16.0 | **15.5** | 15.7 |
| PM >= 55 | 203 | 37.3 (-30.9) | 37.1 (-30.5) | 37.8 |
| PM >= 100 | 61 | 58.5 (-56.0) | 61.0 (-59.5) | 62.8 |
| spring bad (Mar-May, >= 55) | 88 | 45.6 (-45.5) | **42.9** (-42.3) | 45.0 |
| Oct-Nov bad | 56 | 20.3 | 21.2 | 20.2 |
| winter (Dec-Feb) | 123 | 26.3 | 27.4 | 27.7 |

weather - weather+fire: all **+0.65** (sd 0.70, better in 16/20, CI excludes 0 in 3/20); sub-daily +0.55
(15/20); spring bad **+2.74** (18/20); Oct-Nov bad -0.89 (9/20); winter -1.10 (4/20). All 18 features:
+0.45 overall, worse in winter in 20/20 - the compact set is better (overfitting with more inputs, as D102).

## With the photo (4 CNN layouts, single-seed CNNs)

| layout | weather | weather + CNN | weather+fire + CNN | fire's effect on the ensemble |
|---|---:|---:|---:|---|
| 0 | 16.00 | 15.00 | 15.44 | -0.45 [-1.20, 0.28] |
| 1 | 15.98 | 15.10 | 14.91 | +0.19 [-0.42, 0.86] |
| 2 | 16.07 | 14.93 | 14.69 | +0.25 [-0.55, 1.06] |
| 3 | 17.14 | 15.77 | 14.93 | +0.84 [0.07, 1.60] |

Mean +0.21 on top of the photo ensemble: not established.

## Reading
- Fire helps the weather model a little overall (~0.6, 4%) and mostly on spring smoke days (-2.7 of a
  -45 underestimate). It does NOT fix the bad-day underestimate: bias on spring bad days stays ~-42, at
  >= 100 it gets slightly worse, and Oct-Nov/winter do not improve.
- Once the photo ensemble is in, fire adds ~0.2 more, within noise. Part of what fire tells the model
  (smoky season, haze) the photo already shows.
- The bad-day underestimate looks structural rather than a missing input: with 61 groups >= 100, a tree
  model on a log target pulls extremes toward the middle. That is a separate lever (target/weighting/
  calibration of the high end), not more inputs.
