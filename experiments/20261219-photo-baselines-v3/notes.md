# Photo baselines on split v3 — 2026-12-19 (D97)

**What changed since v2 (D84):** data only, not models. DoENV hourly labels (D94), dated-window
station exclusions (D95), 3,464 new Mapillary frames with mount tags (D95, D96), and a by-eye
junk-frame review (36 frames flagged, D97). Image-quality flags and haze features were regenerated
over all frames; split `photo_v3` uses the v2 rules unchanged. Same XGBoost settings, same seed,
same 1-day CV gap, same bootstrap.

**Pool:** 840 training groups (v2: 544), 835 with weather. Usable Mapillary frames 7,189
(v2: 4,174). Groups at >= 100 ug/m3: 61. Test set: 0 groups (the own winter batch from
2026-12-07 is not labelled yet), so nothing here touches it.

## Headline (out-of-fold, 5-fold month-block CV, ug/m3)

| model | MAE | RMSE | R2 | rho |
|---|---:|---:|---:|---:|
| month + hour | 20.45 | 33.82 | 0.141 | 0.607 |
| **weather XGBoost (bar)** | **16.00** | **25.37** | **0.517** | **0.772** |
| haze + time XGBoost | 17.95 | 30.16 | 0.317 | 0.707 |
| haze + weather XGBoost | 16.22 | 26.69 | 0.466 | 0.766 |

Day bootstrap, positive = second model better:
- photo adds to weather (weather - haze+weather): **-0.22 [-1.79, 0.90], not established**
- glass-free only: -0.08 [-1.20, 0.84]; windscreen only: -2.12 [-7.50, 1.29]
- photo beats calendar (month+hour - haze+time): +2.50 [0.27, 4.83], real
- weather beats calendar: +4.45 [1.45, 8.37], real

## Per tier, never pooled (D53)

| tier | n | median PM2.5 | month+hour | weather | haze+time | haze+weather |
|---|---:|---:|---:|---:|---:|---:|
| A | 279 | 31.7 | 18.77 | **14.35** | 15.60 | 14.74 |
| B | 475 | 30.1 | 19.26 | **15.24** | 17.37 | 15.37 |
| C | 6 | 88.0 | 44.29 | 48.21 | 58.91 | 46.94 |
| L | 47 | 37.3 | 25.50 | 15.43 | **12.59** | 16.99 |
| W | 28 | 70.6 | 43.69 | 39.27 | 51.38 | **37.63** |

Tier A+B (754 groups): weather - haze+weather **-0.22 [-1.71, 0.96]**. At >= 100 ug/m3 (n = 61):
weather 56.7, haze+weather 64.1, month+hour 76.7.

## The fold layout moves the answer (important for how any of this is reported)

Before the junk-frame review, the same pipeline on 849 groups gave haze+weather 15.99 vs weather
16.60 (**+0.61 [-0.26, 1.49]**). Flagging 36 frames removed 9 groups; the deterministic month
dealing then reshuffled the folds (fold 0 went from 176 groups over 20 months to 149 over 11),
and the sign flipped to **-0.22**. Both intervals contain zero, so neither is a finding, but the
swing (0.8 ug/m3) is as large as every photo-vs-weather difference reported since D79. A
single-layout month-block CV cannot resolve photo-vs-weather gaps under ~1 ug/m3 on this pool.
Repeating the CV over several fold layouts would be the way to state it properly.

## Reading

- **D83/D84 hold with 55% more groups and a mostly tier-A/B pool:** the photo is redundant with
  reanalysis weather. Weather alone is the best model on this layout on MAE, R2, rho, and at
  high PM. The photo carries real PM2.5 information (haze+time beats the calendar by 2.5).
- **Fold 1 (2 winter months, 95 groups, 18 high-PM) dominates the error** (MAE 33-39).
- The v3 bar (16.00) is **not comparable** with v2's 16.65 or v1's 18.16.

## Caveats

- Mount tags for the new sequences are model-assisted (D96). The junk review was a middle-frame
  pass over the 353 new sequences plus a feature-based screen (409 frames); a bad frame inside an
  otherwise good sequence can still slip through.
