# Multi-station blended labels — 2026-12-21 (D113)

`python -m src.label.blend_labels` -> data/processed/labels_blend.csv (rules fixed in configs/blend_labels.yaml:
5 km, 1/max(d,0.5)^2 weights, drop readings > 2x / < 0.5x the median when >= 3 stations, labeller's exclusions).
7,474 sub-daily photos in scope, 7,330 blended; median 1 station per photo (most Mapillary photos predate the
low-cost network), max 23; outlier dropped for 279 photos; |blend - label| > 20 for 186 photos.
Group labels change for 417 of 835 groups (225 by > 1 ug/m3); mean shift +1.33 (blend), +0.17 (blend_cal).

Test: `python -m src.models.label_variants` (weather XGB, 20 layouts), scored on the 760 official A/B/C groups
against their unchanged single-station label.

| training labels | official MAE (20 layouts) | vs pm25 | better in | bias |
|---|---:|---:|---:|---:|
| pm25 | 15.89 | — | — | -7.09 |
| pm25_cal | 16.12 | -0.23 | 5/20 | -7.98 |
| pm25_blend | **15.07** | **+0.83** | **19/20** | -5.01 |
| pm25_blend_cal | 15.49 | +0.40 | 14/20 | -6.56 |

Official layout, scale-free diagnostics (pm25 -> blend): Spearman 0.752 -> 0.767, sd of log error 0.512 -> 0.502,
MAE after removing each fold's median log shift 12.76 -> 12.57.

**Reading:** most of the blend's gain is a SHIFT: it mixes in low-cost neighbours that read ~1.4x official
(D111), raising training labels and offsetting the model's under-prediction of official values. The part that
is noise reduction is real but small (~+0.2 shift-free, Spearman +0.015); the calibrated blend, which removes
most of the shift, gains +0.40 (14/20). Adopting the raw blend would mean training on labels known to be biased
upward to cancel a model bias — a weak basis for a paper. Decision left to the user.
