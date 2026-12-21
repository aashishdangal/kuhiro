# Low-cost -> official calibration: does training on corrected labels help? — 2026-12-21 (D112)

Fit: `python -m src.label.calibrate_lowcost` -> data/processed/lowcost_calibration.json:
official = 0.512 * lowcost^1.100 (TLS in log space, 5 official references with equal weight, 25 valley
pairs, 48,807 h; Kirtipur 328 h not fitted). 25 -> 17.7, 100 -> 81, 150 -> 127, 250 -> 223.
Per reference 100 maps to 65 (Shankhapark) ... 107 (Phora Durbar); per year 69-95: the "truth" is uncertain.

Test: `python -m src.models.label_variants` — weather XGB trained on pm25 vs pm25_cal (48 of 835 groups
differ, all tier L), scored on the 760 official-labelled A/B/C groups whose labels are identical in both.

| training labels | official A/B/C MAE | bias | tier L MAE vs corrected |
|---|---:|---:|---:|
| pm25 (current) | 15.89 | -7.09 | 18.32 |
| pm25_cal | 16.11 | -8.01 | 17.42 |

Corrected labels are slightly WORSE at predicting official readings (-0.22, better in 4/20 layouts): the model
already under-predicts official values, and lowering 48 low-cost labels pulls it further down. The
correction does not improve training. `pm25` stays the training label; `pm25_ugm3_cal` is kept for reporting
tier-L values (e.g. the own Imadol test photos) with the calibration's uncertainty stated.
