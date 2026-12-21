# Levers 3-5 on split v3: trailing weather, ensembles, tier weighting — 2026-12-21 (D102)

`python -m src.models.improve_levers --config configs/improve_levers.yaml`. The 835 v3 groups
(frozen, see config), 20 fold layouts as D98 (layout 0 = official), v3 XGBoost settings and seed,
1-day gap, log target + per-fold Duan smearing. Layout 0 reproduces photo-baselines-v3 exactly
(weather 16.00, haze+weather 16.22). Differences: MAE(a) - MAE(b), positive = b better; scored on
sub-daily groups (A-L) unless stated.

## Across 20 layouts (MAE mean: all | sub-daily | >= 100 ug/m3)

| model | all | sub-daily | >=100 |
|---|---:|---:|---:|
| weather XGBoost | 16.75 | 16.02 | 58.5 |
| + trailing weather (lever 3) | 17.28 | 16.45 | 63.9 |
| weather, tier W dropped (lever 5) | 17.64 | 16.84 | 66.5 |
| 5-seed weather bag (control) | 16.72 | 16.00 | 59.0 |
| haze + weather XGBoost | 16.71 | 15.98 | 65.7 |
| 50/50 weather + haze+weather (lever 4) | 16.51 | 15.80 | 61.9 |

| contrast (sub-daily) | mean | sd | b better in | CI excl. 0 |
|---|---:|---:|---:|---:|
| L3 trailing weather helps weather | -0.43 | 0.54 | 4/20 | 0/20 |
| L4 weather+haze ensemble vs weather | +0.22 | 0.26 | 17/20 | 2/20 |
| L4 control: 5-seed weather bag vs weather | +0.02 | 0.25 | 10/20 | 0/20 |
| L4 control: weather XGB+RF vs weather | +0.09 | 0.20 | 11/20 | 0/20 |
| L4 photo ensemble vs weather bag | +0.20 | 0.28 | 14/20 | 1/20 |
| L5 drop tier W | -0.82 | 0.54 | 1/20 | 11/20 (worse) |
| L5 half-weight tier W | -0.16 | 0.23 | 5/20 | 3/20 (worse) |

## CNN ensemble, official layout only (CNNs seed-averaged over 3 seeds)

| model | all | sub-daily | >=100 |
|---|---:|---:|---:|
| weather XGBoost | 16.00 | 15.19 | 56.7 |
| CNN photo+weather | 15.89 | 14.99 | 56.6 |
| **50/50 weather XGB + CNN photo+weather** | **14.96** | **14.20** | 55.1 |
| 50/50 weather XGB + CNN photo-only | 16.92 | 16.35 | 71.0 |
| controls: 5-seed bag / XGB+RF / XGB+weather-MLP (no image) | 16.30 / 16.22 / 17.72 | | |

Day bootstrap: weather - ens(weather, CNN) **+1.04 [0.16, 1.86]** (sub-daily +0.99 [0.14, 1.76],
glass-free +0.92 [-0.04, 1.80]); bag - ens **+1.34 [0.39, 2.19]**; XGB+RF - ens +1.26 [0.34, 2.19];
weather - ens(weather, photo-only CNN) -0.93 [-2.90, 0.61].

## Reading
- **Lever 3 (trailing 24-72 h weather): no.** Worse in 16/20 layouts and worst on bad days. 17 extra
  correlated inputs on 835 rows; the centred 24 h surrogates already carry what they add.
- **Lever 5 (down-weight tier W): no, clearly.** Dropping W is worse in 19/20 layouts, by 0.82 on
  sub-daily groups and 8 ug/m3 on >= 100 days: the daily-mean groups are the bad winter days. User
  decision 2026-12-21: keep W in training; report A-L only (D53 unchanged).
- **Lever 4 (ensembles): the one lead.** Cheap XGBoost ensembles give ~0.2 (not established). The
  weather + CNN(photo+weather) ensemble is the first established photo-related gain (-1.04 vs
  weather, -1.34 vs the 5-seed weather bag), and no weather-only ensemble reproduces it. Averaging in
  a photo-ONLY CNN does not help: the photo's value appears only when the network sees it together
  with weather.
- **Caveats.** The CNN exists on the official layout only; D98 shows layout alone moves photo-vs-
  weather by sd 0.45, so this is ~2 sd and needs CNN layout repeats before any claim. The official
  weather seed is the luckiest of five (16.00 vs 16.18-16.70), so the bag is the fairer bar. The
  weather-MLP control is weak (22.5, inputs clipped at 5 sd; the CNN head is not clipped), so it is
  the least informative control. Weights fixed at 50/50, never tuned.
