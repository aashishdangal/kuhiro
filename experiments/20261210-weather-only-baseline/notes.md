# Weather-only baseline — 2026-12-10

**What this is.** CLAUDE.md: *"Report metrics next to baselines: 'month + hour' mean and
weather-only XGBoost. A model that doesn't beat them isn't a result."* This is those two
baselines, on the 471 sub-daily Mapillary label groups from the four-source coverage run
(D61). No image features at all. It sets the bar the photo model has to clear.

## Headline

Out-of-fold over all 471 groups (5-fold grouped by day — every row predicted by a model
that never saw its day):

| model | MAE µg/m³ | RMSE | R² | Spearman ρ | category acc |
|---|---:|---:|---:|---:|---:|
| month × hour mean | 14.61 | 20.57 | 0.292 | 0.444 | 48.6% |
| **weather-only GBM** | **13.13** | **18.57** | **0.423** | **0.661** | **52.0%** |

**Weather alone explains ~42% of the variance in PM2.5 here.** That is the number to beat.
A photo model that lands near MAE 13 has demonstrated nothing: it would be re-deriving the
weather, which it can partly see (haze, cloud, wet roads).

## Per tier — never pooled (D53)

| tier | n | weather-only MAE | month+hour MAE | ρ | median PM2.5 |
|---|---:|---:|---:|---:|---:|
| A | 100 | **12.97** | 14.67 | 0.509 | 21.5 |
| B | 308 | **12.05** | 13.70 | 0.651 | 27.0 |
| C | 12 | 17.61 | **9.09** | 0.884 | 38.0 |
| L | 51 | **18.92** | 21.27 | 0.673 | 42.6 |

Weather-only wins at every tier except C, where n=12 and the result is noise. The
best-quality labels (A, B) are also where the model does best, which is the right
direction: it suggests the error is partly label noise, not only model error.

## Three findings that matter more than the headline

**1. The chronological split silently splits on TIER.** The last 15% of days
(2026-04-20 → 2026-11-25) are **100% tier L**, because Phora Durbar died on 2025-03-24 and
the recent valley has only low-cost labels. So a time-based holdout here is not just a
test on later data, it is a test on *worse labels*, and its overall MAE is a tier-L number
wearing a general label. This is why the headline uses grouped cross-validation. It is
also a concrete cost of the Phora Durbar failure that D60 did not anticipate: it damages
the **split**, not just the label count.

**2. ~~The model fails worst in winter~~ — WITHDRAWN, see D65.**

> **Correction (2026-12-12).** This section was wrong. It rested on 10 winter
> observations and compared absolute MAE across seasons whose pollution levels differ
> fourfold. Retested on 4,860 winter station-hours: winter MAE 21.82, R² 0.376,
> ρ **+0.641**, median PM2.5 78.4 — an error of **0.28 of its own level, the best of
> any season** (monsoon 0.44, pre-monsoon 0.45, post-monsoon 0.31). Winter is not where
> the weather model fails. The original table is kept below as the record of the error.


| season | n | MAE | ρ |
|---|---:|---:|---:|
| monsoon | 202 | 7.98 | +0.334 |
| post-monsoon | 184 | 14.59 | +0.686 |
| pre-monsoon | 75 | 19.76 | −0.301 |
| **winter** | **10** | **40.56** | **−0.369** |

Winter MAE is 5× the monsoon's and the rank correlation is *negative*. Partly n=10, but it
is consistent with D56: the inversion driver (boundary-layer height) is **not in the
feature set**, because ERA5 BLH is unavailable from Open-Meteo and Copernicus CDS is
unbuilt. The baseline is weakest exactly where the mechanism the project cares about lives.

**3. It cannot reach high PM2.5 at all.** See `predicted_vs_actual.png`: predictions
compress into roughly 10–60 µg/m³ while measurements span 0–159. Every point above
~60 µg/m³ is under-predicted. This is ordinary regression to the mean on a short, skewed
sample, and it is the same wound as the §12 clear-day failure — only 13 of 471 groups are
at or above 100 µg/m³. **A headline MAE hides this completely**, which is why the figure
belongs in the paper next to the number.

## What the model leaned on

Permutation importance (R² drop on train): `pressure_msl` 0.250, `month_sin` 0.118,
`wind_speed_mean_24h_kmh` 0.105, `precip_sum_24h_mm` 0.080, `wind_gusts_10m` 0.068,
`hour_sin` 0.052, `temp_range_24h_c` 0.036.

Pressure and 24-hour wind dominate — stagnation surrogates, which is mechanistically
sensible. Notably **relative humidity is not in the top seven**, despite ρ(RH, PM2.5) =
−0.62 (D56): given pressure and wind, humidity adds little. That weakens the "humidity is
the confound" worry slightly, but does not remove it for an *image* model, where humidity
drives the visual haze directly.

## Caveats

- n=471 groups over 101 days, 96% from the Kathmandu Valley. These numbers are a valley
  result and nothing else (D61).
- Implementation is scikit-learn's `HistGradientBoostingRegressor`, not XGBoost: XGBoost
  needs `brew install libomp` on macOS. Same algorithm family; recorded in `metrics.json`.
- The target is log1p(pm25), back-transformed with Duan's smearing estimator (factor
  1.0033 — small here, but stated rather than hidden, per CLAUDE.md).
- Category accuracy uses the US EPA breakpoints, which are **still unverified** for Nepal
  (D18).

## Update, 2026-12-12 (D65)

Retrained on **43,644 station-hours** instead of the 471 photo-matched rows — 93× the data
and 486× the winter. **The result barely moved**: MAE 13.13 → 13.26, R² 0.423 → 0.415,
ρ 0.661 → **0.730**, tier L 18.92 → **14.64**. So MAE ≈ 13 is a genuine ceiling for
weather-only here, not a small-sample artefact, and **the bar below stands**. Finding 2
above is withdrawn; findings 1 and 3 stand.

## Next step

The photo model, on the same 471 groups, the same grouped-by-day split, and reported per
tier. It must beat **MAE 13.13 / R² 0.423 / ρ 0.661** (photo-matched training) and **ρ 0.730**
(station-hour training) — quote the stronger of the two on each metric. The honest test is
whether it beats them **above 60 µg/m³**, where weather compresses toward the mean. A
full-model MAE of 12.5 pooled across all seasons would not be a result.
