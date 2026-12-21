# Bad-day fix: weighting, nested calibration, target choice — 2026-12-21 (D108)

`python -m src.models.bad_day_fix --config configs/bad_day_fix.yaml`; 835 frozen v3 groups; weather XGB
over 20 layouts; 50/50 with the CNN (photo+weather, single seed) over the 4 CNN layouts. Settings fixed
in the config before running. "Caught" = share of groups truly >= 55.5 (Unhealthy+, US EPA legacy
table, unverified for Nepal - D18) that the model also called >= 55.5; "false" = share of the model's
Unhealthy+ calls that were wrong; "cat" = exact category accuracy.

## Weather + CNN ensemble (mean of 4 layouts)

| variant | MAE | >= 55 | >= 100 | bias >= 100 | clean < 35 | caught | false | cat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 15.20 | 34.0 | 55.2 | -51.2 | 8.5 | 51% | 22% | 58% |
| weight_mild | 15.35 | 33.7 | 55.1 | -50.3 | 8.8 | 53% | 25% | 56% |
| weight_inv | 15.29 | 32.8 | 52.5 | -47.1 | 8.8 | 54% | 25% | 54% |
| **calib_linear** | 15.26 | **31.3** | 51.7 | -45.8 | 10.1 | **56%** | 32% | 52% |
| calib_iso | 15.47 | 32.1 | 50.2 | -43.8 | 9.9 | 54% | 29% | 53% |
| target_raw | 15.61 | 31.9 | 53.2 | -46.9 | 10.2 | 56% | 32% | 55% |
| quantile60 | 16.20 | 36.1 | 60.9 | -58.6 | 9.5 | 49% | 30% | 54% |

Weather XGB alone (20 layouts) shows the same pattern: base 16.75 / caught 49% / false 20%;
calib_linear 17.17 / 58% / 34%; calib_iso 17.59, >= 100 MAE 58.5 -> 47.0; every variant has a higher
overall MAE than base in most layouts (calib_linear better in 4/20, weight_mild 10/20).

## Reading
- Every remedy trades the same way: a few more bad days caught (51% -> 54-56%) and a smaller bad-day
  error (34 -> 31-33) for more false alarms (22% -> 25-32%), worse clean days and a flat or slightly
  worse overall MAE. The >= 100 bias shrinks only from -51 to about -44 to -47.
- So the underestimate is mostly NOT a correctable shrinkage: the inputs do not tell bad days apart from
  ordinary ones, and stretching predictions raises the ordinary ones too. It is an information limit.
- The base model stays the headline. weight_inv or calib_linear are reasonable "alert-mode" settings for
  an app that prefers false alarms over missed Unhealthy days; that is a product choice, not a result.
- Not tried: retraining the CNN with weights (GPU); predicting the category directly.
