# Baselines over 20 fold layouts — 2026-12-19 (D98)

**Question:** D97 showed the photo-vs-weather difference flip sign (+0.61 -> -0.22 ug/m3) when 9
groups left and the month-block folds reshuffled. Is there any photo gain once the layout is
varied on purpose?

**Setup:** the 835 v3 training groups, models, XGBoost settings and seed of
`experiments/20261219-photo-baselines-v3`. Layout 0 = the official folds; layouts 1-19 deal the
same whole months under the same balance rule, in a seeded random order
(`assign_folds(order_seed=...)`). 1-day CV gap kept. Nothing in data/ written. 67 s.

## Results (difference = MAE weather - MAE haze+weather; positive = photo better)

| subset | mean | sd | range | photo better | interval excludes 0 |
|---|---:|---:|---|---:|---:|
| all (835) | **+0.03** | 0.45 | -0.77 to +1.00 | 9/20 | 0/20 |
| tier A+B (754) | **-0.18** | 0.48 | -1.07 to +0.58 | 8/20 | 0/20 |
| glass-free | **+0.11** | 0.45 | -0.62 to +1.02 | 10/20 | 0/20 |

Layout-averaged predictions (each group's prediction averaged over the 20 layouts, one day
bootstrap): all **-0.05 [-1.31, 0.92]**, tier A+B -0.30 [-1.53, 0.76], glass-free -0.01
[-0.97, 0.89].

MAE across layouts (mean ± sd): month+hour 20.96 ± 1.10; **weather 16.75 ± 0.45**; haze+time
17.94 ± 0.43; **haze+weather 16.71 ± 0.46**.

## Reading

- **The photo adds nothing measurable to weather.** The difference is centred on zero (+0.03),
  comes out positive in 9 of 20 layouts, and no single layout's interval excludes zero. This is
  the settled version of D79-D97's "within noise": not "a small gain we cannot yet confirm",
  but "no gain".
- **The layout spread (sd 0.45) is about as large as every photo-vs-weather difference reported
  since D79**, so all earlier single-layout differences (+0.43 in D84, +0.61 and -0.22 in D97)
  were mostly layout luck.
- **Absolute MAE also moves with the layout** (weather 15.98-17.30). The official layout's 16.00
  was one of the most flattering; the honest bar is **16.75 ± 0.45**.
- The photo does carry PM2.5 information (haze+time 17.94 against month+hour 20.96), it is the
  same information weather already supplies.

## Caveat

Random dealing orders balance less well than largest-first: max/min fold size 1.45-4.02
(official 2.2). Restricted to the 9 layouts under 2x, the mean difference is -0.19 (sd 0.40,
photo better in 3/9): the conclusion does not depend on including the lopsided layouts.
