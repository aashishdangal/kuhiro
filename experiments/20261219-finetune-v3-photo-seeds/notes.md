# Photo-only models on split v3 — 2026-12-19 (D99)

No weather, no time: the pixels alone. Official v3 layout, 835 groups; haze-only also over 20 layouts.

| model | MAE | R2 | rho |
|---|---:|---:|---:|
| weather XGBoost | 16.00 (layouts 16.75 ± 0.45) | 0.517 | 0.772 |
| month + hour | 20.45 (layouts 20.96 ± 1.10) | 0.141 | 0.607 |
| CNN photo only, seeds 22.66 / 22.16 / 22.48, seed-averaged | 22.22 | 0.124 | 0.396 |
| haze features only (XGBoost) | 24.34 (layouts 24.42 ± 0.71) | -0.054 | 0.220 |

Day bootstrap (positive = second better): month+hour - CNN photo **-1.78 [-4.39, 0.75]**, not
established (glass-free -1.36 [-4.31, 1.62]); CNN photo - weather **+6.23 [3.51, 9.82]**, weather
really better; haze-only - CNN photo **+2.11 [0.43, 3.75]**, CNN really better; month+hour -
haze-only -3.89 [-6.50, -1.47], calendar really better (and in 19/20 layouts).

Per tier, month+hour vs CNN photo: A 18.77 vs 19.22; B 19.26 vs 21.90; L 25.50 vs 27.93. By mount:
outside 12.04 vs 16.55, windscreen 29.08 vs 34.10. At >= 100 ug/m3 (n 61): month+hour 76.7, weather
56.7, CNN photo 87.4.

**Reading:** a photo alone does not reach even the calendar: the learned CNN ties month+hour (slightly
worse, not established) and the hand-made haze features are clearly worse than it. The photo's PM2.5
information only becomes useful next to time or weather (haze+time 17.9, D98), i.e. it mostly tells
the model which season and conditions it is looking at. Photo-only is weakest on the worst days
(87 at >= 100), the opposite of what a haze detector should do. Single layout for the CNN.
