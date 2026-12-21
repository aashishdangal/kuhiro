# Do low-cost sensors over-read in humid air? — 2026-12-21 (D111)

`scripts/check.py`; pairs = every AirGradient (GD Labs) low-cost station within 3 km of an official monitor
(AirNow Embassy / Phora Durbar on OpenAQ; DoENV hourly), same UTC hour, both > 5 ug/m3. RH = Open-Meteo
ERA5 at one valley point (reanalysis). 25 valley pairs, 48,807 matched hours (+ 3 terai pairs, excluded).

- **No general humidity effect.** Median low/official ratio is 1.40-1.44 in every RH bin from < 50% to > 95%.
  Within season: winter 1.48 -> 1.36 (falls with RH), spring 1.26 -> 1.41, monsoon 1.25 -> 1.60 (the only
  season with the textbook rise). A PurpleAir-style RH correction would mostly be wrong here.
- **A large constant over-read instead:** low-cost read ~1.4x the official monitor overall (by month 1.03-1.82).
  It shrinks with concentration (median 1.73 at 5-25, 1.21 at 100-150; binned on the official value, so
  partly regression to the mean). Log-log fit official = 0.95 * low^0.93 (100 -> 68, 150 -> 100).
- **The references disagree with each other:** median ratio vs Phora Durbar 1.05, Ratnapark 1.17, Khumaltar
  1.36, Embassy 1.50, Shankhapark 1.52. So "the truth" for a calibration depends on which official is right.
- Consequence for tier L labels (all Imadol photos, most valley groups): likely ~30-40% too high, more on
  cleaner hours. Decision on how to correct is for the user (D111).
