# Inversion check: ridge-minus-valley temperature from reanalysis — 2026-12-21 (D107)

Scripts: `scripts/fetch_points.py` (Open-Meteo archive, ERA5-Land 0.1 deg and ERA5 0.25 deg, hourly 2 m
temperature 2016-12..2026-12, elevation downscaling OFF), `scripts/analyse.py`. Raw responses in
`data/raw/weather/inversion_points/`. Index = T(ridge) - T(valley floor) at the photo hour, its 72 h mean,
and its 24 h max; Spearman rho with PM2.5 and with the out-of-fold errors (truth - prediction) of
weather XGB and of the weather + CNN ensemble (official layout), valley groups only.

**The grids do not resolve the terrain.** Model elevations: valley floor 1,614 m (real ~1,300),
Phulchowki 1,756 (real ~2,700), Shivapuri 1,458 (~2,700), Nagarkot 1,459 (~2,100), Chandragiri 1,613.
In ERA5 (0.25 deg) Nagarkot and Shivapuri fall in the same cell, Phulchowki's cell is at 1,238 m.

**Result:** winter (Dec-Feb, n = 117 valley groups) |rho| <= 0.18 for every ridge, model and window, with
inconsistent signs across ridges (24 tests per season, so ~0.18 is what chance alone produces); all
valley groups (n = 763) |rho| <= 0.21. rho with the weather-model error: -0.13 to +0.16. Nothing to build.

**Reading:** a valley inversion a few hundred metres deep cannot appear in a model whose ridges are
lower than its valley floor. Any reanalysis-derived inversion index (incl. ERA5 boundary-layer height
at 25 km) faces the same resolution limit; it can still carry regional stagnation, but not this valley's lid.
Data that does resolve it: OBSERVED temperatures at stations at different heights (DHM: Kathmandu
airport ~1,340 m vs Nagarkot ~2,150 m), or a ceilometer/lidar.
