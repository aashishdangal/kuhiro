# Weather + CNN ensemble on 4 fold layouts — 2026-12-21 (D105, confirms D102)

`python -m src.models.ensemble_layouts --config configs/ensemble_layouts.yaml`. 835 v3 groups (frozen).
CNN photo+weather, PM25Vision checkpoint, seed-1 settings, ONE seed per layout (layouts 1-3 trained
today: `experiments/20261221-finetune-v3-layout{1,2,3}`; layout 3 resumed after a PC power cut at fold 3).
Weather XGBoost and the 5-seed weather bag recomputed on each layout with the D102 code.
ens = 50/50 weather XGB + CNN, fixed. Differences positive = ensemble better; day-bootstrap 95% CI.

| layout | weather | 5-seed bag | CNN | **ensemble** | weather - ens (all) | bag - ens (all) |
|---|---:|---:|---:|---:|---|---|
| 0 official | 16.00 | 16.30 | 15.93 | **15.00** | +1.00 [0.14, 1.82] | +1.30 [0.36, 2.18] |
| 1 | 15.98 | 15.84 | 16.15 | **15.10** | +0.88 [0.08, 1.63] | +0.73 [-0.02, 1.48] |
| 2 | 16.07 | 16.19 | 15.95 | **14.93** | +1.14 [0.04, 2.30] | +1.26 [0.20, 2.22] |
| 3 | 17.14 | 16.89 | 16.62 | **15.77** | +1.37 [0.20, 2.66] | +1.12 [0.13, 2.11] |

Mean gain: **1.10 vs weather (4/4 intervals exclude 0), 1.10 vs the bag (3/4)**. The layout sd of the
photo-vs-weather difference was 0.45 (D98), so the gain is ~2.4 sd and the same sign everywhere.

Sub-daily (A-L): vs weather +0.96, +0.74, +1.22, +1.40 (3/4 exclude 0); vs bag +1.26, +0.60, +1.35, +1.12 (3/4).
Glass-free: vs weather +0.90, +0.66, +0.85, +0.93 (0/4 exclude 0); vs bag +1.11, +0.43, +1.07, +0.68 (2/4).

**Reading:** confirmed across layouts. Averaging the photo+weather CNN with weather XGBoost lowers MAE by
~1.1 ug/m3, and weather-only ensembles do not (D102). On the glass-free subset the gain has the same
size and sign but intervals are wider (fewer groups): consistent, not established on its own.
Still to do before the paper: the own winter test set (unlabelled), and a modality ablation of the
ensemble (CNN photo-only + weather XGB already fails, D102).
