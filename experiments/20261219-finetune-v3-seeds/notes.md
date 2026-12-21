# CNN on split v3, three seeds — 2026-12-19 (D98 addendum)

PM25Vision-pretrained ResNet-50, photo + weather, v2 settings (`configs/finetune_v3_seed{1,2,3}.yaml`),
official v3 fold layout, 835 groups. Seed 1 was interrupted by a PC shutdown after fold 1 and resumed
from its saved folds.

| model | MAE per seed | mean ± sd | seed-averaged MAE | RMSE | R2 | rho |
|---|---|---|---:|---:|---:|---:|
| weather XGBoost (official layout) | — | — | 16.00 | 25.37 | 0.517 | 0.772 |
| CNN photo+weather | 15.93 / 16.11 / 16.17 | 16.07 ± 0.12 | 15.89 | 27.30 | 0.441 | 0.779 |

weather - CNN (seed-averaged): **+0.10 [-1.69, 1.71]**; glass-free +0.13 [-1.84, 1.86]. Not established.

Per tier (seed-averaged MAE, weather vs CNN): A 14.35 vs 16.20 (n 279); B 15.24 vs 13.62 (475);
L 15.43 vs 16.44 (47); W 39.27 vs 41.85 (28). At >= 100 ug/m3 (n 61): 56.7 vs 56.6.

**Reading:** the CNN ties weather (0.10 is a quarter of the layout spread found in D98, sd 0.45),
with lower R2. It is worse on tier A (the best labels) and better on tier B, which cancel. The seed
spread (0.12) is much smaller than on v2 (0.66): more data made the CNN stable, not better than weather.
Single layout only: a CNN layout repeat was not run.
