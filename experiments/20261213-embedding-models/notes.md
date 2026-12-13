# 2026-12-13 — CNN/ViT step: frozen pretrained embeddings vs weather

Embeddings: `src/features/embeddings.py` (configs/embeddings.yaml): ResNet-50 (timm
resnet50.a1_in1k, 2,048-d) and DINOv2 ViT-S/14 (vit_small_patch14_dinov2.lvd142m, 384-d),
whole image squashed to 224x224 (no centre crop: keeps the sky), EXIF rotation applied, run
once on an AMD RX 9070 XT (ROCm 10.2, PyTorch 2.15), ~1 min per backbone for 4,560 images.
Models: `src/models/embedding_models.py`. Same 450 groups, folds, gap, target, smearing and
day bootstrap as step 3. PCA(32) and scalers fitted on each fold's training rows only.

| model | MAE | RMSE | R2 | Spearman |
|---|---:|---:|---:|---:|
| month_hour_mean | 23.74 | 36.81 | 0.098 | 0.526 |
| **weather_xgb** (bar) | **18.16** | 29.31 | 0.429 | 0.712 |
| resnet50_pca_time | 18.56 | 31.37 | 0.345 | 0.713 |
| resnet50_pca_weather | 18.01 | 29.80 | 0.409 | 0.700 |
| resnet50_ridge_weather | 23.24 | 38.52 | 0.013 | 0.559 |
| dinov2_small_pca_time | 19.49 | 32.04 | 0.317 | 0.697 |
| dinov2_small_pca_weather | 18.41 | 30.64 | 0.376 | 0.703 |
| dinov2_small_ridge_weather | 20.47 | 33.98 | 0.232 | 0.665 |

Day bootstrap (weather - photo model; positive = photo better):
- resnet50 PCA+weather: 0.15 [-0.94, 1.32]; dinov2 PCA+weather: -0.24 [-1.44, 1.06] -> no gain
- glass-free only: resnet -0.35 [-1.48, 0.75]; dinov2 -0.79 [-1.65, 0.00]
- photo+time vs month+hour: resnet 5.17 [2.53, 8.35]; dinov2 4.24 [1.12, 7.65] -> real
- ridge on the full embedding is worse than weather (resnet -5.07 [-8.32, -2.21]): weather
  acts non-linearly, so a linear probe is not a fair test here.

Exploratory, fixed 50/50 average (no tuning) of weather_xgb and resnet50_pca_time: MAE 17.53,
vs weather 0.63 [-0.46, 2.16] (not established); worse at >= 100 (65.2 vs 60.5). Error
correlation between the two models 0.85: they mostly make the same mistakes.

Conclusion: a frozen ResNet-50 sees nearly as much PM2.5 in the photo as the reanalysis
weather explains (photo+time 18.56 vs weather 18.16) and clearly more than the hand-made haze
features (19.65), but the information is largely the same information. No frozen-embedding
model beats the weather bar. Own test set still untouched.
