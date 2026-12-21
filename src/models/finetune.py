"""Fine-tuning step: B (pretrain on external haze photos), then A (fine-tune on ours). D81.

    python -m src.models.finetune cache      # decode every image once to 224x224 uint8 on disk
    python -m src.models.finetune pretrain   # B: ResNet-50 learns PM2.5 from PM25Vision (+Dhaka)
    python -m src.models.finetune cv         # A: per month-block fold, 2 inits x 2 input sets

Design, and why:
- Unlike the frozen step (D80), the network's own weights change: it can learn haze-specific
  patterns. With ~450 groups that also makes memorising easy, hence fixed epochs (never
  early-stopped on the validation fold), mild geometry-only augmentation, and B first.
- B is photo-only (external sets have no weather). External labels are tier D (daily or
  NowCast), pretraining only, never reported as a test (CLAUDE.md).
- A runs inside the same folds/gap as D79/D80. Each drive-hour counts the same: frames are
  sampled with weight 1/(frames in its group). A group's prediction is the mean log
  prediction over its frames, back-transformed with Duan smearing fitted on training groups.
- photo_weather feeds standardised weather + cyclic time into the head beside the image
  features (fusion inside the network), so the comparison with weather_xgb is direct.
- Images are decoded once to a uint8 cache read from disk (16 GB RAM machine).
- The own test set is not touched.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import timm
import torch
import torch.nn as nn
import yaml
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import v2

from src.features.embeddings import pick_device
from src.models.dataset import WEATHER_FEATURES
from src.models.photo_baselines import (TIME, build_table, day_bootstrap, fit_xgb_weather, git_commit,
                                        month_hour_predict, scores, smear, to_ugm3)
from src.models.pool import load_pool
from src.models.splits import train_mask

AUX = WEATHER_FEATURES + TIME
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ---------------------------------------------------------------- image cache
def _square(im: Image.Image, size: int) -> np.ndarray:
    """Upright, whole frame squashed to size x size (no crop: keeps the sky)."""
    return np.asarray(ImageOps.exif_transpose(im).convert("RGB").resize((size, size), Image.BICUBIC), dtype=np.uint8)


def write_cache(name: str, keys: list[str], loader, size: int, cache_dir: Path) -> None:
    """Decode images once into <name>.npy (N, size, size, 3) uint8 + <name>_ids.csv."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    arr = np.lib.format.open_memmap(cache_dir / f"{name}.npy", mode="w+", dtype=np.uint8, shape=(len(keys), size, size, 3))
    for i, key in enumerate(keys):
        arr[i] = loader(key)
        if (i + 1) % 1000 == 0:
            print(f"  {name}: {i + 1:,}/{len(keys):,}")
    arr.flush()
    pd.DataFrame({"key": keys}).to_csv(cache_dir / f"{name}_ids.csv", index=False)
    print(f"  {name}: {len(keys):,} images cached")


def cmd_cache(cfg: dict) -> None:
    size, cache = cfg["image_size"], Path(cfg["cache_dir"])
    own = pd.read_csv("data/interim/haze_features.csv", dtype={"image_id": str})[["image_id", "path"]]
    paths = dict(zip(own.image_id, own.path))

    def load_path(key: str) -> np.ndarray:
        with Image.open(paths[key]) as im:
            return _square(im, size)
    write_cache("ours", own.image_id.tolist(), load_path, size, cache)

    idx = pd.read_csv(cfg["external_index"], dtype={"image_id": str})
    ok = idx[idx.excluded_reason.isna() | (idx.excluded_reason == "")]
    pv = ok[ok.dataset == "pm25vision"]
    if len(pv):
        blobs = {}
        for f, rows in pv.groupby("file"):
            table = pq.read_table(f, columns=["image"]).column("image")
            for r in rows.itertuples(index=False):
                blobs[r.image_id] = table[int(r.row)].as_py()
            del table

        def load_blob(key: str) -> np.ndarray:
            with Image.open(io.BytesIO(blobs[key])) as im:
                return _square(im, size)
        write_cache("pm25vision", pv.image_id.tolist(), load_blob, size, cache)
        blobs.clear()
    dh = ok[ok.dataset == "dhaka"]
    if len(dh):
        dpaths = dict(zip(dh.image_id, dh.file))

        def load_dhaka(key: str) -> np.ndarray:
            with Image.open(dpaths[key]) as im:
                return _square(im, size)
        write_cache("dhaka", dh.image_id.tolist(), load_dhaka, size, cache)


# ---------------------------------------------------------------- data + model
class CachedImages(Dataset):
    """Rows of a cache, with log targets and optional aux vectors; memmap opened lazily."""

    def __init__(self, cache_file: Path, rows: np.ndarray, targets: np.ndarray, aux: np.ndarray | None, train: bool, aug: dict, size: int):
        self.cache_file, self.rows, self.targets = str(cache_file), rows, targets.astype(np.float32)
        self.aux = None if aux is None else aux.astype(np.float32)
        self.arr = None
        steps = [v2.RandomResizedCrop(size, scale=tuple(aug["crop_scale"]), ratio=tuple(aug["crop_ratio"]), antialias=True)]
        if aug.get("hflip"):
            steps.append(v2.RandomHorizontalFlip())
        self.tf = v2.Compose(steps) if train else None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        if self.arr is None:
            self.arr = np.load(self.cache_file, mmap_mode="r")
        x = torch.from_numpy(np.array(self.arr[self.rows[i]])).permute(2, 0, 1)
        if self.tf is not None:
            x = self.tf(x)
        aux = torch.zeros(0) if self.aux is None else torch.from_numpy(self.aux[i])
        return x, aux, torch.tensor(self.targets[i])


class PMNet(nn.Module):
    """timm backbone -> pooled features (+ aux vector) -> small MLP -> log(1 + PM2.5)."""

    def __init__(self, backbone: str, n_aux: int, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        d = self.backbone.num_features + n_aux
        self.head = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 1))
        self.n_aux = n_aux

    def forward(self, x, aux):
        f = self.backbone(x)
        if self.n_aux:
            f = torch.cat([f, aux], dim=1)
        return self.head(f).squeeze(1)


def _norm(x: torch.Tensor, device) -> torch.Tensor:
    return (x.to(device, non_blocking=True).float() / 255.0 - MEAN.to(device)) / STD.to(device)


def train_model(model: PMNet, loader: DataLoader, epochs: int, groups: list[dict], device, precision: str, log_every: int = 0) -> None:
    opt = torch.optim.AdamW(groups)
    steps = epochs * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=steps, pct_start=0.1)
    loss_fn = nn.SmoothL1Loss(beta=0.5)
    dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    model.train()
    for ep in range(epochs):
        total, n = 0.0, 0
        for x, aux, y in loader:
            x, aux, y = _norm(x, device), aux.to(device), y.to(device)
            with torch.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda" and precision == "bf16")):
                pred = model(x, aux)
            loss = loss_fn(pred.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total, n = total + loss.item() * len(y), n + len(y)
        if log_every:
            print(f"    epoch {ep + 1}/{epochs}  train loss {total / n:.4f}")


@torch.inference_mode()
def predict(model: PMNet, loader: DataLoader, device, precision: str) -> np.ndarray:
    model.eval()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    out = []
    for x, aux, _ in loader:
        with torch.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda" and precision == "bf16")):
            out.append(model(_norm(x, device), aux.to(device)).float().cpu().numpy())
    return np.concatenate(out)


def seed_all(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------- B: pretrain
def cmd_pretrain(cfg: dict) -> None:
    device, p = pick_device(), cfg["pretrain"]
    seed_all(cfg["seed"])
    idx = pd.read_csv(cfg["external_index"], dtype={"image_id": str})
    idx = idx[idx.excluded_reason.isna() | (idx.excluded_reason == "")]
    cache = Path(cfg["cache_dir"])
    train_sets, val_sets = [], []
    for ds in p["datasets"]:
        f = cache / f"{ds}.npy"
        if not f.exists():
            print(f"  {ds}: no cache yet, skipped")
            continue
        keys = pd.read_csv(cache / f"{ds}_ids.csv", dtype={"key": str}).key
        lab = idx[idx.dataset == ds].set_index("image_id").loc[keys]
        y = np.log1p(lab.pm25_ugm3.to_numpy())
        rows = np.arange(len(keys))
        # Pretraining validation (monitoring only): PM25Vision's own test split; Dhaka: every 5th image.
        is_val = (lab.source_split == "test").to_numpy() if ds == "pm25vision" else (rows % 5 == 0)
        train_sets.append(CachedImages(f, rows[~is_val], y[~is_val], None, True, cfg["augment"], cfg["image_size"]))
        val_sets.append(CachedImages(f, rows[is_val], y[is_val], None, False, cfg["augment"], cfg["image_size"]))
        print(f"  {ds}: train {int((~is_val).sum()):,}, monitor {int(is_val.sum()):,}")
    train = torch.utils.data.ConcatDataset(train_sets)
    model = PMNet(cfg["backbone"], 0).to(device)
    loader = DataLoader(train, batch_size=p["batch_size"], shuffle=True, num_workers=cfg["num_workers"], persistent_workers=True, drop_last=True)
    t = time.time()
    train_model(model, loader, p["epochs"], [{"params": model.parameters(), "lr": p["lr"], "weight_decay": p["weight_decay"]}],
                device, cfg["precision"], log_every=1)
    report = {}
    for ds, vs in zip([d for d in p["datasets"] if (cache / f"{d}.npy").exists()], val_sets):
        pred = predict(model, DataLoader(vs, batch_size=128, num_workers=cfg["num_workers"]), device, cfg["precision"])
        true = np.expm1(vs.targets)
        est = np.expm1(pred)
        report[ds] = {"n": len(true), "mae_ugm3_naive": round(float(np.abs(est - true).mean()), 2),
                      "spearman": round(float(pd.Series(est).corr(pd.Series(true), method="spearman")), 3)}
    print("  pretraining monitor (external, not our data):", report)
    out = Path(cfg["model_dir"])
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"backbone": model.backbone.state_dict(), "timm_name": cfg["backbone"], "datasets": p["datasets"],
                "monitor": report, "minutes": round((time.time() - t) / 60, 1)}, out / "pretrained_backbone.pt")
    print(f"  saved {out / 'pretrained_backbone.pt'} ({(time.time() - t) / 60:.1f} min)")


# ---------------------------------------------------------------- A: fine-tune in CV
def frames_table(cfg: dict, g: pd.DataFrame) -> pd.DataFrame:
    """One row per training frame: cache row, its group's key, fold, label, aux vector."""
    pool = load_pool()[["source", "group", "image_id"]]
    keys = pd.read_csv(Path(cfg["cache_dir"]) / "ours_ids.csv", dtype={"key": str}).key
    pos = pd.Series(np.arange(len(keys)), index=keys)
    f = pool[pool.image_id.isin(pos.index)].merge(g[["source", "group", "fold", "log_pm25"] + AUX], on=["source", "group"])
    f["row"] = pos.loc[f.image_id].to_numpy()
    f["gkey"] = f.source + "|" + f.group
    return f


def cmd_cv(cfg: dict) -> None:
    base = yaml.safe_load(Path(cfg["baselines_config"]).read_text(encoding="utf-8"))
    device, p = pick_device(), cfg["finetune"]
    g = build_table(base)
    g = g[g.role == "train"].dropna(subset=["relative_humidity_2m"]).reset_index(drop=True)
    if cfg.get("frozen_groups"):
        # D102: keep the row set of the runs being compared (new weather days must not add groups).
        keep = pd.read_csv(cfg["frozen_groups"], dtype={"group": str})[["source", "group"]]
        g = g.merge(keep, on=["source", "group"]).reset_index(drop=True)
    if cfg.get("layout_order_seed") is not None:
        # D102/D104: the same whole-month fold re-dealing as the 20-layout repeats (D98).
        from src.models.layout_repeats import relayout
        g = relayout(g, base.get("n_folds", 5), base["high_pm"], cfg["layout_order_seed"])
    g["gkey"] = g.source + "|" + g.group
    frames = frames_table(cfg, g)
    cache = Path(cfg["cache_dir"]) / "ours.npy"
    ckpt = Path(cfg["model_dir"]) / "pretrained_backbone.pt"
    variants = [(i, x) for i in p["inits"] for x in p["inputs"] if i != "pretrained" or ckpt.exists()]
    print(f"groups {len(g)}, frames {len(frames):,}; variants {variants}; device {device}")
    partial_dir = Path(cfg["output_dir"]) / "partial"   # one file per finished fold x variant
    partial_dir.mkdir(parents=True, exist_ok=True)
    out_rows = []
    for k in sorted(g.fold.dropna().unique()):
        k = int(k)
        tr_g, va_g = g[train_mask(g, k, base["cv_gap_days"])], g[g.fold == k]
        res = va_g[["source", "group", "gkey", "day", "fold", "tier", "mount", "pm25"]].copy()
        y = tr_g.log_pm25.to_numpy()
        res["month_hour_mean"] = to_ugm3(month_hour_predict(tr_g, va_g), smear(y, month_hour_predict(tr_g, tr_g)))
        p_tr, p_va = fit_xgb_weather(tr_g, va_g, base)
        res["weather_xgb"] = to_ugm3(p_va, smear(y, p_tr))
        mu, sd = tr_g[AUX].mean(), tr_g[AUX].std().replace(0, 1)
        f_tr, f_va = frames[frames.gkey.isin(tr_g.gkey)], frames[frames.gkey.isin(va_g.gkey)]
        for init, inputs in variants:
            name = f"cnn_{init}_{inputs}"
            done = partial_dir / f"fold{k}_{name}.csv"
            if done.exists():            # resume: this fold x variant finished before a crash
                res[name] = pd.read_csv(done).set_index("gkey").pred_ugm3.loc[res.gkey].to_numpy()
                print(f"  fold {k} {name}: resumed from {done.name}")
                continue
            seed_all(cfg["seed"] + k)
            use_aux = inputs == "photo_weather"
            aux = (lambda f: ((f[AUX] - mu) / sd).fillna(0.0).to_numpy()) if use_aux else (lambda f: None)
            model = PMNet(cfg["backbone"], len(AUX) if use_aux else 0, pretrained=(init == "imagenet")).to(device)
            if init == "pretrained":
                model.backbone.load_state_dict(torch.load(ckpt, map_location=device)["backbone"])
            ds_tr = CachedImages(cache, f_tr.row.to_numpy(), f_tr.log_pm25.to_numpy(), aux(f_tr), True, cfg["augment"], cfg["image_size"])
            w = 1.0 / f_tr.groupby("gkey").gkey.transform("size").to_numpy()
            sampler = WeightedRandomSampler(w, num_samples=len(tr_g) * p["samples_per_group"], replacement=True)
            loader = DataLoader(ds_tr, batch_size=p["batch_size"], sampler=sampler, num_workers=cfg["num_workers"], persistent_workers=True, drop_last=True)
            groups = [{"params": model.backbone.parameters(), "lr": p["backbone_lr"], "weight_decay": p["weight_decay"]},
                      {"params": model.head.parameters(), "lr": p["head_lr"], "weight_decay": p["weight_decay"]}]
            t = time.time()
            train_model(model, loader, p["epochs"], groups, device, cfg["precision"])
            preds = {}
            for split, ff in (("tr", f_tr), ("va", f_va)):
                ds = CachedImages(cache, ff.row.to_numpy(), ff.log_pm25.to_numpy(), aux(ff), False, cfg["augment"], cfg["image_size"])
                lp = predict(model, DataLoader(ds, batch_size=128, num_workers=cfg["num_workers"]), device, cfg["precision"])
                preds[split] = pd.Series(lp).groupby(ff.gkey.to_numpy()).mean()
            factor = smear(tr_g.set_index("gkey").log_pm25.loc[preds["tr"].index].to_numpy(), preds["tr"].to_numpy())
            res[name] = to_ugm3(preds["va"].loc[res.gkey].to_numpy(), factor)
            pd.DataFrame({"gkey": res.gkey, "pred_ugm3": res[name]}).to_csv(done.with_suffix(".tmp"), index=False)
            done.with_suffix(".tmp").replace(done)   # written whole or not at all
            print(f"  fold {k} {name}: {time.time() - t:.0f}s, val MAE {np.abs(res[name] - res.pm25).mean():.2f} (weather {np.abs(res.weather_xgb - res.pm25).mean():.2f})")
            del model
            torch.cuda.empty_cache() if device.type == "cuda" else None
        out_rows.append(res)
    oof = pd.concat(out_rows, ignore_index=True)
    models = ["month_hour_mean", "weather_xgb"] + [f"cnn_{i}_{x}" for i, x in variants]
    results = {"all": {m: scores(oof.pm25, oof[m]) for m in models}}
    oof["resolution"] = np.where(oof.tier == "W", "daily (W)", "sub-daily (A-L)")
    for col in ["resolution", "source", "mount", "fold"]:
        results[col] = {str(v): {m: scores(s.pm25, s[m]) for m in models} for v, s in oof.groupby(col, observed=True) if len(s) >= 5}
    seed, glass = base["seed"], oof["mount"].isin(["handheld", "outside"])
    contrasts = {}
    for i, x in variants:
        n = f"cnn_{i}_{x}"
        ref = "weather_xgb" if x == "photo_weather" else "month_hour_mean"
        contrasts[f"{n}: {ref} - cnn"] = day_bootstrap(oof, ref, n, seed=seed)
        if x == "photo_weather":
            contrasts[f"{n}: glass-free only"] = day_bootstrap(oof, ref, n, glass, seed=seed)
        else:
            contrasts[f"{n}: weather_xgb - cnn (photo alone vs weather)"] = day_bootstrap(oof, "weather_xgb", n, seed=seed)
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(cfg["_config_path"], out / "config.yaml")
    oof.drop(columns="gkey").to_csv(out / "oof_predictions.csv", index=False)
    pre = torch.load(ckpt, map_location="cpu")["monitor"] if ckpt.exists() else None
    (out / "metrics.json").write_text(json.dumps({"git_commit": git_commit(), "seed": cfg["seed"], "groups": len(g),
        "frames": len(frames), "pretraining_monitor": pre, "results": results, "comparisons_day_bootstrap": contrasts},
        indent=2, default=str), encoding="utf-8")
    print(f"\n{'model':32s} {'MAE':>6s} {'RMSE':>6s} {'R2':>6s} {'rho':>6s}   (out-of-fold, n={len(oof)})")
    for m, s in results["all"].items():
        print(f"{m:32s} {s['mae']:6.2f} {s['rmse']:6.2f} {s['r2']:6.3f} {s['spearman']:6.3f}")
    print("\nMAE difference, 95% day-bootstrap interval (positive = CNN better):")
    for name, c in contrasts.items():
        print(f"  {name:58s} {c['mae_difference']:6.2f}  [{c['ci95'][0]:.2f}, {c['ci95'][1]:.2f}]  {'real' if c['excludes_zero'] else 'not established'}")
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Pretrain and fine-tune a CNN for PM2.5.")
    ap.add_argument("command", choices=["cache", "pretrain", "cv"])
    ap.add_argument("--config", default="configs/finetune.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    cfg["_config_path"] = a.config
    {"cache": cmd_cache, "pretrain": cmd_pretrain, "cv": cmd_cv}[a.command](cfg)


if __name__ == "__main__":
    main()
