"""Frozen pretrained image embeddings, one vector per image (CNN/ViT step; D80).

A pretrained network has already learned, from millions of other photos, to turn an image
into a list of numbers ("embedding") that describes what it looks like: textures, colours,
edges, how washed-out it is. Nothing is trained here: each backbone looks at each photo once
and its pooled output (before the classification layer) is saved. A small model trained on
OUR labels then learns which of those numbers track PM2.5 (src/models/embedding_models.py).

Choices:
- The WHOLE image is resized to a square, not centre-cropped: a crop would cut the sky off
  portrait iPhone photos, and the sky is where haze shows most.
- EXIF rotation is applied, as in the haze features.
- The GPU with the most memory is used. On this machine device 0 is the CPU's built-in
  graphics (gfx1036) and device 1 the RX 9070 XT (gfx1201); kernels built for one fail on
  the other ("invalid kernel file"), so the choice is made explicitly, never left to default.

Run:  python -m src.features.embeddings --config configs/embeddings.yaml [--backbone NAME] [--limit N]
Writes data/interim/embeddings/<backbone>.npz with `image_id` and `embedding` arrays.
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import yaml
from PIL import Image, ImageOps


def pick_device() -> torch.device:
    """The GPU with the most memory, else the CPU."""
    if not torch.cuda.is_available():
        return torch.device("cpu")
    best = max(range(torch.cuda.device_count()), key=lambda i: torch.cuda.get_device_properties(i).total_memory)
    return torch.device(f"cuda:{best}")


def load_image(path: str, size: int, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Upright RGB, whole frame squashed to size x size, normalised, channels first."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB").resize((size, size), Image.BICUBIC)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    return ((arr - mean) / std).transpose(2, 0, 1)


def embed(timm_name: str, paths: list[str], cfg: dict, device: torch.device) -> np.ndarray:
    model = timm.create_model(timm_name, pretrained=True, num_classes=0, img_size=cfg["image_size"]) \
        if "vit" in timm_name else timm.create_model(timm_name, pretrained=True, num_classes=0)
    model.eval().to(device)
    data_cfg = timm.data.resolve_data_config({}, model=model)
    mean = np.array(data_cfg["mean"], dtype=np.float32)
    std = np.array(data_cfg["std"], dtype=np.float32)
    size, bs = cfg["image_size"], cfg["batch_size"]
    out = []
    with ThreadPoolExecutor(cfg["workers"]) as pool, torch.inference_mode():
        for start in range(0, len(paths), bs):
            batch = list(pool.map(lambda p: load_image(p, size, mean, std), paths[start:start + bs]))
            x = torch.from_numpy(np.stack(batch)).to(device)
            out.append(model(x).float().cpu().numpy())
            done = min(start + bs, len(paths))
            if done % (bs * 10) == 0 or done == len(paths):
                print(f"  {done:,}/{len(paths):,}")
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Frozen pretrained image embeddings.")
    ap.add_argument("--config", default="configs/embeddings.yaml")
    ap.add_argument("--backbone", help="only this backbone (a key under `backbones`)")
    ap.add_argument("--limit", type=int, help="first N images only, for a trial run")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    images = pd.read_csv(cfg["images_from"], dtype={"image_id": str})[["image_id", "path"]]
    if a.limit:
        images = images.head(a.limit)
    device = pick_device()
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"device: {device} ({name}); images: {len(images):,}")
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, spec in cfg["backbones"].items():
        if a.backbone and key != a.backbone:
            continue
        t = time.time()
        print(f"{key} ({spec['timm_name']})")
        emb = embed(spec["timm_name"], images.path.tolist(), cfg, device)
        target = out_dir / f"{key}{'_trial' if a.limit else ''}.npz"
        np.savez_compressed(target, image_id=images.image_id.to_numpy().astype(str), embedding=emb.astype(np.float32),
                            timm_name=spec["timm_name"], image_size=cfg["image_size"])
        print(f"  -> {target}  shape {emb.shape}  {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
