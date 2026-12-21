"""View-distance score per image: how much of the scene is far away (D100).

Why: haze changes how a scene looks only over distance (Koschmieder: contrast falls as
exp(-beta * d)). A photo of walls 10 m away carries almost no PM2.5 signal; a photo with a
distant ridge or skyline does. This score lets models be judged by view distance.

How: CLIP (ViT-B/32) compares each image with two "far" and two "near" descriptions;
`view_far` is the softmax probability mass on the far ones (0 = closed-in street, 1 = open
vista). A zero-shot score, not a measured distance: checked by eye on contact sheets, where
narrow streets sat near 0 and mountain/skyline views near 1, with a noisy middle.

Run:  python -m src.features.view_distance --config configs/view_distance.yaml [--limit N]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd
import torch
import yaml
from PIL import Image, ImageOps


def far_probability(logits: torch.Tensor, n_far: int) -> float:
    """Softmax mass on the first n_far prompts."""
    return float(logits.softmax(-1)[:n_far].sum())


def main() -> None:
    from transformers import CLIPModel, CLIPProcessor

    from src.models.finetune import pick_device
    ap = argparse.ArgumentParser(description="CLIP view-distance score per image.")
    ap.add_argument("--config", default="configs/view_distance.yaml")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    imgs = pd.read_csv(cfg["images_from"], dtype={"image_id": str})[["image_id", "dataset", "path"]]
    if a.limit:
        imgs = imgs.head(a.limit)
    device = pick_device()
    model = CLIPModel.from_pretrained(cfg["model"]).to(device).eval()
    proc = CLIPProcessor.from_pretrained(cfg["model"])
    prompts = cfg["far_prompts"] + cfg["near_prompts"]
    print(f"{len(imgs):,} images on {device}")
    out = Path(cfg["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "dataset", "view_far"])
        w.writeheader()
        for i, r in enumerate(imgs.itertuples(index=False)):
            with Image.open(r.path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
            x = proc(text=prompts, images=im, return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                logits = model(**x).logits_per_image[0].float().cpu()
            w.writerow({"image_id": r.image_id, "dataset": r.dataset,
                        "view_far": f"{far_probability(logits, len(cfg['far_prompts'])):.4f}"})
            if (i + 1) % 1000 == 0:
                print(f"  {i + 1:,}/{len(imgs):,}")
    print("wrote", out)


if __name__ == "__main__":
    main()
