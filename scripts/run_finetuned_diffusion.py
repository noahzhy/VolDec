"""Generate geometry-locked product views using the fine-tuned product diffusion refiner
(third_party/train-product-diffusion/scripts/product.py refiner.pt) with PrintDecoder + detail=True
(EXACT match to product.py lines 182-206!).

Generates views_per_sku images into data/mvp100/diffusion_ft/{sku_id}/ft_{j:02d}.jpg
and builds a 5-column comparison grid:
  Catalog | Shelf Sim | POSM+Dec Zero-Shot | FT Product-Diff | Real Crop
"""

import argparse
import csv
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, "/datadrive/haoyu/VolDec/third_party/train-product-diffusion/scripts")

from product_model import ConditionalDiffusion, PrintDecoder
from voldec.diffusion.sim_compose import compose_on_shelf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/datadrive/haoyu/VolDec"))
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--weights", type=Path, default=Path("/datadrive/haoyu/VolDec/third_party/train-product-diffusion/assets/weights"))
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--views-per-sku", type=int, default=8)
    ap.add_argument("--out-size", type=int, default=256)
    ap.add_argument("--strength", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--deadline-epoch", type=float, default=0.0)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data_dir = args.root / "data" / "mvp100"
    ft_dir = data_dir / "diffusion_ft"
    sim_dir = data_dir / "diffusion_sim"
    posm_dir = data_dir / "diffusion_posm"
    ft_dir.mkdir(parents=True, exist_ok=True)

    with open(data_dir / "skus.csv", encoding="utf-8") as f:
        skus = list(csv.DictReader(f))
    with open(data_dir / "train_crops.csv", encoding="utf-8") as f:
        tr_rows = list(csv.DictReader(f))
    first_crop = {}
    for r in tr_rows:
        if r["product_id"] not in first_crop:
            first_crop[r["product_id"]] = r["local_path"]

    shelves = sorted(Path("/datadrive/haoyu/tranSynthPOSM/posm_pipeline/assets/shelves").glob("*.jpg"))
    print(f"Loading fine-tuned refiner + PrintDecoder from {args.checkpoint} on {device}...")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "decoder" not in state:
        raise ValueError("Checkpoint missing calibrated PrintDecoder!")
    net = ConditionalDiffusion(
        state["config"], root=args.weights, context=state["adapter"]["context"]
    ).to(device).eval()
    net.load_adapter(state["adapter"])
    net.requires_grad_(False)
    dec = PrintDecoder().to(device).eval().requires_grad_(False)
    dec.load_state_dict(state["decoder"])

    t0 = time.time()
    n_done = 0
    for idx, s in enumerate(skus):
        if args.deadline_epoch > 0 and time.time() > args.deadline_epoch:
            print("Deadline reached during FT diffusion generation; stopping.")
            break
        sid = s["sku_id"]
        cat_img = Image.open(s["primary_catalog_path"]).convert("RGB")
        (ft_dir / sid).mkdir(parents=True, exist_ok=True)

        sources_hi, masks_hi, x192_list, seeds = [], [], [], []
        for j in range(args.views_per_sku):
            seed = int(args.seed * 1000 + idx * 31 + j)
            rng = np.random.default_rng(seed)
            bg = Image.open(shelves[int(rng.integers(len(shelves)))]).convert("RGB")
            sim_pil, mask_pil, _ = compose_on_shelf(cat_img, bg, out_size=args.out_size, rng=rng)
            src_hi = np.asarray(sim_pil, dtype=np.float32)  # RGB [0, 255]
            msk_hi = np.asarray(mask_pil, dtype=np.float32) / 255.0  # [0, 1]
            src_192 = cv2.resize(src_hi, (192, 192), interpolation=cv2.INTER_AREA)
            x192_list.append(torch.from_numpy(src_192).permute(2, 0, 1) / 127.5 - 1.0)
            sources_hi.append(src_hi)
            masks_hi.append(msk_hi)
            seeds.append(seed)

        x_t = torch.stack(x192_list, dim=0).to(device)
        with torch.inference_mode():
            with torch.autocast("cuda", dtype=torch.float16):
                diff = dec(x_t, net.sample(x_t, seeds, detail=True))
        if not torch.isfinite(diff).all():
            raise ValueError(f"Nonfinite output for SKU {sid}")
        deltas = diff.float().permute(0, 2, 3, 1).cpu().numpy() * 127.5

        for j in range(args.views_per_sku):
            delta_hi = cv2.resize(deltas[j], (args.out_size, args.out_size), interpolation=cv2.INTER_CUBIC)
            photo = sources_hi[j] + delta_hi * masks_hi[j][:, :, None] * args.strength
            photo_u8 = photo.clip(0, 255).round().astype(np.uint8)
            Image.fromarray(photo_u8).save(ft_dir / sid / f"ft_{j:02d}.jpg", quality=92)
            n_done += 1

        if (idx + 1) % 20 == 0 or (idx + 1) == len(skus):
            print(f"  FT diffusion progress: {idx+1}/{len(skus)} SKUs ({n_done} images, {time.time()-t0:.1f}s)")

    # Build 5-column comparison grid: Catalog | Shelf Sim | POSM+Dec Zero-Shot | FT Product-Diff | Real Crop
    chosen = (
        [s for s in skus if s["slice"] == "easy"][:5]
        + [s for s in skus if s["slice"] == "volume"][:5]
        + [s for s in skus if s["slice"] == "flavor"][:5]
    )
    cell = 144
    pad = 6
    headers = ["Catalog", "Shelf Sim", "POSM+Dec Zero-Shot", "FT Product-Diff", "Real Crop"]
    W = 240 + len(headers) * (cell + pad) + 12
    H = 34 + len(chosen) * (cell + pad) + 12
    canvas = Image.new("RGB", (W, H), (250, 250, 252))
    draw = ImageDraw.Draw(canvas)
    for ci, htxt in enumerate(headers):
        draw.text((246 + ci * (cell + pad), 10), htxt, fill=(20, 40, 80))
    for ri, s in enumerate(chosen):
        sid = s["sku_id"]
        y = 34 + ri * (cell + pad)
        draw.text((8, y + 18), f"{sid} [{s['slice']}]\n{s['routing_type']}\n{s['sku_name'][:28]}\n{s['sku_name'][28:56]}", fill=(20, 20, 20))
        paths = [
            s["primary_catalog_path"],
            str(sim_dir / sid / "sim_00.jpg"),
            str(posm_dir / sid / "posm_00.jpg"),
            str(ft_dir / sid / "ft_00.jpg"),
            first_crop.get(sid, s["primary_catalog_path"]),
        ]
        for ci, p in enumerate(paths):
            x = 240 + ci * (cell + pad)
            if Path(p).exists():
                im = Image.open(p).convert("RGB")
                im.thumbnail((cell, cell), Image.BICUBIC)
                tile = Image.new("RGB", (cell, cell), (255, 255, 255))
                tile.paste(im, ((cell - im.width) // 2, (cell - im.height) // 2))
                canvas.paste(tile, (x, y))
            draw.rectangle([x, y, x + cell - 1, y + cell - 1], outline=(180, 185, 195), width=1)
    out_grid = args.root / "results" / "figures" / "diffusion_comparison_grid.png"
    out_grid.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_grid, quality=92)
    print(f"Saved 5-col diffusion comparison grid to {out_grid}")


if __name__ == "__main__":
    main()
