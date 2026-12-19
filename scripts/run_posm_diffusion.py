"""Test existing POSM diffusion weights (posm_pipeline/assets/model.pt) zero-shot
on our 100-SKU MVP products using the EXACT faithful PrintDecoder + detail=True path.

Generates:
1. Geometry-locked shelf composites: data/mvp100/diffusion_sim/{sku_id}/sim_{j}.jpg
2. POSM-diffused images: data/mvp100/diffusion_posm/{sku_id}/posm_{j}.jpg
3. Comparison grid: results/figures/diffusion_posm_zeroshot_grid.png
"""

import argparse
import csv
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, "/datadrive/haoyu/tranSynthPOSM/posm_pipeline")

from posm_gen.diffusion import ConditionalDiffusion
from posm_gen.print_decoder import PrintDecoder
from voldec.diffusion.sim_compose import compose_on_shelf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/datadrive/haoyu/VolDec"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--views-per-sku", type=int, default=4)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--strength", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--deadline-epoch", type=float, default=0.0)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data_dir = args.root / "data" / "mvp100"
    sim_dir = data_dir / "diffusion_sim"
    posm_dir = data_dir / "diffusion_posm"
    sim_dir.mkdir(parents=True, exist_ok=True)
    posm_dir.mkdir(parents=True, exist_ok=True)

    with open(data_dir / "skus.csv", encoding="utf-8") as f:
        skus = list(csv.DictReader(f))
    with open(data_dir / "train_crops.csv", encoding="utf-8") as f:
        tr_rows = list(csv.DictReader(f))
    first_crop = {}
    for r in tr_rows:
        if r["product_id"] not in first_crop:
            first_crop[r["product_id"]] = r["local_path"]

    assets = Path("/datadrive/haoyu/tranSynthPOSM/posm_pipeline/assets")
    shelves = sorted((assets / "shelves").glob("*.jpg"))
    print(f"Loaded {len(shelves)} real shelf backgrounds from {assets/'shelves'}")

    ckpt_path = assets / "model.pt"
    bundle = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = {"diffusion": {"rank": 8, "denoise": [300, 190, 80]}}
    model = ConditionalDiffusion(cfg, assets, bundle["adapter"]["context"]).to(device).eval()
    model.load_adapter(bundle["adapter"])
    model.requires_grad_(False)
    decoder = PrintDecoder().to(device).eval().requires_grad_(False)
    decoder.load_state_dict(bundle["decoder"])
    print(f"Loaded POSM ConditionalDiffusion + PrintDecoder on {device} (strength={args.strength})")

    t0 = time.time()
    n_done = 0
    for idx, s in enumerate(skus):
        if args.deadline_epoch > 0 and time.time() > args.deadline_epoch:
            print("Deadline reached during POSM diffusion generation; stopping.")
            break
        sid = s["sku_id"]
        cat_img = Image.open(s["primary_catalog_path"]).convert("RGB")
        (sim_dir / sid).mkdir(parents=True, exist_ok=True)
        (posm_dir / sid).mkdir(parents=True, exist_ok=True)

        sim_batch, mask_batch, seeds = [], [], []
        for j in range(args.views_per_sku):
            seed = int(args.seed * 1000 + idx * 17 + j)
            rng = np.random.default_rng(seed)
            bg = Image.open(shelves[int(rng.integers(len(shelves)))]).convert("RGB")
            sim_pil, mask_pil, _ = compose_on_shelf(cat_img, bg, out_size=args.size, rng=rng)
            sim_pil.save(sim_dir / sid / f"sim_{j:02d}.jpg", quality=92)
            arr = np.asarray(sim_pil, dtype=np.float32) / 127.5 - 1.0
            msk = (np.asarray(mask_pil, dtype=np.float32) / 255.0)[None, :, :]
            sim_batch.append(torch.from_numpy(arr).permute(2, 0, 1))
            mask_batch.append(torch.from_numpy(msk))
            seeds.append(seed)

        src = torch.stack(sim_batch, dim=0).to(device)
        msk_t = torch.stack(mask_batch, dim=0).to(device)
        with torch.inference_mode():
            with torch.autocast("cuda", dtype=torch.float16):
                raw_delta = model.sample(src, seeds, detail=True)
                diff = decoder(src, raw_delta)
            out = (src + args.strength * diff.float() * msk_t).clamp(-1.0, 1.0)
        out_np = ((out.permute(0, 2, 3, 1).cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        for j in range(args.views_per_sku):
            Image.fromarray(out_np[j]).save(posm_dir / sid / f"posm_{j:02d}.jpg", quality=92)
            n_done += 1

        if (idx + 1) % 20 == 0 or (idx + 1) == len(skus):
            print(f"  POSM zero-shot progress: {idx+1}/{len(skus)} SKUs ({n_done} images, {time.time()-t0:.1f}s)")

    # Build diagnostic visual grid
    chosen = (
        [s for s in skus if s["slice"] == "easy"][:5]
        + [s for s in skus if s["slice"] == "volume"][:5]
        + [s for s in skus if s["slice"] == "flavor"][:5]
    )
    cell = 144
    pad = 6
    headers = ["Catalog", "Shelf Sim", "POSM+Dec #0", "POSM+Dec #1", "Real Crop"]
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
            str(posm_dir / sid / "posm_01.jpg"),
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
    out_grid = args.root / "results" / "figures" / "diffusion_posm_zeroshot_grid.png"
    out_grid.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_grid, quality=92)
    print(f"Saved POSM+PrintDecoder zero-shot grid to {out_grid}")


if __name__ == "__main__":
    main()
