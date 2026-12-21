"""Generate 4,000 geometry-locked product views across all 1,000 SKUs (4 views/SKU)
using the 1K fine-tuned refiner.pt + PrintDecoder.

Applies our MVP finding:
  - strength = 0.80 for Easy & Volume SKUs (stronger shelf lighting adaptation)
  - strength = 0.55 for Flavor SKUs (gentler color cast to preserve subtle scent label hue!)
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
from voldec.diffusion.sim_compose import compose_on_shelf, compose_on_shelf_v2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/datadrive/haoyu/VolDec"))
    ap.add_argument("--checkpoint", type=Path, default=Path("/datadrive/haoyu/VolDec/results/1k/diffusion/fit/refiner.pt"))
    ap.add_argument("--out-dir", type=Path, default=None, help="Output dir for generated views (default data/mvp1000/diffusion_ft)")
    ap.add_argument("--grid-out", type=Path, default=None, help="Output path for visual comparison grid")
    ap.add_argument("--v2-compose", action="store_true", help="Use diverse pose/perspective/lighting/glare compositor v2")
    ap.add_argument("--weights", type=Path, default=Path("/datadrive/haoyu/VolDec/third_party/train-product-diffusion/assets/weights"))
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--views-per-sku", type=int, default=4)
    ap.add_argument("--out-size", type=int, default=256)
    ap.add_argument("--diff-size", type=int, default=192, help="Native resolution passed into ConditionalDiffusion + PrintDecoder")
    ap.add_argument("--strength-vol", type=float, default=0.80)
    ap.add_argument("--strength-flavor", type=float, default=0.55)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--deadline-epoch", type=float, default=0.0)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data_dir = args.root / "data" / "mvp1000"
    ft_dir = args.out_dir if args.out_dir is not None else (data_dir / "diffusion_ft")
    ft_dir.mkdir(parents=True, exist_ok=True)

    with open(data_dir / "skus.csv", encoding="utf-8") as f:
        skus = list(csv.DictReader(f))
    first_crop = {}
    with open(data_dir / "train_crops.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["product_id"] not in first_crop:
                first_crop[r["product_id"]] = r["local_path"]

    shelves = sorted(Path("/datadrive/haoyu/tranSynthPOSM/posm_pipeline/assets/shelves").glob("*.jpg"))
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    net = ConditionalDiffusion(state["config"], root=args.weights, context=state["adapter"]["context"]).to(device).eval()
    net.load_adapter(state["adapter"])
    net.requires_grad_(False)
    dec = PrintDecoder().to(device).eval().requires_grad_(False)
    dec.load_state_dict(state["decoder"])

    t0 = time.time()
    n_done = 0
    for idx, s in enumerate(skus):
        if args.deadline_epoch > 0 and time.time() > args.deadline_epoch:
            print("Deadline reached during 1K diffusion generation; stopping.")
            break
        sid = s["sku_id"]
        strength = args.strength_flavor if s["slice"] == "flavor" else args.strength_vol
        out_sku_dir = ft_dir / sid
        out_sku_dir.mkdir(parents=True, exist_ok=True)
        # Skip if already generated
        if len(list(out_sku_dir.glob("ft_*.jpg"))) >= args.views_per_sku:
            n_done += args.views_per_sku
            continue
        cat_img = Image.open(s["primary_catalog_path"]).convert("RGB")
        sources_hi, masks_hi, x192_list, seeds = [], [], [], []
        for j in range(args.views_per_sku):
            seed = int(args.seed * 1000 + idx * 37 + j)
            rng = np.random.default_rng(seed)
            bg = Image.open(shelves[int(rng.integers(len(shelves)))]).convert("RGB")
            if args.v2_compose:
                sim_pil, mask_pil, _ = compose_on_shelf_v2(
                    cat_img, bg, out_size=args.out_size, rng=rng, is_flavor=(s["slice"] == "flavor")
                )
            else:
                sim_pil, mask_pil, _ = compose_on_shelf(cat_img, bg, out_size=args.out_size, rng=rng)
            src_hi = np.asarray(sim_pil, dtype=np.float32)
            msk_hi = np.asarray(mask_pil, dtype=np.float32) / 255.0
            if args.diff_size != args.out_size:
                src_d = cv2.resize(src_hi, (args.diff_size, args.diff_size), interpolation=cv2.INTER_AREA if args.diff_size < args.out_size else cv2.INTER_CUBIC)
            else:
                src_d = src_hi
            x192_list.append(torch.from_numpy(src_d).permute(2, 0, 1) / 127.5 - 1.0)
            sources_hi.append(src_hi)
            masks_hi.append(msk_hi)
            seeds.append(seed)
        x_t = torch.stack(x192_list, dim=0).to(device)
        amp_dt = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        with torch.inference_mode():
            with torch.autocast("cuda", dtype=amp_dt):
                diff = dec(x_t, net.sample(x_t, seeds, detail=True))
        deltas = diff.float().permute(0, 2, 3, 1).cpu().numpy() * 127.5
        for j in range(args.views_per_sku):
            if args.diff_size != args.out_size:
                delta_hi = cv2.resize(deltas[j], (args.out_size, args.out_size), interpolation=cv2.INTER_CUBIC)
            else:
                delta_hi = deltas[j]
            photo = (sources_hi[j] + delta_hi * masks_hi[j][:, :, None] * strength).clip(0, 255).round().astype(np.uint8)
            Image.fromarray(photo).save(out_sku_dir / f"ft_{j:02d}.jpg", quality=92)
            n_done += 1
        if (idx + 1) % 200 == 0 or (idx + 1) == len(skus):
            print(f"  1K FT-diff progress: {idx+1}/{len(skus)} SKUs ({n_done} images, {time.time()-t0:.1f}s)", flush=True)

    # Render diagnostic grid (new non-seed SKUs: 4 Easy, 4 Volume, 4 Flavor)
    chosen = (
        [s for s in skus if s["slice"] == "easy" and s["is_seed100"] == "0"][:4]
        + [s for s in skus if s["slice"] == "volume" and s["is_seed100"] == "0"][:4]
        + [s for s in skus if s["slice"] == "flavor" and s["is_seed100"] == "0"][:4]
    )
    cell, pad = 128, 6
    n_views_show = min(4, args.views_per_sku) if args.v2_compose else min(2, args.views_per_sku)
    headers = ["Catalog"] + [f"FT-Diff-v2 #{j}" if args.v2_compose else f"FT-Diff #{j}" for j in range(n_views_show)] + ["Real Crop"]
    W = 240 + len(headers) * (cell + pad) + 12
    H = 34 + len(chosen) * (cell + pad) + 12
    canvas = Image.new("RGB", (W, H), (250, 250, 252))
    draw = ImageDraw.Draw(canvas)
    for ci, htxt in enumerate(headers):
        draw.text((246 + ci * (cell + pad), 10), htxt, fill=(20, 40, 80))
    for ri, s in enumerate(chosen):
        sid = s["sku_id"]
        y = 34 + ri * (cell + pad)
        st = args.strength_flavor if s["slice"] == "flavor" else args.strength_vol
        draw.text((8, y + 14), f"{sid} [{s['slice']}|s={st}]\n{s['routing_type']}\n{s['sku_name'][:28]}\n{s['sku_name'][28:56]}", fill=(20, 20, 20))
        paths = (
            [s["primary_catalog_path"]]
            + [str(ft_dir / sid / f"ft_{j:02d}.jpg") for j in range(n_views_show)]
            + [first_crop.get(sid, s["primary_catalog_path"])]
        )
        for ci, p in enumerate(paths):
            x = 240 + ci * (cell + pad)
            if Path(p).exists():
                im = Image.open(p).convert("RGB")
                im.thumbnail((cell, cell), Image.BICUBIC)
                tile = Image.new("RGB", (cell, cell), (255, 255, 255))
                tile.paste(im, ((cell - im.width) // 2, (cell - im.height) // 2))
                canvas.paste(tile, (x, y))
            draw.rectangle([x, y, x + cell - 1, y + cell - 1], outline=(180, 185, 195), width=1)
    out_grid = args.grid_out if args.grid_out is not None else (args.root / "results" / "1k" / "figures" / "diffusion_1k_grid.png")
    out_grid.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_grid, quality=92)
    print(f"Saved {out_grid}")


if __name__ == "__main__":
    main()
