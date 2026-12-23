"""Standalone CLI: Generate realistic 384x384 shelf/production-line photos from white-bg product images.

Supports two input modes:
  1. Standalone files: --input-image img.jpg OR --input-dir /path/to/white_bg_dir
  2. OmniSKU-120K catalog: --omnisku-dir /datadrive/haoyu/VolDec/data/omnisku120k --sku-ids id1,id2
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = Path(__file__).resolve().parents[1]
DIFF_SCRIPTS = str(ROOT / "third_party" / "train-product-diffusion" / "scripts")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if DIFF_SCRIPTS not in sys.path:
    sys.path.insert(0, DIFF_SCRIPTS)

from product_model import ConditionalDiffusion, PrintDecoder  # noqa: E402
from voldec.data.omnisku_index import TarShardReader, crop_content_box, load_omnisku_index  # noqa: E402
from voldec.diffusion.sim_compose import compose_on_shelf_v2  # noqa: E402


def pick_best_gpu() -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    best_i, best_free = 0, -1
    for i in range(torch.cuda.device_count()):
        free_b, _ = torch.cuda.mem_get_info(i)
        if free_b > best_free:
            best_free = free_b
            best_i = i
    return torch.device(f"cuda:{best_i}")


def load_refiner(ckpt_path: Path, weights_dir: Path, device: torch.device):
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    net = ConditionalDiffusion(
        state["config"], root=weights_dir, context=state["adapter"]["context"]
    ).to(device).eval()
    net.load_adapter(state["adapter"])
    net.requires_grad_(False)
    dec = PrintDecoder().to(device).eval().requires_grad_(False)
    if "decoder" not in state:
        raise KeyError(f"Checkpoint missing calibrated PrintDecoder weights: {ckpt_path}")
    dec.load_state_dict(state["decoder"])
    return net, dec


@torch.inference_mode()
def generate_views(
    cat_img: Image.Image,
    shelves: list[Path],
    net: ConditionalDiffusion,
    dec: PrintDecoder,
    device: torch.device,
    *,
    views: int = 4,
    out_size: int = 384,
    strength: float = 0.80,
    is_flavor: bool = False,
    seed_base: int = 42,
) -> tuple[list[Image.Image], list[Image.Image]]:
    sim_pils, src_arrs, masks, x_list, seeds = [], [], [], [], []
    for j in range(views):
        seed = int(seed_base + j)
        rng = np.random.default_rng(seed)
        bg = Image.open(shelves[int(rng.integers(len(shelves)))]).convert("RGB")
        sim_pil, _, alpha_canvas = compose_on_shelf_v2(
            cat_img, bg, out_size=out_size, rng=rng, is_flavor=is_flavor
        )
        src_hi = np.asarray(sim_pil, dtype=np.float32)
        # Match registered training mask domain: refine visible product surface (alpha_canvas).
        msk_hi = np.clip(alpha_canvas, 0.0, 1.0).astype(np.float32)
        x_list.append(torch.from_numpy(src_hi).permute(2, 0, 1) / 127.5 - 1.0)
        sim_pils.append(sim_pil)
        src_arrs.append(src_hi)
        masks.append(msk_hi)
        seeds.append(seed)

    x_t = torch.stack(x_list, dim=0).to(device)
    amp_dt = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.autocast(device_type=device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
        delta = dec(x_t, net.sample(x_t, seeds, detail=True))
    deltas = delta.float().permute(0, 2, 3, 1).cpu().numpy() * 127.5

    out_pils = []
    for j in range(views):
        photo = (src_arrs[j] + deltas[j] * masks[j][:, :, None] * strength).clip(0, 255).round().astype(np.uint8)
        out_pils.append(Image.fromarray(photo))
    return sim_pils, out_pils


def save_grid(rows: list[tuple[str, Image.Image, Image.Image, list[Image.Image]]], out_path: Path, cell: int = 192):
    pad = 6
    n_views = len(rows[0][3])
    headers = ["Catalog", "Sim #0"] + [f"Diff #{j}" for j in range(n_views)]
    w = 180 + len(headers) * (cell + pad) + 12
    h = 32 + len(rows) * (cell + pad) + 12
    canvas = Image.new("RGB", (w, h), (250, 250, 252))
    draw = ImageDraw.Draw(canvas)
    for ci, txt in enumerate(headers):
        draw.text((186 + ci * (cell + pad), 8), txt, fill=(20, 40, 80))
    for ri, (label, cat_im, sim0, gen_list) in enumerate(rows):
        y = 32 + ri * (cell + pad)
        draw.text((8, y + 18), label[:26], fill=(20, 20, 20))
        for ci, im in enumerate([cat_im, sim0] + gen_list):
            t = im.copy()
            t.thumbnail((cell, cell), Image.BICUBIC)
            tile = Image.new("RGB", (cell, cell), (255, 255, 255))
            tile.paste(t, ((cell - t.width) // 2, (cell - t.height) // 2))
            x = 180 + ci * (cell + pad)
            canvas.paste(tile, (x, y))
            draw.rectangle([x, y, x + cell - 1, y + cell - 1], outline=(185, 190, 200), width=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, default=Path("/datadrive/haoyu/VolDec/results/omnisku120k/diffusion/fit/refiner_384_with_decoder.pt"))
    ap.add_argument("--weights", type=Path, default=Path("/datadrive/haoyu/VolDec/third_party/train-product-diffusion/assets/weights"))
    ap.add_argument("--shelves-dir", type=Path, default=Path("/datadrive/haoyu/tranSynthPOSM/posm_pipeline/assets/shelves"))
    ap.add_argument("--input-image", type=Path, default=None)
    ap.add_argument("--input-dir", type=Path, default=None)
    ap.add_argument("--omnisku-dir", type=Path, default=None)
    ap.add_argument("--sku-ids", type=str, default=None, help="Comma-separated SKU IDs for --omnisku-dir")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--grid-out", type=Path, default=None)
    ap.add_argument("--views", type=int, default=4)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--strength", type=float, default=None, help="Override strength (default 0.80, or 0.55 with --flavor)")
    ap.add_argument("--flavor", action="store_true", help="Gentler lighting/hue shift for flavor-sensitive packaging")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    shelves = sorted(args.shelves_dir.glob("*.jpg"))
    if not shelves:
        raise FileNotFoundError(f"No shelf background JPGs found in {args.shelves_dir}")

    items: list[tuple[str, Image.Image, bool]] = []
    if args.input_image is not None:
        items.append((args.input_image.stem, Image.open(args.input_image).convert("RGB"), args.flavor))
    elif args.input_dir is not None:
        for p in sorted(args.input_dir.iterdir()):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                items.append((p.stem, Image.open(p).convert("RGB"), args.flavor))
    elif args.omnisku_dir is not None and args.sku_ids:
        idx = load_omnisku_index(args.omnisku_dir)
        cat_map = idx.get_all_catalog_map()
        reader = TarShardReader(args.omnisku_dir)
        for sid in [s.strip() for s in args.sku_ids.split(",") if s.strip()]:
            if sid not in cat_map:
                raise KeyError(f"SKU not found in catalog_white: {sid}")
            rec = cat_map[sid]
            cat_384 = reader.read_rec(rec)
            cat_body, _ = crop_content_box(cat_384, rec["content_box"])
            is_flv = args.flavor or (rec["cluster_type"] == "Flavor-Confused")
            items.append((sid, cat_body, is_flv))
    else:
        raise ValueError("Provide --input-image, --input-dir, or (--omnisku-dir + --sku-ids)")

    device = pick_best_gpu() if args.device == "auto" else torch.device(args.device)
    net, dec = load_refiner(args.checkpoint, args.weights, device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    grid_rows = []
    for i, (label, cat_im, is_flv) in enumerate(items):
        st = args.strength if args.strength is not None else (0.55 if is_flv else 0.80)
        sim_pils, gen_pils = generate_views(
            cat_im,
            shelves,
            net,
            dec,
            device,
            views=args.views,
            out_size=args.size,
            strength=st,
            is_flavor=is_flv,
            seed_base=args.seed * 1000 + i * 37,
        )
        sub = args.out_dir / label
        sub.mkdir(parents=True, exist_ok=True)
        for j, im in enumerate(gen_pils):
            im.save(sub / f"diff_{j:02d}.jpg", quality=92)
        if args.grid_out is not None and len(grid_rows) < 24:
            grid_rows.append((f"{label}\ns={st:.2f}", cat_im, sim_pils[0], gen_pils))
        print(f"[infer] {label}: saved {len(gen_pils)} views -> {sub} (strength={st:.2f})", flush=True)

    if args.grid_out is not None and grid_rows:
        save_grid(grid_rows, args.grid_out)
        print(f"[infer] saved grid -> {args.grid_out}", flush=True)


if __name__ == "__main__":
    main()
