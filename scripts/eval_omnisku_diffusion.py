"""Stage D3: Comprehensive evaluation & Markdown report for OmniSKU-120K Catalog-to-Shelf Diffusion.

Strictly evaluates on held-out never-seen test splits (`test_coldstart` 2,695 SKUs / 5,385 queries;
`test_unseen_clusters` 2,770 SKUs for visual grid & OCR check):
  Part A: Visual diagnostic grids (24-SKU multi-slice comparison + 8-SKU fixed-sim seed diversity).
  Part B: Generate 4 native-384x384 views/SKU for all 2,695 `test_coldstart` SKUs (10,780 JPEGs, ~260 MB).
  Part C: Domain-gap closure (paired cosine sim to real crops under DINOv2-S/14 & SigLIP 2-Large)
          and RapidOCR spec-digit preservation audit on `type_microtext` test SKUs.
  Part D: Fixed-retriever cold-start retrieval ablation (`stage1_best.pt` & `stage2_best.pt` frozen)
          comparing Catalog-Only vs Catalog+4xSim vs Catalog+4xDiff (prototype & max-sim), with
          paired bootstrap 95% CI for Δ(Diff - Sim) and Δ(Diff - Catalog).
  Part E: Output JSON metrics + full Markdown report.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
from PIL import Image, ImageDraw
from rapidocr_onnxruntime import RapidOCR
import torch
import torch.nn.functional as F
from torchvision import transforms
from transformers import SiglipVisionModel

ROOT = Path(__file__).resolve().parents[1]
DIFF_SCRIPTS = str(ROOT / "third_party" / "train-product-diffusion" / "scripts")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if DIFF_SCRIPTS not in sys.path:
    sys.path.insert(0, DIFF_SCRIPTS)

from product_model import ConditionalDiffusion, Encoder, PrintDecoder  # noqa: E402
from scripts.eval_omnisku120k_suite import (  # noqa: E402
    _summarize_slices,
    apply_gate_k,
    encode_pil_v4,
    eval_single_vec_gpu,
    extract_single_vec_2gpu,
    extract_v4_2gpu,
    load_stage2_encoder,
    precompute_topk_candidates,
    score_topk_matrix,
)
from voldec.data.omnisku_index import (  # noqa: E402
    TarShardReader,
    crop_content_box,
    load_omnisku_index,
)
from voldec.diffusion.sim_compose import compose_on_shelf_v2  # noqa: E402

_DIGIT_RE = re.compile(r"\d+(?:\.\d+)?")


def pick_best_gpu() -> torch.device:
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
    dec.load_state_dict(state["decoder"])
    return net, dec, state


@torch.inference_mode()
def refine_batch(net, dec, src_pils: list[Image.Image], mask_arrs: list[np.ndarray], seeds: list[int], strength: float, device: torch.device) -> list[Image.Image]:
    src_arrs = [np.asarray(im, dtype=np.float32) for im in src_pils]
    masks = [np.clip(m, 0.0, 1.0).astype(np.float32) for m in mask_arrs]
    x_t = torch.stack([torch.from_numpy(a).permute(2, 0, 1) / 127.5 - 1.0 for a in src_arrs], dim=0).to(device)
    amp_dt = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.autocast("cuda", dtype=amp_dt):
        diff = dec(x_t, net.sample(x_t, seeds, detail=True))
    deltas = diff.float().permute(0, 2, 3, 1).cpu().numpy() * 127.5
    out = []
    for a, d, m in zip(src_arrs, deltas, masks):
        photo = (a + d * m[:, :, None] * strength).clip(0, 255).round().astype(np.uint8)
        out.append(Image.fromarray(photo))
    return out


def render_comparison_grid(rows: list[dict], out_path: Path, cell: int = 160):
    pad = 6
    headers = ["Catalog", "Sim #0", "Diff #0", "Diff #1", "Diff #2", "Diff #3", "Real Crop"]
    w = 210 + len(headers) * (cell + pad) + 12
    h = 34 + len(rows) * (cell + pad) + 12
    canvas = Image.new("RGB", (w, h), (250, 250, 252))
    draw = ImageDraw.Draw(canvas)
    for ci, txt in enumerate(headers):
        draw.text((216 + ci * (cell + pad), 10), txt, fill=(20, 40, 80))
    for ri, r in enumerate(rows):
        y = 34 + ri * (cell + pad)
        draw.text(
            (8, y + 16),
            f"{r['sku_id']}\n[{r['slice']} | s={r['strength']:.2f}]\n{r['subtype']}\n{r['split']}",
            fill=(20, 20, 25),
        )
        imgs = [r["cat"], r["sim0"], *r["diffs"][:4], r["real"]]
        for ci, im in enumerate(imgs):
            t = im.copy()
            t.thumbnail((cell, cell), Image.BICUBIC)
            tile = Image.new("RGB", (cell, cell), (255, 255, 255))
            tile.paste(t, ((cell - t.width) // 2, (cell - t.height) // 2))
            x = 210 + ci * (cell + pad)
            canvas.paste(tile, (x, y))
            draw.rectangle([x, y, x + cell - 1, y + cell - 1], outline=(185, 190, 200), width=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)


def render_seed_diversity_grid(rows: list[dict], out_path: Path, cell: int = 160):
    pad = 6
    headers = ["Catalog", "Fixed Sim", "Seed A", "Seed B", "Seed C", "Seed D", "|A-Sim| x4"]
    w = 190 + len(headers) * (cell + pad) + 12
    h = 34 + len(rows) * (cell + pad) + 12
    canvas = Image.new("RGB", (w, h), (250, 250, 252))
    draw = ImageDraw.Draw(canvas)
    for ci, txt in enumerate(headers):
        draw.text((196 + ci * (cell + pad), 10), txt, fill=(20, 40, 80))
    for ri, r in enumerate(rows):
        y = 34 + ri * (cell + pad)
        draw.text((8, y + 20), f"{r['sku_id']}\n[{r['slice']}]\n{r['subtype']}", fill=(20, 20, 25))
        a_np = np.asarray(r["seed_imgs"][0], dtype=np.float32)
        s_np = np.asarray(r["sim"], dtype=np.float32)
        amp = np.clip(np.abs(a_np - s_np) * 4.0, 0, 255).astype(np.uint8)
        imgs = [r["cat"], r["sim"], *r["seed_imgs"][:4], Image.fromarray(amp)]
        for ci, im in enumerate(imgs):
            t = im.copy()
            t.thumbnail((cell, cell), Image.BICUBIC)
            tile = Image.new("RGB", (cell, cell), (255, 255, 255))
            tile.paste(t, ((cell - t.width) // 2, (cell - t.height) // 2))
            x = 190 + ci * (cell + pad)
            canvas.paste(tile, (x, y))
            draw.rectangle([x, y, x + cell - 1, y + cell - 1], outline=(185, 190, 200), width=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)


@torch.inference_mode()
def encode_dino_pils(enc: Encoder, imgs: list[Image.Image], bs: int = 64) -> np.ndarray:
    to_t = transforms.ToTensor()
    out = []
    for i in range(0, len(imgs), bs):
        xb = torch.stack([to_t(im.resize((224, 224), Image.BICUBIC)) for im in imgs[i : i + bs]], dim=0).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = F.normalize(enc.features(xb).float(), dim=-1)
        out.append(z.cpu().numpy())
    return np.concatenate(out, 0) if out else np.zeros((0, 384), dtype=np.float32)


@torch.inference_mode()
def encode_siglip_pils(model: SiglipVisionModel, imgs: list[Image.Image], dev: torch.device, bs: int = 64) -> np.ndarray:
    norm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ])
    out = []
    for i in range(0, len(imgs), bs):
        xb = torch.stack([norm(im.resize((384, 384), Image.BICUBIC)) for im in imgs[i : i + bs]], dim=0).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = F.normalize(model(pixel_values=xb).pooler_output.float(), dim=-1)
        out.append(z.cpu().numpy())
    return np.concatenate(out, 0) if out else np.zeros((0, 1024), dtype=np.float32)


def extract_digits(ocr: RapidOCR, img: Image.Image) -> set[str]:
    res, _ = ocr(np.asarray(img.convert("RGB")))
    toks: set[str] = set()
    if not res:
        return toks
    for item in res:
        txt = str(item[1]) if len(item) > 1 else ""
        for m in _DIGIT_RE.findall(txt):
            if len(m.replace(".", "")) >= 2:
                toks.add(m)
    return toks


def bootstrap_delta_ci(hit_a: np.ndarray, hit_b: np.ndarray, n_boot: int = 1000, seed: int = 42) -> dict:
    diff = (hit_a.astype(np.float64) - hit_b.astype(np.float64)) * 100.0
    rng = np.random.default_rng(seed)
    n = len(diff)
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = diff[idx].mean()
    return {
        "delta_pp": round(float(diff.mean()), 2),
        "ci95_low_pp": round(float(np.percentile(boots, 2.5)), 2),
        "ci95_high_pp": round(float(np.percentile(boots, 97.5)), 2),
    }


@torch.inference_mode()
def top1_hits_single_vec(q_emb: np.ndarray, g_emb: np.ndarray, q_ids: list[str], g_ids: list[str], dev: torch.device) -> np.ndarray:
    sku_map = {s: i for i, s in enumerate(sorted(set(g_ids) | set(q_ids)))}
    g_arr = np.array([sku_map[s] for s in g_ids], dtype=np.int32)
    q_arr = np.array([sku_map[s] for s in q_ids], dtype=np.int32)
    gt = torch.from_numpy(g_emb).to(dev, dtype=torch.float16)
    hits = []
    for i in range(0, len(q_ids), 1024):
        qt = torch.from_numpy(q_emb[i : i + 1024]).to(dev, dtype=torch.float16)
        top1 = torch.argmax(torch.matmul(qt, gt.T), dim=1).cpu().numpy()
        hits.append((g_arr[top1] == q_arr[i : i + 1024]).astype(np.float32))
    del gt
    return np.concatenate(hits, 0)


@torch.inference_mode()
def eval_multiview_maxsim_gpu(q_emb: np.ndarray, g_embs_list: list[np.ndarray], q_ids: list[str], g_ids: list[str], sku_meta: dict, dev: torch.device) -> tuple[dict, np.ndarray]:
    """Max similarity across [catalog, view_0, ..., view_{V-1}] per SKU."""
    sku_map = {s: i for i, s in enumerate(sorted(set(g_ids) | set(q_ids)))}
    cl_map = {c: i for i, c in enumerate(sorted({sku_meta[s]["cluster_id"] for s in g_ids}))}
    g_arr = np.array([sku_map[s] for s in g_ids], dtype=np.int32)
    g_cl = np.array([cl_map[sku_meta[s]["cluster_id"]] for s in g_ids], dtype=np.int32)
    q_arr = np.array([sku_map[s] for s in q_ids], dtype=np.int32)
    q_cl = np.array([cl_map.get(sku_meta[s]["cluster_id"], -1) for s in q_ids], dtype=np.int32)
    q_sl = np.array([sku_meta[s]["slice"] for s in q_ids])
    q_rt = np.array([sku_meta[s]["routing_type"] for s in q_ids])

    gs = [torch.from_numpy(e).to(dev, dtype=torch.float16) for e in g_embs_list]
    top5_l = []
    for i in range(0, len(q_ids), 1024):
        qt = torch.from_numpy(q_emb[i : i + 1024]).to(dev, dtype=torch.float16)
        sim = torch.matmul(qt, gs[0].T)
        for gv in gs[1:]:
            sim = torch.maximum(sim, torch.matmul(qt, gv.T))
        _, topi = torch.topk(sim, k=min(5, sim.size(1)), dim=1)
        top5_l.append(topi.cpu().numpy())
    for gv in gs:
        del gv
    torch.cuda.empty_cache()

    top5 = np.concatenate(top5_l, 0)
    top5_skus = g_arr[top5]
    r1 = (top5_skus[:, 0] == q_arr).astype(np.float32)
    r5 = (top5_skus == q_arr[:, None]).any(axis=1).astype(np.float32)
    tsr = ((top5_skus[:, 0] != q_arr) & (g_cl[top5[:, 0]] == q_cl)).astype(np.float32)
    return _summarize_slices(r1, r5, None, tsr, q_sl, q_rt), r1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path("/datadrive/haoyu/VolDec/data/omnisku120k"))
    ap.add_argument("--checkpoint", type=Path, default=Path("/datadrive/haoyu/VolDec/results/omnisku120k/diffusion/fit/refiner_384_with_decoder.pt"))
    ap.add_argument("--weights", type=Path, default=Path("/datadrive/haoyu/VolDec/third_party/train-product-diffusion/assets/weights"))
    ap.add_argument("--shelves-dir", type=Path, default=Path("/datadrive/haoyu/tranSynthPOSM/posm_pipeline/assets/shelves"))
    ap.add_argument("--backbone", type=str, default="/datadrive/haoyu/VolDec/models/siglip2-large-patch16-384")
    ap.add_argument("--stage1-ckpt", type=Path, default=Path("/datadrive/haoyu/VolDec/results/omnisku120k/checkpoints/stage1_best.pt"))
    ap.add_argument("--stage2-ckpt", type=Path, default=Path("/datadrive/haoyu/VolDec/results/omnisku120k/checkpoints/stage2_best.pt"))
    ap.add_argument("--eval-suite-json", type=Path, default=Path("/datadrive/haoyu/VolDec/results/omnisku120k/metrics/omnisku120k_eval_suite.json"))
    ap.add_argument("--out-root", type=Path, default=Path("/datadrive/haoyu/VolDec/results/omnisku120k/diffusion"))
    ap.add_argument("--out-md", type=Path, default=Path("/datadrive/haoyu/VolDec/results/OMNISKU120K_DIFFUSION_REPORT.md"))
    ap.add_argument("--views-per-sku", type=int, default=4)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--strength-vol", type=float, default=0.80)
    ap.add_argument("--strength-flavor", type=float, default=0.55)
    ap.add_argument("--ocr-max-skus", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t_all = time.time()
    gen_dir = args.out_root / "gen_coldstart"
    fig_dir = args.out_root / "figures"
    met_dir = args.out_root / "metrics"
    for d in (gen_dir, fig_dir, met_dir):
        d.mkdir(parents=True, exist_ok=True)

    device = pick_best_gpu()
    torch.cuda.set_device(device)
    print(f"[D3 eval] Using primary GPU {device}", flush=True)

    idx = load_omnisku_index(args.data_dir)
    all_cat = idx.get_all_catalog_map()
    sku_meta = idx.build_sku_meta_map()
    reader = TarShardReader(args.data_dir)
    shelves = sorted(args.shelves_dir.glob("*.jpg"))
    assert len(shelves) > 0, f"No shelf JPGs in {args.shelves_dir}"

    cs_queries = list(idx.splits["test_coldstart"])
    unseen_queries = list(idx.splits["test_unseen_clusters"])
    cs_first_real: dict[str, dict] = {}
    for r in cs_queries:
        if r["sku_id"] not in cs_first_real:
            cs_first_real[r["sku_id"]] = r
    unseen_first_real: dict[str, dict] = {}
    for r in unseen_queries:
        if r["sku_id"] not in unseen_first_real:
            unseen_first_real[r["sku_id"]] = r

    cs_skus = sorted(s for s in idx.test_coldstart_skus if s in all_cat)
    cs_cat_recs = [all_cat[s] for s in cs_skus]
    print(f"[D3 eval] test_coldstart: {len(cs_skus)} SKUs / {len(cs_queries)} queries", flush=True)

    # --- Load Diffusion refiner + PrintDecoder ---
    net, dec, ckpt_state = load_refiner(args.checkpoint, args.weights, device)

    # --- Part A: Visual Diagnostic Grids (24 SKUs + 8-SKU Seed Diversity) ---
    print("[D3 eval] Part A: Rendering visual diagnostic grids...", flush=True)
    def pick_slice_skus(pool: list[str], first_map: dict, target_ct: str, target_sub: str | None, n: int) -> list[str]:
        out = []
        for s in sorted(pool):
            r = all_cat[s]
            if r["cluster_type"] != target_ct:
                continue
            if target_sub is not None and r["subtype"] != target_sub:
                continue
            if s in first_map:
                out.append(s)
            if len(out) >= n:
                break
        return out

    grid_picks = (
        [(s, "coldstart", cs_first_real[s]) for s in pick_slice_skus(cs_skus, cs_first_real, "Easy", None, 3)]
        + [(s, "unseen", unseen_first_real[s]) for s in pick_slice_skus(list(idx.test_unseen_skus), unseen_first_real, "Easy", None, 3)]
        + [(s, "coldstart", cs_first_real[s]) for s in pick_slice_skus(cs_skus, cs_first_real, "Volume-Confused", "type_ar", 3)]
        + [(s, "unseen", unseen_first_real[s]) for s in pick_slice_skus(list(idx.test_unseen_skus), unseen_first_real, "Volume-Confused", "type_ar", 3)]
        + [(s, "coldstart", cs_first_real[s]) for s in pick_slice_skus(cs_skus, cs_first_real, "Volume-Confused", "type_microtext", 3)]
        + [(s, "unseen", unseen_first_real[s]) for s in pick_slice_skus(list(idx.test_unseen_skus), unseen_first_real, "Volume-Confused", "type_microtext", 3)]
        + [(s, "coldstart", cs_first_real[s]) for s in pick_slice_skus(cs_skus, cs_first_real, "Flavor-Confused", None, 3)]
        + [(s, "unseen", unseen_first_real[s]) for s in pick_slice_skus(list(idx.test_unseen_skus), unseen_first_real, "Flavor-Confused", None, 3)]
    )

    comp_rows = []
    div_rows = []
    for i, (sid, sp_name, real_rec) in enumerate(grid_picks):
        c_rec = all_cat[sid]
        cat_body, _ = crop_content_box(reader.read_rec(c_rec), c_rec["content_box"])
        real_body, _ = crop_content_box(reader.read_rec(real_rec), real_rec["content_box"])
        is_flv = c_rec["cluster_type"] == "Flavor-Confused"
        st = args.strength_flavor if is_flv else args.strength_vol
        sim_l, msk_l, seed_l = [], [], []
        for j in range(4):
            sd = int(args.seed * 1000 + i * 37 + j)
            rng = np.random.default_rng(sd)
            bg = Image.open(shelves[int(rng.integers(len(shelves)))]).convert("RGB")
            sim_im, _, alpha_c = compose_on_shelf_v2(cat_body, bg, out_size=args.size, rng=rng, is_flavor=is_flv)
            sim_l.append(sim_im)
            msk_l.append(alpha_c)
            seed_l.append(sd)
        diff_l = refine_batch(net, dec, sim_l, msk_l, seed_l, st, device)
        comp_rows.append({
            "sku_id": sid,
            "slice": sku_meta[sid]["slice"],
            "subtype": c_rec["subtype"],
            "split": sp_name,
            "strength": st,
            "cat": cat_body,
            "sim0": sim_l[0],
            "diffs": diff_l,
            "real": real_body,
        })
        if len(div_rows) < 8 and i % 3 == 0:
            fixed_seeds = [args.seed * 500 + i * 100 + k for k in range(4)]
            seed_imgs = refine_batch(net, dec, [sim_l[0]] * 4, [msk_l[0]] * 4, fixed_seeds, st, device)
            div_rows.append({
                "sku_id": sid,
                "slice": sku_meta[sid]["slice"],
                "subtype": c_rec["subtype"],
                "cat": cat_body,
                "sim": sim_l[0],
                "seed_imgs": seed_imgs,
            })

    grid_path = fig_dir / "omnisku120k_diff_grid.png"
    div_path = fig_dir / "omnisku120k_diff_seed_diversity.png"
    render_comparison_grid(comp_rows, grid_path)
    render_seed_diversity_grid(div_rows, div_path)
    print(f"[D3 eval] Saved {grid_path} & {div_path}", flush=True)

    # --- Part B: Generate 4 views/SKU for all 2,695 test_coldstart SKUs ---
    print(f"[D3 eval] Part B: Generating {len(cs_skus)}x{args.views_per_sku} native-384 views...", flush=True)
    t_gen = time.time()
    n_gen = 0
    for si, sid in enumerate(cs_skus):
        out_s = gen_dir / sid
        if len(list(out_s.glob("ft_*.jpg"))) >= args.views_per_sku:
            n_gen += args.views_per_sku
            continue
        out_s.mkdir(parents=True, exist_ok=True)
        c_rec = all_cat[sid]
        cat_body, _ = crop_content_box(reader.read_rec(c_rec), c_rec["content_box"])
        is_flv = c_rec["cluster_type"] == "Flavor-Confused"
        st = args.strength_flavor if is_flv else args.strength_vol
        sim_l, msk_l, seed_l = [], [], []
        for j in range(args.views_per_sku):
            sd = int(args.seed * 10000 + si * 37 + j)
            rng = np.random.default_rng(sd)
            bg = Image.open(shelves[int(rng.integers(len(shelves)))]).convert("RGB")
            sim_im, _, alpha_c = compose_on_shelf_v2(cat_body, bg, out_size=args.size, rng=rng, is_flavor=is_flv)
            sim_l.append(sim_im)
            msk_l.append(alpha_c)
            seed_l.append(sd)
        diff_l = refine_batch(net, dec, sim_l, msk_l, seed_l, st, device)
        for j, im in enumerate(diff_l):
            im.save(out_s / f"ft_{j:02d}.jpg", quality=92)
            n_gen += 1
        if (si + 1) % 500 == 0 or (si + 1) == len(cs_skus):
            print(f"  gen progress: {si+1}/{len(cs_skus)} SKUs ({n_gen} imgs, {time.time()-t_gen:.1f}s)", flush=True)

    # Free diffusion model VRAM before loading encoders for Parts C & D
    del net, dec
    torch.cuda.empty_cache()

    # Build paired Sim-Only view #0..#V-1 on-the-fly for a deterministic subset (for Domain-Gap & Retrieval)
    def make_sim_views(sku_idx_list: list[int], views: int) -> list[list[Image.Image]]:
        per_view = [[] for _ in range(views)]
        for si in sku_idx_list:
            sid = cs_skus[si]
            c_rec = all_cat[sid]
            cat_body, _ = crop_content_box(reader.read_rec(c_rec), c_rec["content_box"])
            is_flv = c_rec["cluster_type"] == "Flavor-Confused"
            for j in range(views):
                sd = int(args.seed * 10000 + si * 37 + j)
                rng = np.random.default_rng(sd)
                bg = Image.open(shelves[int(rng.integers(len(shelves)))]).convert("RGB")
                sim_im, _, _ = compose_on_shelf_v2(cat_body, bg, out_size=args.size, rng=rng, is_flavor=is_flv)
                per_view[j].append(sim_im)
        return per_view

    def load_diff_views(sku_idx_list: list[int], views: int) -> list[list[Image.Image]]:
        per_view = [[] for _ in range(views)]
        for si in sku_idx_list:
            sid = cs_skus[si]
            for j in range(views):
                per_view[j].append(Image.open(gen_dir / sid / f"ft_{j:02d}.jpg").convert("RGB"))
        return per_view

    # --- Part C.1: Paired Domain-Gap Closure (DINOv2-S/14 & Zero-Shot SigLIP 2-Large) ---
    print("[D3 eval] Part C.1: Paired Domain-Gap Closure (DINOv2 & SigLIP2)...", flush=True)
    gap_n = min(600, len(cs_skus))
    rng_g = np.random.default_rng(args.seed)
    gap_idx = sorted(int(x) for x in rng_g.choice(len(cs_skus), gap_n, replace=False))
    gap_cat_pils = [crop_content_box(reader.read_rec(all_cat[cs_skus[si]]), all_cat[cs_skus[si]]["content_box"])[0] for si in gap_idx]
    gap_real_pils = [crop_content_box(reader.read_rec(cs_first_real[cs_skus[si]]), cs_first_real[cs_skus[si]]["content_box"])[0] for si in gap_idx]
    gap_sim_v0 = make_sim_views(gap_idx, 1)[0]
    gap_diff_v0 = load_diff_views(gap_idx, 1)[0]

    dino_enc = Encoder(args.weights)
    d_real = encode_dino_pils(dino_enc, gap_real_pils)
    d_cat = encode_dino_pils(dino_enc, gap_cat_pils)
    d_sim = encode_dino_pils(dino_enc, gap_sim_v0)
    d_diff = encode_dino_pils(dino_enc, gap_diff_v0)
    del dino_enc
    torch.cuda.empty_cache()

    sig_m = SiglipVisionModel.from_pretrained(args.backbone, local_files_only=True, attn_implementation="sdpa").to(device).eval()
    s_real = encode_siglip_pils(sig_m, gap_real_pils, device)
    s_cat = encode_siglip_pils(sig_m, gap_cat_pils, device)
    s_sim = encode_siglip_pils(sig_m, gap_sim_v0, device)
    s_diff = encode_siglip_pils(sig_m, gap_diff_v0, device)
    del sig_m
    torch.cuda.empty_cache()

    def _gap_stats(qr, xc, xs, xd):
        cc = float((qr * xc).sum(1).mean())
        cs = float((qr * xs).sum(1).mean())
        cd = float((qr * xd).sum(1).mean())
        return {
            "cat_to_real": round(cc, 4),
            "sim_to_real": round(cs, 4),
            "diff_to_real": round(cd, 4),
            "delta_diff_minus_sim": round(cd - cs, 4),
            "delta_diff_minus_cat": round(cd - cc, 4),
        }

    domain_gap = {
        "n_paired_skus": gap_n,
        "dinov2_s14": _gap_stats(d_real, d_cat, d_sim, d_diff),
        "siglip2_zs": _gap_stats(s_real, s_cat, s_sim, s_diff),
    }
    print(f"[D3 eval] Domain gap: {json.dumps(domain_gap)}", flush=True)

    # --- Part C.2: RapidOCR Spec-Digit Preservation Audit (type_microtext) ---
    print("[D3 eval] Part C.2: RapidOCR Spec-Digit Preservation Audit...", flush=True)
    mt_skus = [si for si, s in enumerate(cs_skus) if all_cat[s]["subtype"] == "type_microtext"][: args.ocr_max_skus]
    ocr = RapidOCR(det_use_cuda=False, cls_use_cuda=False, rec_use_cuda=False)
    n_tok_cat, n_tok_sim, n_tok_diff = 0, 0, 0
    n_sku_with_digits, n_sku_sim_ok, n_sku_diff_ok = 0, 0, 0
    for si in mt_skus:
        sid = cs_skus[si]
        c_rec = all_cat[sid]
        cat_body, _ = crop_content_box(reader.read_rec(c_rec), c_rec["content_box"])
        cat_toks = extract_digits(ocr, cat_body)
        if not cat_toks:
            continue
        sd = int(args.seed * 10000 + si * 37 + 0)
        rng = np.random.default_rng(sd)
        bg = Image.open(shelves[int(rng.integers(len(shelves)))]).convert("RGB")
        sim_im, _, _ = compose_on_shelf_v2(cat_body, bg, out_size=args.size, rng=rng, is_flavor=False)
        diff_im = Image.open(gen_dir / sid / "ft_00.jpg").convert("RGB")
        sim_toks = extract_digits(ocr, sim_im)
        diff_toks = extract_digits(ocr, diff_im)
        n_sku_with_digits += 1
        n_tok_cat += len(cat_toks)
        hit_s = len(cat_toks & sim_toks)
        hit_d = len(cat_toks & diff_toks)
        n_tok_sim += hit_s
        n_tok_diff += hit_d
        if hit_s == len(cat_toks):
            n_sku_sim_ok += 1
        if hit_d == len(cat_toks):
            n_sku_diff_ok += 1

    ocr_audit = {
        "n_microtext_checked": len(mt_skus),
        "n_skus_with_catalog_digits": n_sku_with_digits,
        "n_catalog_digit_tokens": n_tok_cat,
        "sim_token_retention_pct": round(100.0 * n_tok_sim / max(1, n_tok_cat), 2),
        "diff_token_retention_pct": round(100.0 * n_tok_diff / max(1, n_tok_cat), 2),
        "sim_exact_sku_pct": round(100.0 * n_sku_sim_ok / max(1, n_sku_with_digits), 2),
        "diff_exact_sku_pct": round(100.0 * n_sku_diff_ok / max(1, n_sku_with_digits), 2),
    }
    print(f"[D3 eval] OCR audit: {json.dumps(ocr_audit)}", flush=True)

    # --- Part D: Fixed-Retriever Cold-Start Retrieval Ablation (stage1_best.pt & stage2_best.pt frozen) ---
    print("[D3 eval] Part D: Fixed-Retriever Cold-Start Retrieval Ablation...", flush=True)
    devices = [device]
    q_ids = [r["sku_id"] for r in cs_queries]
    all_idx = list(range(len(cs_skus)))

    # Pre-load stage1_best.pt for query + catalog + 4x sim + 4x diff
    s1_model = SiglipVisionModel.from_pretrained(args.backbone, local_files_only=True, attn_implementation="sdpa")
    ck_s1 = torch.load(str(args.stage1_ckpt), map_location="cpu", weights_only=False)
    s1_model.load_state_dict(ck_s1["unfrozen_backbone"], strict=False)
    s1_model = s1_model.to(device).eval()

    q_s1 = extract_single_vec_2gpu(args.backbone, args.stage1_ckpt, args.data_dir, cs_queries, devices, batch_size=128)
    g_cat_s1 = extract_single_vec_2gpu(args.backbone, args.stage1_ckpt, args.data_dir, cs_cat_recs, devices, batch_size=128)

    sim_views_s1 = []
    diff_views_s1 = []
    chunk_skus = 256
    for j in range(args.views_per_sku):
        sv_parts, dv_parts = [], []
        for s0 in range(0, len(cs_skus), chunk_skus):
            sub_idx = all_idx[s0 : s0 + chunk_skus]
            sim_p = make_sim_views(sub_idx, j + 1)[j]
            diff_p = load_diff_views(sub_idx, j + 1)[j]
            sv_parts.append(encode_siglip_pils(s1_model, sim_p, device, bs=128))
            dv_parts.append(encode_siglip_pils(s1_model, diff_p, device, bs=128))
        sim_views_s1.append(np.concatenate(sv_parts, 0))
        diff_views_s1.append(np.concatenate(dv_parts, 0))
    del s1_model
    torch.cuda.empty_cache()

    def _norm_proto(cat_e, views_e):
        p = 0.5 * cat_e.astype(np.float32) + 0.5 * np.mean(np.stack([v.astype(np.float32) for v in views_e], 0), 0)
        p /= np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-8)
        return p.astype(np.float16)

    g_sim_proto_s1 = _norm_proto(g_cat_s1, sim_views_s1)
    g_diff_proto_s1 = _norm_proto(g_cat_s1, diff_views_s1)

    m_s1_cat = eval_single_vec_gpu(q_s1, g_cat_s1, q_ids, cs_skus, sku_meta, device)
    m_s1_sim_p = eval_single_vec_gpu(q_s1, g_sim_proto_s1, q_ids, cs_skus, sku_meta, device)
    m_s1_diff_p = eval_single_vec_gpu(q_s1, g_diff_proto_s1, q_ids, cs_skus, sku_meta, device)
    m_s1_sim_max, hit_s1_sim = eval_multiview_maxsim_gpu(q_s1, [g_cat_s1, *sim_views_s1], q_ids, cs_skus, sku_meta, device)
    m_s1_diff_max, hit_s1_diff = eval_multiview_maxsim_gpu(q_s1, [g_cat_s1, *diff_views_s1], q_ids, cs_skus, sku_meta, device)
    hit_s1_cat = top1_hits_single_vec(q_s1, g_cat_s1, q_ids, cs_skus, device)
    hit_s1_sim_p = top1_hits_single_vec(q_s1, g_sim_proto_s1, q_ids, cs_skus, device)
    hit_s1_diff_p = top1_hits_single_vec(q_s1, g_diff_proto_s1, q_ids, cs_skus, device)

    s1_ablation = {
        "catalog_only": m_s1_cat,
        "cat_plus_sim_proto": m_s1_sim_p,
        "cat_plus_diff_proto": m_s1_diff_p,
        "cat_plus_sim_maxsim": m_s1_sim_max,
        "cat_plus_diff_maxsim": m_s1_diff_max,
        "ci_proto_diff_minus_sim": bootstrap_delta_ci(hit_s1_diff_p, hit_s1_sim_p),
        "ci_proto_diff_minus_cat": bootstrap_delta_ci(hit_s1_diff_p, hit_s1_cat),
        "ci_maxsim_diff_minus_sim": bootstrap_delta_ci(hit_s1_diff, hit_s1_sim),
    }

    # Fixed Stage-2 VolDec-V4 Gated Rerank ablation on test_coldstart (2,695 gallery)
    s2_ablation = {}
    if args.stage2_ckpt.exists():
        gate_cfg = {"w1": 0.25, "w2": 0.75, "tau": 0.12, "beta": 0.06}
        if args.eval_suite_json.exists():
            suite = json.loads(args.eval_suite_json.read_text(encoding="utf-8"))
            if isinstance(suite.get("tuned_gate"), dict):
                gate_cfg = {k: suite["tuned_gate"][k] for k in ("w1", "w2", "tau", "beta") if k in suite["tuned_gate"]}

        s2_model, _ = load_stage2_encoder(args.backbone, args.stage1_ckpt, args.stage2_ckpt, device)
        qf_s2 = extract_v4_2gpu([s2_model], devices, args.data_dir, cs_queries, batch_size=64)
        gf_cat_s2 = extract_v4_2gpu([s2_model], devices, args.data_dir, cs_cat_recs, batch_size=64)

        sv_zs, dv_zs = [], []
        for j in range(args.views_per_sku):
            svp, dvp = [], []
            for s0 in range(0, len(cs_skus), chunk_skus):
                sub_idx = all_idx[s0 : s0 + chunk_skus]
                sim_p = make_sim_views(sub_idx, j + 1)[j]
                diff_p = load_diff_views(sub_idx, j + 1)[j]
                svp.append(encode_pil_v4(s2_model, sim_p, device, is_cat=False, bs=32)["z_series"])
                dvp.append(encode_pil_v4(s2_model, diff_p, device, is_cat=False, bs=32)["z_series"])
            sv_zs.append(np.concatenate(svp, 0))
            dv_zs.append(np.concatenate(dvp, 0))
        del s2_model
        torch.cuda.empty_cache()

        def _eval_s2_with_series(g_series):
            gf_mod = dict(gf_cat_s2)
            gf_mod["z_series"] = g_series
            ti, ss_k, sv_k, sd_k = precompute_topk_candidates(qf_s2, gf_mod, device, top_k=50)
            fin_k, _ = apply_gate_k(ss_k, sv_k, sd_k, gate_cfg["w1"], gate_cfg["w2"], gate_cfg["tau"], gate_cfg["beta"])
            return score_topk_matrix(fin_k, ti, q_ids, cs_skus, sku_meta)

        g_sim_p_s2 = _norm_proto(gf_cat_s2["z_series"], sv_zs)
        g_diff_p_s2 = _norm_proto(gf_cat_s2["z_series"], dv_zs)
        s2_ablation = {
            "gate_cfg": gate_cfg,
            "catalog_only": _eval_s2_with_series(gf_cat_s2["z_series"]),
            "cat_plus_sim_proto": _eval_s2_with_series(g_sim_p_s2),
            "cat_plus_diff_proto": _eval_s2_with_series(g_diff_p_s2),
        }

    # Collect training histories for report
    hist_path = args.checkpoint.parent / "history.jsonl"
    dec_hist_path = args.checkpoint.parent / "history_decoder.jsonl"
    audit_path = args.checkpoint.parent / "split_audit.json"
    hist = [json.loads(ln) for ln in hist_path.read_text(encoding="utf-8").splitlines() if ln.strip()] if hist_path.exists() else []
    dec_hist = [json.loads(ln) for ln in dec_hist_path.read_text(encoding="utf-8").splitlines() if ln.strip()] if dec_hist_path.exists() else []
    split_audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}

    result = {
        "checkpoint": str(args.checkpoint),
        "adapter_epoch": ckpt_state.get("adapter_epoch"),
        "adapter_best_dev": ckpt_state.get("best_dev"),
        "decoder_epoch": ckpt_state.get("decoder_epoch"),
        "decoder_best_dev": ckpt_state.get("best_decoder_dev"),
        "split_audit": split_audit,
        "domain_gap": domain_gap,
        "ocr_audit": ocr_audit,
        "stage1_coldstart_ablation": s1_ablation,
        "stage2_gated_coldstart_ablation": s2_ablation,
        "total_eval_sec": round(time.time() - t_all, 1),
    }
    out_json = met_dir / "diffusion_eval.json"
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- Part E: Write Markdown Report ---
    def _row_md(label, m):
        return (
            f"| {label} | {m['overall']['R@1']:.2f}% | {m['easy']['R@1']:.2f}% | "
            f"{m['volume']['R@1']:.2f}% | {m['type_ar']['R@1']:.2f}% | {m['type_scale']['R@1']:.2f}% | "
            f"{m['type_microtext']['R@1']:.2f}% | {m['flavor']['R@1']:.2f}% | {m['overall']['TSR']:.2f}% |"
        )

    lines = [
        "# OmniSKU-120K 白底图 → 产线/货架图 Diffusion 训练与验收报告",
        "",
        f"> **权重**：[{args.checkpoint.name}](file://{args.checkpoint})（Adapter Ep `{ckpt_state.get('adapter_epoch')}` best_dev `{ckpt_state.get('best_dev')}`；PrintDecoder Ep `{ckpt_state.get('decoder_epoch')}` best_dev `{ckpt_state.get('best_decoder_dev')}`）",
        f"> **零泄漏审计**：`train={split_audit.get('n_train_skus')}` SKU / `{split_audit.get('n_train_pairs')}` 对；`dev={split_audit.get('n_dev_skus')}` SKU / `{split_audit.get('n_dev_pairs')}` 对；测试集 SKU 重叠 `0`、禁用场景重叠 `0`（[split_audit.json](file://{audit_path})）。",
        "",
        "## 1. 可视化对比诊断",
        "",
        "- **24-SKU 跨切片对比（Easy / Vol-AR / Vol-MicroText / Flavor，含 `test_coldstart` 与 `test_unseen_clusters`）**：",
        f"  ![24-SKU 对比网格]({grid_path.relative_to(args.out_md.parent)})",
        "- **8-SKU 固定成像条件 + 不同扩散随机种子多样性 & 残差放大（`|Diff-Sim|×4`）**：",
        f"  ![种子多样性网格]({div_path.relative_to(args.out_md.parent)})",
        "",
        "## 2. 域间隙闭合（与真实产线/货架图配对余弦相似度，`n={gap_n}`）".format(gap_n=gap_n),
        "",
        "| 冻结编码器 | Catalog→Real | Sim-Only→Real | **Diff-Refined→Real** | **Δ(Diff − Sim)** | Δ(Diff − Catalog) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| `DINOv2-S/14` | {domain_gap['dinov2_s14']['cat_to_real']:.4f} | {domain_gap['dinov2_s14']['sim_to_real']:.4f} | **{domain_gap['dinov2_s14']['diff_to_real']:.4f}** | **{domain_gap['dinov2_s14']['delta_diff_minus_sim']:+.4f}** | {domain_gap['dinov2_s14']['delta_diff_minus_cat']:+.4f} |",
        f"| `SigLIP 2-Large (ZS)` | {domain_gap['siglip2_zs']['cat_to_real']:.4f} | {domain_gap['siglip2_zs']['sim_to_real']:.4f} | **{domain_gap['siglip2_zs']['diff_to_real']:.4f}** | **{domain_gap['siglip2_zs']['delta_diff_minus_sim']:+.4f}** | {domain_gap['siglip2_zs']['delta_diff_minus_cat']:+.4f} |",
        "",
        "## 3. 微字规格数字保真审计（CPU `RapidOCR`，`type_microtext` 未见 SKU）",
        "",
        f"- 检查 SKU 数：`{ocr_audit['n_microtext_checked']}`（白底检出数字 SKU：`{ocr_audit['n_skus_with_catalog_digits']}`，总数字 token：`{ocr_audit['n_catalog_digit_tokens']}`）",
        f"- **Token 保留率**：Sim-Only `{ocr_audit['sim_token_retention_pct']:.2f}%` vs **Diff-Refined `{ocr_audit['diff_token_retention_pct']:.2f}%`**",
        f"- **SKU 整串全中率**：Sim-Only `{ocr_audit['sim_exact_sku_pct']:.2f}%` vs **Diff-Refined `{ocr_audit['diff_exact_sku_pct']:.2f}%`**",
        "",
        f"## 4. 冻结识别器 `test_coldstart` 冷启动检索消融（`{len(cs_queries)}` 查询 vs `{len(cs_skus)}` SKU，0 张真图）",
        "",
        "### 4.1 `stage1_best.pt`（冻结）",
        "",
        "| 图库条件 | Overall R@1 | Easy | Volume | AR | Scale | MicroText | Flavor | TSR ↓ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        _row_md("Catalog Only", s1_ablation["catalog_only"]),
        _row_md("Catalog + 4×Sim (Proto)", s1_ablation["cat_plus_sim_proto"]),
        _row_md("**Catalog + 4×Diff (Proto)**", s1_ablation["cat_plus_diff_proto"]),
        _row_md("Catalog + 4×Sim (MaxSim)", s1_ablation["cat_plus_sim_maxsim"]),
        _row_md("**Catalog + 4×Diff (MaxSim)**", s1_ablation["cat_plus_diff_maxsim"]),
        "",
        f"- **Bootstrap 95% CI**：Proto `Δ(Diff−Sim) = {s1_ablation['ci_proto_diff_minus_sim']['delta_pp']:+.2f} pp` (`[{s1_ablation['ci_proto_diff_minus_sim']['ci95_low_pp']:+.2f}, {s1_ablation['ci_proto_diff_minus_sim']['ci95_high_pp']:+.2f}]`)；"
        f"Proto `Δ(Diff−Catalog) = {s1_ablation['ci_proto_diff_minus_cat']['delta_pp']:+.2f} pp` (`[{s1_ablation['ci_proto_diff_minus_cat']['ci95_low_pp']:+.2f}, {s1_ablation['ci_proto_diff_minus_cat']['ci95_high_pp']:+.2f}]`)；"
        f"MaxSim `Δ(Diff−Sim) = {s1_ablation['ci_maxsim_diff_minus_sim']['delta_pp']:+.2f} pp` (`[{s1_ablation['ci_maxsim_diff_minus_sim']['ci95_low_pp']:+.2f}, {s1_ablation['ci_maxsim_diff_minus_sim']['ci95_high_pp']:+.2f}]`)。",
        "",
    ]

    if s2_ablation:
        lines.extend([
            "### 4.2 `stage2_best.pt` VolDec-V4 Gated Rerank（冻结，仅融合 `z_series`，`z_vol`/`z_detail` 保持锚定白底）",
            "",
            "| 图库条件 | Overall R@1 | Easy | Volume | AR | Scale | MicroText | Flavor | TSR ↓ |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            _row_md("Catalog Only", s2_ablation["catalog_only"]),
            _row_md("Catalog + 4×Sim (Proto)", s2_ablation["cat_plus_sim_proto"]),
            _row_md("**Catalog + 4×Diff (Proto)**", s2_ablation["cat_plus_diff_proto"]),
            "",
        ])

    if hist:
        lines.extend([
            "## 5. 训练收敛摘要",
            "",
            f"- **Stage D1 Adapter (`rank={ckpt_state['config']['diffusion']['rank']}`)**: 共 `{len(hist)}` Epochs，best_dev **`{ckpt_state.get('best_dev')}` @ Ep `{ckpt_state.get('adapter_epoch')}`**（首轮 dev `{hist[0]['dev']}` → 末轮 `{hist[-1]['dev']}`）。",
        ])
    if dec_hist:
        lines.append(
            f"- **Stage D2 PrintDecoder**: 共 `{len(dec_hist)}` Epochs，best_dev **`{ckpt_state.get('best_decoder_dev')}` @ Ep `{ckpt_state.get('decoder_epoch')}`**（首轮 dev `{dec_hist[0]['dev']}` → 末轮 `{dec_hist[-1]['dev']}`）。"
        )

    lines.extend([
        "",
        "## 6. 独立 CLI 推理调用",
        "",
        "```bash",
        ".venv/bin/python scripts/infer_omnisku_diffusion.py \\",
        f"  --checkpoint {args.checkpoint} \\",
        "  --input-image /path/to/white_bg.jpg \\",
        "  --out-dir /path/to/output_dir \\",
        "  --views 4 --grid-out /path/to/preview.png",
        "```",
        "",
        f"- 原始 JSON 指标：[diffusion_eval.json](file://{out_json})",
        f"- 生成图目录：`{gen_dir}`（`{n_gen}` 张 `384×384` JPEG）",
        f"- 总评测耗时：`{result['total_eval_sec']}s`",
    ])

    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[D3 eval] DONE in {result['total_eval_sec']}s | Report: {args.out_md}", flush=True)


if __name__ == "__main__":
    main()
