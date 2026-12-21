"""Phase A: Offline Extraction & Caching of Counterfactual Causal Mask Boxes.

STRICT ANTI-LEAKAGE GUARANTEE:
  Reads EXCLUSIVELY white-background catalog images (data/mvp1000/catalog/<sku_id>/cat_*.jpg).
  NEVER touches val_crops, train_crops, or any Unseen/coldstart query images!

Extracts per-SKU tight-crop normalized [x0, y0, x1, y1] boxes in [0, 1]^4:
  1. spec_boxes   : RapidOCR + r'\\d' regex + 4px pad (reusing eval_causal_masking.py logic).
  2. flavor_boxes : Frozen SigLIP 2-Large-384 24x24 patch cosine difference across SKUs
                    within the same twin cluster (>=2 SKUs), keeping top 1-3 sparse peaks.
  3. union_boxes  : Combined spec_boxes + flavor_boxes (for counterfactual erasure).

Outputs:
  - data/mvp1000/causal_boxes_catalog.json
  - results/1k/figures/causal_boxes_sanity.png
"""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
import sys
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from rapidocr_onnxruntime import RapidOCR
import torch
import torch.nn.functional as F
from transformers import SiglipVisionModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_causal_masking import _NUM_UNIT_RE, clamp_box
from voldec.data.transforms import make_normalize, tight_crop_catalog


def _box_area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _extract_flavor_boxes_from_diff_map(diff_map: np.ndarray, grid: int = 24, max_boxes: int = 3, max_area: float = 0.25) -> list[list[float]]:
    """Extract 1-3 compact sparse high-difference boxes from a (grid, grid) cosine distance map."""
    mu = float(diff_map.mean())
    sd = float(diff_map.std()) + 1e-6
    z = (diff_map - mu) / sd
    p85 = float(np.percentile(diff_map, 85))
    thr = max(p85, 0.12)
    mask = ((diff_map >= thr) & (z >= 1.0)).astype(np.uint8)
    # Fallback slightly looser threshold if cluster twins are extremely similar
    if int(mask.sum()) == 0:
        p90 = float(np.percentile(diff_map, 90))
        mask = ((diff_map >= max(p90, 0.06)) & (z >= 0.8)).astype(np.uint8)
    if int(mask.sum()) == 0:
        return []

    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cands = []
    for lbl in range(1, n_lbl):
        area_px = int(stats[lbl, cv2.CC_STAT_AREA])
        if area_px < 1:
            continue
        ys, xs = np.where(labels == lbl)
        score = float(diff_map[ys, xs].sum())
        # Pad by 1 patch (clamp to grid)
        x0 = max(0, int(xs.min()))
        y0 = max(0, int(ys.min()))
        x1 = min(grid, int(xs.max()) + 1)
        y1 = min(grid, int(ys.max()) + 1)
        # Slightly expand by 0.5 patch on each side for crisp icon coverage
        bx = [
            round(max(0.0, (x0 - 0.5) / grid), 4),
            round(max(0.0, (y0 - 0.5) / grid), 4),
            round(min(1.0, (x1 + 0.5) / grid), 4),
            round(min(1.0, (y1 + 0.5) / grid), 4),
        ]
        area = _box_area(bx)
        if area > max_area:
            # Trim large component around peak cell (max 4x4 patches)
            pk = int(np.argmax(diff_map[ys, xs]))
            py, px = int(ys[pk]), int(xs[pk])
            bx = [
                round(max(0.0, (px - 1.5) / grid), 4),
                round(max(0.0, (py - 1.5) / grid), 4),
                round(min(1.0, (px + 2.5) / grid), 4),
                round(min(1.0, (py + 2.5) / grid), 4),
            ]
        cands.append((score, bx))
    cands.sort(key=lambda t: -t[0])
    return [b for _, b in cands[:max_boxes]]


def _dedup_boxes(boxes: list[list[float]], iou_thr: float = 0.7) -> list[list[float]]:
    out = []
    for b in boxes:
        keep = True
        for o in out:
            ix0, iy0 = max(b[0], o[0]), max(b[1], o[1])
            ix1, iy1 = min(b[2], o[2]), min(b[3], o[3])
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            if inter > 0:
                ua = _box_area(b) + _box_area(o) - inter
                if inter / max(1e-6, ua) >= iou_thr:
                    keep = False
                    break
        if keep:
            out.append(b)
    return out


def _pick_free_cuda() -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    best_i, best_free = 0, -1
    for i in range(torch.cuda.device_count()):
        free_b, _ = torch.cuda.mem_get_info(i)
        if free_b > best_free:
            best_free = free_b
            best_i = i
    return torch.device(f"cuda:{best_i}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/datadrive/haoyu/VolDec"))
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    root = args.root
    data_dir = root / "data" / "mvp1000"
    cat_root = data_dir / "catalog"
    fig_dir = root / "results" / "1k" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    skus = list(csv.DictReader(open(data_dir / "skus.csv", encoding="utf-8")))
    print(f"Loaded {len(skus)} SKUs from skus.csv (CATALOG ONLY — zero train_crops/val_crops read!)", flush=True)

    # 1. Offline RapidOCR spec_boxes on every catalog image
    print("=== 1. Extracting spec_boxes via RapidOCR on catalog/*.jpg ===", flush=True)
    ocr = RapidOCR()
    per_cat_spec = {}
    spec_by_sku = {}
    n_cat_total = 0
    n_cat_hit = 0

    for idx, s in enumerate(skus):
        sid = s["sku_id"]
        cats = sorted((cat_root / sid).glob("cat_*.jpg"))
        sku_spec_map = {}
        primary_boxes = []
        for cp in cats:
            n_cat_total += 1
            im = tight_crop_catalog(Image.open(cp).convert("RGB"))
            w, h = im.size
            res, _ = ocr(np.asarray(im))
            boxes = []
            if res:
                for poly, txt, _conf in res:
                    if _NUM_UNIT_RE.search(str(txt)):
                        xs = [pt[0] for pt in poly]
                        ys = [pt[1] for pt in poly]
                        x0, y0, x1, y1 = clamp_box(min(xs), min(ys), max(xs), max(ys), w, h, pad=4)
                        nb = [round(x0 / w, 4), round(y0 / h, 4), round(x1 / w, 4), round(y1 / h, 4)]
                        if _box_area(nb) <= 0.35:
                            boxes.append(nb)
            if boxes:
                n_cat_hit += 1
            sku_spec_map[cp.name] = boxes
            if cp.name == "cat_0.jpg" or not primary_boxes:
                primary_boxes = boxes
        per_cat_spec[sid] = sku_spec_map
        spec_by_sku[sid] = primary_boxes
        if (idx + 1) % 250 == 0 or (idx + 1) == len(skus):
            print(f"  OCR progress: {idx+1}/{len(skus)} SKUs | cat hits={n_cat_hit}/{n_cat_total} ({time.time()-t0:.1f}s)", flush=True)

    # 2. Frozen SigLIP 2-Large-384 within-cluster patch cosine difference (flavor_boxes)
    print("\n=== 2. Extracting flavor_boxes via frozen SigLIP 2-Large-384 within twin clusters ===", flush=True)
    by_cl = defaultdict(list)
    for s in skus:
        by_cl[s["cluster_id"]].append(s)
    twin_clusters = {cid: items for cid, items in by_cl.items() if len(items) >= 2}
    twin_skus = [s for items in twin_clusters.values() for s in items]
    print(f"  Twin clusters (>=2 SKUs): {len(twin_clusters)} | Twin SKUs: {len(twin_skus)}", flush=True)

    dev = _pick_free_cuda()
    bb = str(root / "models" / "siglip2-large-patch16-384")
    norm = make_normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    vm = SiglipVisionModel.from_pretrained(bb, local_files_only=True).to(dev).eval()
    print(f"  Using device={dev} for frozen SigLIP 2-Large patch extraction", flush=True)

    patch_feats = {}
    amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    with torch.inference_mode():
        for i in range(0, len(twin_skus), args.batch_size):
            chunk = twin_skus[i : i + args.batch_size]
            imgs = []
            for s in chunk:
                im = tight_crop_catalog(Image.open(s["primary_catalog_path"]).convert("RGB"))
                imgs.append(norm(im.resize((384, 384), Image.BICUBIC)))
            xb = torch.stack(imgs).to(dev)
            with torch.amp.autocast("cuda", dtype=amp):
                out = vm(pixel_values=xb).last_hidden_state  # (B, 576, 1024)
            out = F.normalize(out.float(), dim=-1).cpu().numpy()
            for s, feat in zip(chunk, out):
                patch_feats[s["sku_id"]] = feat.reshape(24, 24, -1)
    del vm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    flavor_by_sku = {s["sku_id"]: [] for s in skus}
    cl_covered = 0
    for cid, items in twin_clusters.items():
        sids = [s["sku_id"] for s in items]
        feats = [patch_feats[sid] for sid in sids]
        any_hit = False
        for i, sid in enumerate(sids):
            dists = []
            for j in range(len(sids)):
                if i == j:
                    continue
                cos = (feats[i] * feats[j]).sum(axis=-1)  # (24, 24)
                dists.append(1.0 - cos)
            diff_map = np.mean(dists, axis=0)
            fboxes = _extract_flavor_boxes_from_diff_map(diff_map, grid=24, max_boxes=3, max_area=0.25)
            flavor_by_sku[sid] = fboxes
            if fboxes:
                any_hit = True
        if any_hit:
            cl_covered += 1

    print(f"  Twin cluster flavor_box coverage: {cl_covered}/{len(twin_clusters)} ({cl_covered/max(1,len(twin_clusters))*100:.1f}%)", flush=True)

    # 3. Assemble & save JSON
    payload = {}
    n_spec_sku, n_flav_sku, n_union_sku = 0, 0, 0
    n_mt_spec = 0
    n_mt_total = 0
    n_fl_box = 0
    n_fl_total = 0
    for s in skus:
        sid = s["sku_id"]
        sb = spec_by_sku.get(sid, [])
        fb = flavor_by_sku.get(sid, [])
        ub = _dedup_boxes(sb + fb, iou_thr=0.7)
        if sb:
            n_spec_sku += 1
        if fb:
            n_flav_sku += 1
        if ub:
            n_union_sku += 1
        if s["routing_type"] == "type_microtext":
            n_mt_total += 1
            if sb:
                n_mt_spec += 1
        if s["slice"] == "flavor":
            n_fl_total += 1
            if fb:
                n_fl_box += 1
        payload[sid] = {
            "spec_boxes": sb,
            "flavor_boxes": fb,
            "union_boxes": ub,
            "per_cat_spec_boxes": per_cat_spec.get(sid, {}),
        }

    out_json = data_dir / "causal_boxes_catalog.json"
    out_json.write_text(json.dumps({
        "meta": {
            "source": "catalog/*.jpg ONLY (zero train_crops/val_crops leakage)",
            "coord_space": "tight_crop_catalog normalized [x0, y0, x1, y1] in [0,1]",
            "n_skus": len(skus),
            "n_cat_total": n_cat_total,
            "n_cat_ocr_hit": n_cat_hit,
            "n_spec_skus": n_spec_sku,
            "n_flavor_skus": n_flav_sku,
            "n_union_skus": n_union_sku,
            "n_twin_clusters": len(twin_clusters),
            "twin_cluster_flavor_coverage": cl_covered,
            "mt_spec_coverage": f"{n_mt_spec}/{n_mt_total}",
            "flavor_slice_box_coverage": f"{n_fl_box}/{n_fl_total}",
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "boxes": payload,
    }, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json} ({out_json.stat().st_size/1024:.1f} KB)")
    print(f"Summary: spec_skus={n_spec_sku}/{len(skus)}, flavor_skus={n_flav_sku}/{len(skus)}, union_skus={n_union_sku}/{len(skus)}, "
          f"MT_spec={n_mt_spec}/{n_mt_total}, Flavor_box={n_fl_box}/{n_fl_total}, elapsed={time.time()-t0:.1f}s", flush=True)

    # 4. Visual sanity plot: 8 twin-cluster catalog pairs (4 Volume MicroText + 4 Flavor)
    mt_cls = [cid for cid, items in twin_clusters.items() if any(s["routing_type"] == "type_microtext" for s in items) and any(spec_by_sku[s["sku_id"]] for s in items)]
    fl_cls = [cid for cid, items in twin_clusters.items() if items[0]["slice"] == "flavor" and any(flavor_by_sku[s["sku_id"]] for s in items)]
    chosen_cls = mt_cls[:4] + fl_cls[:4]

    fig, axes = plt.subplots(4, 4, figsize=(15.2, 13.0))
    for i, cid in enumerate(chosen_cls):
        row = i % 4
        col_base = 0 if i < 4 else 2
        items = twin_clusters[cid][:2]
        for j, s in enumerate(items):
            ax = axes[row, col_base + j]
            im = tight_crop_catalog(Image.open(s["primary_catalog_path"]).convert("RGB")).copy()
            w, h = im.size
            dr = ImageDraw.Draw(im)
            sb = spec_by_sku[s["sku_id"]]
            fb = flavor_by_sku[s["sku_id"]]
            for b in sb:
                dr.rectangle([b[0] * w, b[1] * h, b[2] * w, b[3] * h], outline=(230, 30, 30), width=max(2, w // 90))
            for b in fb:
                dr.rectangle([b[0] * w, b[1] * h, b[2] * w, b[3] * h], outline=(30, 100, 235), width=max(2, w // 90))
            ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([])
            kind = "MT" if i < 4 else "FLV"
            ax.set_title(f"[{kind}] {cid[:10]} | {s['sku_id']}\n(spec={len(sb)}, flv={len(fb)})", fontsize=8.0)
    plt.suptitle("Offline Catalog Causal Boxes Sanity Check (Red = OCR spec_boxes, Blue = SigLIP2 flavor_boxes)", fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    out_png = fig_dir / "causal_boxes_sanity.png"
    plt.savefig(out_png, dpi=150)
    plt.close()
    print(f"Saved {out_png}", flush=True)


if __name__ == "__main__":
    main()
