"""Build 1,600 pixel-aligned pairs across 200 diverse SKUs from data/mvp1000/train_crops.csv
for fine-tuning product.py refiner at 1K scale (ZERO val crops!).
"""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_diffusion_pairs import align_catalog_to_real_crop, sha256_file
from voldec.diffusion.sim_compose import segment_white_bg_foreground


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/datadrive/haoyu/VolDec"))
    ap.add_argument("--out-dir", type=Path, default=Path("/datadrive/haoyu/VolDec/results/1k/diffusion_full1k/pairs"))
    ap.add_argument("--n-skus", type=int, default=1000)
    ap.add_argument("--max-per-sku", type=int, default=8)
    ap.add_argument("--size", type=int, default=192)
    ap.add_argument("--exclude-clusters-json", type=Path, default=None, help="Optional JSON with unseen_clusters list to exclude")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    data_dir = args.root / "data" / "mvp1000"
    out_dir = args.out_dir
    for sub in ["src", "target", "mask"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    with open(data_dir / "skus.csv", encoding="utf-8") as f:
        skus = list(csv.DictReader(f))
    with open(data_dir / "train_crops.csv", encoding="utf-8") as f:
        tr_rows = list(csv.DictReader(f))
    with open(data_dir / "val_crops.csv", encoding="utf-8") as f:
        va_rows = list(csv.DictReader(f))

    if args.exclude_clusters_json is not None:
        with open(args.exclude_clusters_json, encoding="utf-8") as f:
            ex_clusters = set(json.load(f)["unseen_clusters"])
        before = len(skus)
        skus = [s for s in skus if s["cluster_id"] not in ex_clusters]
        print(f"Excluded {len(ex_clusters)} unseen clusters: {before} -> {len(skus)} SKUs", flush=True)

    # Stratified sample across ALL remaining SKUs (or specified --n-skus)
    if args.n_skus >= len(skus):
        chosen = list(skus)
        rng.shuffle(chosen)
        n_dev = max(40, int(0.20 * len(chosen)))
        dev_set = {s["sku_id"] for s in chosen[:n_dev]}
    else:
        easy = [s for s in skus if s["slice"] == "easy"]; rng.shuffle(easy)
        vol = [s for s in skus if s["slice"] == "volume"]; rng.shuffle(vol)
        flav = [s for s in skus if s["slice"] == "flavor"]; rng.shuffle(flav)
        n_e = int(0.4 * args.n_skus)
        n_v = (args.n_skus - n_e) // 2
        n_f = args.n_skus - n_e - n_v
        chosen = easy[:n_e] + vol[:n_v] + flav[:n_f]
        rng.shuffle(chosen)
        dev_set = {s["sku_id"] for s in chosen[: max(10, int(0.20 * len(chosen)))]}

    # Holdout scenes from val_crops
    holdout_path = out_dir / "holdout.csv"
    seen_val_scenes = set()
    with open(holdout_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["ProductId", "design", "scene", "sha256"])
        w.writeheader()
        for r in va_rows:
            sc = r.get("img_url") or ""
            if sc and sc not in seen_val_scenes:
                seen_val_scenes.add(sc)
                w.writerow({"ProductId": "HOLDOUT_SENTINEL", "design": "", "scene": sc, "sha256": ""})

    by_sku = defaultdict(list)
    for r in tr_rows:
        by_sku[r["product_id"]].append(r)

    ordered = [s for s in chosen if s["sku_id"] in dev_set] + [s for s in chosen if s["sku_id"] not in dev_set]
    dev_scenes, tr_scenes, used_sha, pair_rows = set(), set(), set(), []
    for s_idx, s in enumerate(ordered, 1):
        if s_idx % 100 == 0 or s_idx == len(ordered):
            print(f"  Progress: {s_idx}/{len(ordered)} SKUs, {len(pair_rows)} pairs built...", flush=True)
        sid = s["sku_id"]
        split = "dev" if sid in dev_set else "train"
        cat_path = Path(s["primary_catalog_path"])
        d_sha = sha256_file(cat_path)
        cat_rgb, cat_alpha = segment_white_bg_foreground(Image.open(cat_path).convert("RGB"))
        crops = list(by_sku[sid])
        rng.shuffle(crops)
        added = 0
        for idx, r in enumerate(crops):
            if added >= args.max_per_sku:
                break
            cp = Path(r["local_path"])
            if not cp.exists():
                continue
            sc = (r.get("img_url") or f"{sid}_{idx}").strip()
            if sc in seen_val_scenes:
                continue
            if split == "dev" and sc in tr_scenes:
                continue
            if split == "train" and sc in dev_scenes:
                continue
            real_rgb = np.asarray(Image.open(cp).convert("RGB"))
            src_u8, tgt_u8, msk_u8 = align_catalog_to_real_crop(cat_rgb, cat_alpha, real_rgb, size=args.size)
            t_sha = hashlib.sha256(tgt_u8.tobytes()).hexdigest()
            if t_sha in used_sha:
                continue
            used_sha.add(t_sha)
            stem = f"{sid}_{added:02d}"
            sp, tp, mp = out_dir / "src" / f"{stem}.png", out_dir / "target" / f"{stem}.png", out_dir / "mask" / f"{stem}.png"
            Image.fromarray(src_u8).save(sp)
            Image.fromarray(tgt_u8).save(tp)
            Image.fromarray(msk_u8, mode="L").save(mp)
            (dev_scenes if split == "dev" else tr_scenes).add(sc)
            pair_rows.append({
                "ProductId": sid, "split": split, "design": d_sha, "scene": sc,
                "source": "real_crop", "level": "high", "reason": "",
                "src": str(sp), "target": str(tp), "mask": str(mp),
            })
            added += 1

    pairs_csv = out_dir / "pairs.csv"
    with open(pairs_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["ProductId", "split", "design", "scene", "source", "level", "reason", "src", "target", "mask"])
        w.writeheader()
        w.writerows(pair_rows)
    n_tr = sum(1 for r in pair_rows if r["split"] == "train")
    n_dv = sum(1 for r in pair_rows if r["split"] == "dev")
    print(f"Built {pairs_csv}: {len(pair_rows)} pairs ({n_tr} train, {n_dv} dev)")


if __name__ == "__main__":
    main()
