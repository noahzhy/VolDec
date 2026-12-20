"""Build the 1,000-SKU VolDec Dataset (500 Easy + 250 Volume-Confused + 250 Flavor-Confused).

- Includes ALL 100 seed SKUs from data/mvp100/skus.csv (50 Easy + 25 Volume + 25 Flavor),
  reusing existing downloaded images via copy/symlink.
- Reconstructs full blacklist from sku_pms_export.csv (342 dup-barcode groups, 765 dup-name,
  anomaly sheet, -OTHER placeholders -> 4,103 blacklisted SKUs).
- Matches Volume_Confuse_Top500 & Flavor_Confuse_Top500 first, and if needed mines additional
  clean clusters directly from sku_pms_export.csv to reliably hit exact 500/250/250.
- Enforces STRICT zero same-SKU ImgUrl scene overlap between train_crops.csv and val_crops.csv.
- Routes Volume clusters into type_ar (AR spread >= 12%) vs type_microtext (AR spread < 12%).
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from io import BytesIO
import json
import os
from pathlib import Path
import random
import re
import sys
import time
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from PIL import Image, ImageDraw
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voldec.data.transforms import extract_foreground_bbox
from scripts.build_mvp_dataset import (
    VOL_UNIT_RE,
    build_name_clusters,
    load_catalog_and_blacklist,
    load_xlsx_sheets,
    make_session,
    scan_crop_csv,
)


PKG_TOKENS = [
    "PAPER BOX", "PLASTIC BOTTLE", "PLASTIC BAG", "PLASTIC BOX", "PLASTIC CAN",
    "IRON BOTTLE", "GLASS BOTTLE", "PAPER BAG", "HOSE ASSEMBLY", "TUBE",
    "SPRAY", "CARTON", "POUCH", "JAR", "TUB", "CANISTER",
]


def mine_extra_clusters_from_catalog(skus: dict, blacklist: set, exclude_vol_cids: set, exclude_flav_cids: set, existing_used: set):
    """Mine additional clean Volume & Flavor clusters directly from sku_pms_export.csv
    (beyond Top-500 excel sheets) so we comfortably exceed 250 Volume & 250 Flavor SKUs.
    """
    vol_groups = defaultdict(list)
    flav_groups = defaultdict(list)

    for sid, d in skus.items():
        if sid in blacklist or d["n_urls"] == 0 or sid in existing_used:
            continue
        nm = d["sku_name"].upper().strip()
        if nm.startswith("MULTI_") or not nm:
            continue
        toks = nm.split()
        if len(toks) < 4:
            continue
        brand = toks[0]
        pkg = next((p for p in PKG_TOKENS if p in nm), "")
        if not pkg:
            continue
        # Volume grouping: exact name stripped of volume tokens
        base = VOL_UNIT_RE.sub(" ", nm)
        base = re.sub(r"\([^)]*\)", " ", base)
        base = re.sub(r"\s+", " ", base).strip()
        if len(base) >= 12:
            vol_groups[(brand, pkg, base)].append(sid)

        # Flavor grouping: same brand + pkg + same primary volume + first 3 tokens
        m_vol = VOL_UNIT_RE.search(nm)
        if m_vol:
            vol_tok = re.sub(r"\s+", " ", m_vol.group(0)).strip()
            # Keep only bare number+unit
            m_bare = re.match(r"(\d+(?:\.\d+)?\s*(?:FL\s*OZ|OZ|ML|L|G|KG|LB|LBS|CT|COUNT|PACS|PACK|PK|SHEETS|WIPES|ROLLS|LOADS))", vol_tok, re.IGNORECASE)
            if m_bare:
                vstr = m_bare.group(1).upper()
                prefix3 = " ".join(toks[:3])
                flav_groups[(brand, pkg, vstr, prefix3)].append(sid)

    extra_vol = []
    idx = 0
    for (brand, pkg, base), sids in vol_groups.items():
        if len(sids) >= 2:
            cid = f"VC-EX-{idx:04d}"
            idx += 1
            if cid not in exclude_vol_cids:
                extra_vol.append({
                    "cluster_id": cid, "kind": "volume", "risk": "AutoMined",
                    "brand": brand, "category": "AUTO", "packaging": pkg,
                    "prefix": base[:40], "base": base, "sku_ids": sids,
                })

    extra_flav = []
    idx = 0
    for (brand, pkg, vstr, p3), sids in flav_groups.items():
        if len(sids) >= 2:
            cid = f"FC-EX-{idx:04d}"
            idx += 1
            if cid not in exclude_flav_cids:
                extra_flav.append({
                    "cluster_id": cid, "kind": "flavor", "risk": "AutoMined",
                    "brand": brand, "category": "AUTO", "packaging": pkg,
                    "same_vol": vstr, "stem": p3, "sku_ids": sids,
                })
    return extra_vol, extra_flav


def probe_catalog_sku_fast(session, sku_info: dict, max_urls: int = 2):
    valid_urls = []
    for u in sku_info["urls"]:
        try:
            r = session.get(u, timeout=7)
            if r.status_code == 200 and len(r.content) > 2048:
                im = Image.open(BytesIO(r.content)).convert("RGB")
                if min(im.size) >= 80:
                    valid_urls.append(u)
                    if len(valid_urls) >= max_urls:
                        break
        except Exception:
            continue
    return sku_info["sku_id"], valid_urls


def download_or_reuse_image(session, url: str, out_path: Path, reuse_path: Path | None = None, timeout: int = 12, min_side: int = 32):
    if out_path.exists() and out_path.stat().st_size > 1024:
        try:
            with Image.open(out_path) as im:
                return im.size
        except Exception:
            out_path.unlink(missing_ok=True)
    if reuse_path is not None and reuse_path.exists() and reuse_path.stat().st_size > 1024:
        try:
            with Image.open(reuse_path) as im:
                sz = im.size
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if not out_path.exists():
                os.symlink(reuse_path.resolve(), out_path)
            return sz
        except Exception:
            pass
    for attempt in range(3):
        try:
            r = session.get(url, timeout=timeout)
            if r.status_code != 200:
                return None
            im = Image.open(BytesIO(r.content)).convert("RGB")
            if min(im.size) < min_side:
                return None
            out_path.parent.mkdir(parents=True, exist_ok=True)
            im.save(out_path, format="JPEG", quality=92)
            return im.size
        except Exception:
            time.sleep(0.25 * (attempt + 1))
    return None


def render_1k_sanity_grid(sku_rows, tr_by_sku, out_path: Path):
    cell = 96
    pad = 4
    cols = 4
    sections = [
        ("EASY (sample 6 of 500)", [s for s in sku_rows if s["slice"] == "easy"][-6:]),
        ("VOLUME-CONFUSED (sample 8 of 250)", [s for s in sku_rows if s["slice"] == "volume"][-8:]),
        ("FLAVOR-CONFUSED (sample 8 of 250)", [s for s in sku_rows if s["slice"] == "flavor"][-8:]),
    ]
    total_rows = sum(len(items) for _, items in sections)
    header_h = 24
    W = cols * (cell + pad) + 275
    H = total_rows * (cell + pad) + len(sections) * header_h + 14
    canvas = Image.new("RGB", (W, H), (248, 249, 250))
    draw = ImageDraw.Draw(canvas)
    y = 6
    for title, items in sections:
        draw.rectangle([4, y, W - 4, y + header_h - 4], fill=(35, 50, 75))
        draw.text((10, y + 4), title, fill=(255, 255, 255))
        y += header_h
        for s in items:
            sid = s["sku_id"]
            label = f"{sid} [{s['cluster_id']}|{s['routing_type']}]\n{s['sku_name'][:38]}\n{s['sku_name'][38:76]}"
            draw.text((8, y + 8), label, fill=(20, 20, 20))
            imgs = [s["primary_catalog_path"]] + [c["local_path"] for c in tr_by_sku.get(sid, [])[:3]]
            for j, p in enumerate(imgs):
                x = 270 + j * (cell + pad)
                try:
                    im = Image.open(p).convert("RGB")
                    im.thumbnail((cell, cell), Image.BICUBIC)
                    tile = Image.new("RGB", (cell, cell), (255, 255, 255))
                    tile.paste(im, ((cell - im.width) // 2, (cell - im.height) // 2))
                    canvas.paste(tile, (x, y))
                except Exception:
                    pass
                color = (0, 120, 215) if j == 0 else (180, 180, 180)
                draw.rectangle([x, y, x + cell - 1, y + cell - 1], outline=color, width=2 if j == 0 else 1)
            y += cell + pad
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/datadrive/haoyu/VolDec"))
    ap.add_argument("--min-train", type=int, default=10)
    ap.add_argument("--min-val", type=int, default=4)
    ap.add_argument("--max-train-per-sku", type=int, default=20)
    ap.add_argument("--max-val-per-sku", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    root = args.root
    seed_dir = root / "data" / "mvp100"
    out_dir = root / "data" / "mvp1000"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load existing 100 seed SKUs
    with open(seed_dir / "skus.csv", encoding="utf-8") as f:
        seed_skus = list(csv.DictReader(f))
    seed_by_id = {s["sku_id"]: s for s in seed_skus}
    seed_easy = [(s["sku_id"], s["cluster_id"], "easy") for s in seed_skus if s["slice"] == "easy"]
    seed_vol = [(s["sku_id"], s["cluster_id"], "volume") for s in seed_skus if s["slice"] == "volume"]
    seed_flav = [(s["sku_id"], s["cluster_id"], "flavor") for s in seed_skus if s["slice"] == "flavor"]
    seed_ids = set(seed_by_id.keys())
    seed_cids = {s["cluster_id"] for s in seed_skus}
    print(f"[1/6] Loaded {len(seed_skus)} seed SKUs from mvp100: E={len(seed_easy)}, V={len(seed_vol)}, F={len(seed_flav)}")

    # 2. Load catalog, blacklist, Top-500 clusters + auto-mined extra clusters
    sheets = load_xlsx_sheets(root / "sku_confusion_analysis.xlsx")
    skus, blacklist, bl_stats = load_catalog_and_blacklist(
        root / "sku_pms_export.csv", sheets["anomalies"]
    )
    vol_clusters, flav_clusters, vol_sku_set, flav_sku_set = build_name_clusters(
        skus, blacklist, sheets["volume_top500"], sheets["flavor_top500"]
    )
    # Remove seed clusters from new cluster pool so we only add NEW clean clusters
    vol_clusters_new = [c for c in vol_clusters if c["cluster_id"] not in seed_cids]
    flav_clusters_new = [c for c in flav_clusters if c["cluster_id"] not in seed_cids]

    extra_vol, extra_flav = mine_extra_clusters_from_catalog(
        skus, blacklist, seed_cids | {c["cluster_id"] for c in vol_clusters},
        seed_cids | {c["cluster_id"] for c in flav_clusters}, seed_ids
    )
    print(f"  Top-500 new: V={len(vol_clusters_new)} clusters, F={len(flav_clusters_new)} clusters")
    print(f"  Auto-mined extra: V={len(extra_vol)} clusters, F={len(extra_flav)} clusters")

    all_conf_skus = (
        vol_sku_set | flav_sku_set
        | {s for c in extra_vol for s in c["sku_ids"]}
        | {s for c in extra_flav for s in c["sku_ids"]}
    )
    clean_easy_pool = {
        sid for sid, d in skus.items()
        if sid not in blacklist and d["n_urls"] > 0 and sid not in all_conf_skus and sid not in seed_ids
    }
    valid_universe = (all_conf_skus - seed_ids - blacklist) | clean_easy_pool
    print(f"  Scanning universe (new candidates): {len(valid_universe)} SKUs (Easy pool: {len(clean_easy_pool)})")

    # 3. Stream val_data.csv & train_data.csv once
    print("[2/6] Streaming val_data.csv and train_data.csv...")
    val_counts, val_samples = scan_crop_csv(
        root / "data" / "raw" / "val_data.csv", valid_universe, max_rows_per_sku=25, seed=args.seed
    )
    train_counts, train_samples = scan_crop_csv(
        root / "data" / "raw" / "train_data.csv",
        {s for s, c in val_counts.items() if c >= args.min_val},
        max_rows_per_sku=40,
        seed=args.seed,
    )
    eligible = {
        sid for sid in train_counts
        if train_counts[sid] >= args.min_train and val_counts[sid] >= args.min_val
    }
    print(f"  Eligible new SKUs (>={args.min_train} train, >={args.min_val} val): {len(eligible)}")

    session = make_session()
    url_cache = {}

    def select_clusters(cluster_lists, target_add: int, exclude_skus: set, kind: str):
        selected_skus = []
        selected_clusters = []
        used_skus = set(exclude_skus)
        used_brands = Counter()

        for pool_idx, clusters in enumerate(cluster_lists):
            if len(selected_skus) >= target_add:
                break
            scored = []
            for c in clusters:
                es = [s for s in c["sku_ids"] if s in eligible and s not in used_skus]
                if len(es) >= 2:
                    scored.append((c, es))
            rng.shuffle(scored)
            scored.sort(key=lambda x: (-min(len(x[1]), 4), -sum(min(train_counts[s], 25) for s in x[1][:4])))

            # Two passes for brand diversity
            for pass_num in (0, 1):
                if len(selected_skus) >= target_add:
                    break
                for c, _ in scored:
                    if len(selected_skus) >= target_add:
                        break
                    if any(sc["cluster_id"] == c["cluster_id"] for sc in selected_clusters):
                        continue
                    if pass_num == 0 and used_brands[c["brand"]] >= 2:
                        continue
                    es_sorted = sorted(
                        [s for s in c["sku_ids"] if s in eligible and s not in used_skus],
                        key=lambda s: -(train_counts[s] + val_counts[s]),
                    )
                    if len(es_sorted) < 2:
                        continue
                    need = target_add - len(selected_skus)
                    if need == 1:
                        # Append 1 sibling to an already-selected cluster if possible
                        continue
                    take_cap = min(3 if need >= 6 else need, need)
                    if need - take_cap == 1 and take_cap > 2:
                        take_cap -= 1
                    cands = [s for s in es_sorted[:6] if s not in url_cache]
                    if cands:
                        with ThreadPoolExecutor(max_workers=6) as ex:
                            for sid, urls in ex.map(lambda s: probe_catalog_sku_fast(session, skus[s], 2), cands):
                                url_cache[sid] = urls
                    ok = [s for s in es_sorted if url_cache.get(s)]
                    if len(ok) < 2:
                        continue
                    picked = ok[:take_cap]
                    if target_add - (len(selected_skus) + len(picked)) == 1:
                        if len(ok) >= len(picked) + 1:
                            picked = ok[: len(picked) + 1]
                        elif len(picked) > 2:
                            picked = picked[:-1]
                    for s in picked:
                        selected_skus.append((s, c["cluster_id"], kind))
                        used_skus.add(s)
                    selected_clusters.append({
                        "cluster_id": c["cluster_id"], "kind": kind,
                        "brand": c["brand"], "category": c["category"],
                        "packaging": c["packaging"], "sku_ids": picked,
                    })
                    used_brands[c["brand"]] += 1
                    if len(selected_clusters) % 15 == 0 or len(selected_skus) >= target_add:
                        print(f"    [{kind}] pool={pool_idx} clusters={len(selected_clusters)} -> +{len(selected_skus)}/{target_add}")
        # Handle edge remainder=1 by grabbing 1 valid sibling into an existing cluster
        if target_add - len(selected_skus) == 1:
            for pool in cluster_lists:
                for c in pool:
                    if any(sc["cluster_id"] == c["cluster_id"] for sc in selected_clusters):
                        rem = [s for s in c["sku_ids"] if s in eligible and s not in used_skus]
                        for s in rem:
                            if s not in url_cache:
                                _, url_cache[s] = probe_catalog_sku_fast(session, skus[s], 2)
                            if url_cache.get(s):
                                selected_skus.append((s, c["cluster_id"], kind))
                                used_skus.add(s)
                                for sc in selected_clusters:
                                    if sc["cluster_id"] == c["cluster_id"]:
                                        sc["sku_ids"].append(s)
                                break
                    if len(selected_skus) >= target_add:
                        break
                if len(selected_skus) >= target_add:
                    break
        return selected_skus, selected_clusters

    print("[3/6] Selecting +225 new Volume-Confused SKUs...")
    vol_add, vol_new_cls = select_clusters([vol_clusters_new, extra_vol], 225, set(seed_ids), "volume")
    used_all = set(seed_ids) | {s for s, _, _ in vol_add}
    print(f"  Added Volume SKUs: {len(vol_add)} across {len(vol_new_cls)} new clusters")

    print("[4/6] Selecting +225 new Flavor-Confused SKUs...")
    flav_add, flav_new_cls = select_clusters([flav_clusters_new, extra_flav], 225, used_all, "flavor")
    used_all |= {s for s, _, _ in flav_add}
    print(f"  Added Flavor SKUs: {len(flav_add)} across {len(flav_new_cls)} new clusters")

    print("[5/6] Selecting +450 new Easy SKUs...")
    easy_cands = [s for s in eligible if s in clean_easy_pool and s not in used_all]
    rng.shuffle(easy_cands)
    # Cap per brand for diversity
    brand_cnt = Counter()
    diversified = []
    overflow = []
    for s in easy_cands:
        b = skus[s]["sku_name"].split()[0].upper() if skus[s]["sku_name"].split() else ""
        if brand_cnt[b] < 4:
            diversified.append(s)
            brand_cnt[b] += 1
        else:
            overflow.append(s)
    ordered_easy = diversified + overflow
    easy_add = []
    batch_sz = 64
    cursor = 0
    with ThreadPoolExecutor(max_workers=20) as ex:
        while len(easy_add) < 450 and cursor < len(ordered_easy):
            chunk = ordered_easy[cursor : cursor + batch_sz]
            cursor += batch_sz
            futs = {ex.submit(probe_catalog_sku_fast, session, skus[s], 2): s for s in chunk}
            for fut in as_completed(futs):
                sid, urls = fut.result()
                if urls and len(easy_add) < 450:
                    url_cache[sid] = urls
                    easy_add.append((sid, f"EASY-{sid}", "easy"))
            if len(easy_add) % 100 < batch_sz or len(easy_add) >= 450:
                print(f"    [easy] +{len(easy_add)}/450")

    all_selected = seed_easy + easy_add + seed_vol + vol_add + seed_flav + flav_add
    print(f"  Total selected: {len(all_selected)} (E={len(seed_easy)+len(easy_add)}, V={len(seed_vol)+len(vol_add)}, F={len(seed_flav)+len(flav_add)})")
    assert len(all_selected) == 1000, f"Expected 1000 SKUs, got {len(all_selected)}"

    # Load existing mvp100 train/val records so we reuse their exact files & respect zero scene overlap
    seed_tr_by_sku = defaultdict(list)
    seed_va_by_sku = defaultdict(list)
    with open(seed_dir / "train_crops.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            seed_tr_by_sku[r["product_id"]].append(r)
    with open(seed_dir / "val_crops.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            seed_va_by_sku[r["product_id"]].append(r)

    print("[6/6] Downloading/reusing images with 32 threads (zero same-SKU scene overlap)...")
    jobs = []
    sku_rows = []
    train_records = []
    val_records = []

    for sid, cid, slc in all_selected:
        if sid in seed_by_id:
            # Reuse existing catalog + crops from mvp100 (capped cleanly for balanced 1K dataset)
            existing_cats = sorted((seed_dir / "catalog" / sid).glob("cat_*.jpg"))[:2]
            for idx, ep in enumerate(existing_cats):
                p = out_dir / "catalog" / sid / f"cat_{idx}.jpg"
                jobs.append(("cat", sid, "", p, ep))
            tr_list = list(seed_tr_by_sku[sid])[: args.max_train_per_sku]
            tr_scenes = {r["img_url"] for r in tr_list if r["img_url"]}
            for idx, r in enumerate(tr_list):
                p = out_dir / "train_crops" / sid / f"tr_{idx:03d}.jpg"
                jobs.append(("train", sid, r["crop_url"], p, Path(r["local_path"])))
                rec = dict(r)
                rec["local_path"] = str(p)
                train_records.append(rec)
            va_list = [r for r in seed_va_by_sku[sid] if not r["img_url"] or r["img_url"] not in tr_scenes][: args.max_val_per_sku]
            for idx, r in enumerate(va_list):
                p = out_dir / "val_crops" / sid / f"va_{idx:03d}.jpg"
                jobs.append(("val", sid, r["crop_url"], p, Path(r["local_path"])))
                rec = dict(r)
                rec["local_path"] = str(p)
                val_records.append(rec)
            s_old = seed_by_id[sid]
            sku_rows.append({
                "sku_id": sid, "barcode": s_old["barcode"], "sku_name": s_old["sku_name"],
                "slice": slc, "cluster_id": cid, "routing_type": s_old["routing_type"],
                "is_seed100": 1, "n_catalog_urls": len(existing_cats),
                "primary_catalog_path": str(out_dir / "catalog" / sid / "cat_0.jpg"),
                "raw_train_count": s_old["raw_train_count"], "raw_val_count": s_old["raw_val_count"],
            })
        else:
            cat_urls = url_cache[sid]
            for idx, u in enumerate(cat_urls):
                p = out_dir / "catalog" / sid / f"cat_{idx}.jpg"
                jobs.append(("cat", sid, u, p, None))
            tr_list = list(train_samples[sid])
            rng.shuffle(tr_list)
            tr_picked = tr_list[: args.max_train_per_sku]
            tr_scenes = {r["img_url"] for r in tr_picked if r["img_url"]}
            for idx, r in enumerate(tr_picked):
                p = out_dir / "train_crops" / sid / f"tr_{idx:03d}.jpg"
                jobs.append(("train", sid, r["crop_url"], p, None))
                rec = dict(r)
                rec.update({"local_path": str(p), "slice": slc, "cluster_id": cid})
                train_records.append(rec)
            va_list = [r for r in val_samples[sid] if not r["img_url"] or r["img_url"] not in tr_scenes]
            rng.shuffle(va_list)
            va_picked = va_list[: args.max_val_per_sku]
            for idx, r in enumerate(va_picked):
                p = out_dir / "val_crops" / sid / f"va_{idx:03d}.jpg"
                jobs.append(("val", sid, r["crop_url"], p, None))
                rec = dict(r)
                rec.update({"local_path": str(p), "slice": slc, "cluster_id": cid})
                val_records.append(rec)
            sku_rows.append({
                "sku_id": sid, "barcode": skus[sid]["barcode"], "sku_name": skus[sid]["sku_name"],
                "slice": slc, "cluster_id": cid,
                "routing_type": "easy" if slc == "easy" else ("flavor" if slc == "flavor" else "volume_pending"),
                "is_seed100": 0, "n_catalog_urls": len(cat_urls),
                "primary_catalog_path": str(out_dir / "catalog" / sid / "cat_0.jpg"),
                "raw_train_count": train_counts[sid], "raw_val_count": val_counts[sid],
            })

    print(f"  Processing {len(jobs)} images (reuse + download) with 32 threads...")
    ok_sizes = {}
    with ThreadPoolExecutor(max_workers=32) as ex:
        futs = {ex.submit(download_or_reuse_image, session, u, p, rp): str(p) for _, _, u, p, rp in jobs}
        done = 0
        for fut in as_completed(futs):
            done += 1
            kp = futs[fut]
            sz = fut.result()
            if sz is not None:
                ok_sizes[kp] = sz
            if done % 5000 == 0 or done == len(jobs):
                print(f"    progress: {done}/{len(jobs)} ({len(ok_sizes)} valid, {time.time()-t0:.0f}s)")

    def finalize_crops(records, out_csv: Path):
        kept = []
        by_sku = defaultdict(list)
        for r in records:
            lp = r["local_path"]
            if lp not in ok_sizes:
                continue
            w_px, h_px = ok_sizes[lp]
            try:
                xn, yn, xx, yx = float(r["xmin"]), float(r["ymin"]), float(r["xmax"]), float(r["ymax"])
                bw, bh = max(0.0, xx - xn), max(0.0, yx - yn)
                bdiag = float(np.sqrt(bw * bw + bh * bh))
            except Exception:
                bw = bh = bdiag = 0.0
            r["img_w"] = w_px
            r["img_h"] = h_px
            r["crop_ar"] = round(w_px / float(max(h_px, 1)), 4)
            r["bbox_w"] = round(bw, 5)
            r["bbox_h"] = round(bh, 5)
            r["bbox_diag"] = round(bdiag, 5)
            kept.append(r)
            by_sku[r["product_id"]].append(r)
        if kept:
            with open(out_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(kept[0].keys()))
                w.writeheader()
                w.writerows(kept)
        return kept, by_sku

    tr_kept, tr_by_sku = finalize_crops(train_records, out_dir / "train_crops.csv")
    va_kept, va_by_sku = finalize_crops(val_records, out_dir / "val_crops.csv")

    # Compute catalog foreground AR & route Volume clusters (spread >= 12% -> type_ar, else type_microtext)
    for s in sku_rows:
        sid = s["sku_id"]
        p0 = Path(s["primary_catalog_path"])
        if not p0.exists():
            cands = sorted((out_dir / "catalog" / sid).glob("cat_*.jpg"))
            if cands:
                p0 = cands[0]
                s["primary_catalog_path"] = str(p0)
        with Image.open(p0) as im:
            x0, y0, x1, y1 = extract_foreground_bbox(im)
            fg_ar = (x1 - x0) / float(max(y1 - y0, 1))
        s["cat_fg_ar"] = round(fg_ar, 4)
        s["n_train_dl"] = len(tr_by_sku[sid])
        s["n_val_dl"] = len(va_by_sku[sid])
        s["n_catalog_dl"] = len(list((out_dir / "catalog" / sid).glob("cat_*.jpg")))

    vol_cl_ars = defaultdict(list)
    for s in sku_rows:
        if s["slice"] == "volume":
            vol_cl_ars[s["cluster_id"]].append(s["cat_fg_ar"])
    cl_route = {}
    for cid, ars in vol_cl_ars.items():
        spread = (max(ars) - min(ars)) / max(float(np.mean(ars)), 1e-4)
        cl_route[cid] = "type_ar" if spread >= 0.12 else "type_microtext"
    for s in sku_rows:
        if s["slice"] == "volume":
            s["routing_type"] = cl_route[s["cluster_id"]]

    with open(out_dir / "skus.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sku_rows[0].keys()))
        w.writeheader()
        w.writerows(sku_rows)

    # Verify zero same-SKU scene overlap
    tr_by_s = defaultdict(set)
    for r in tr_kept:
        if r["img_url"]:
            tr_by_s[r["product_id"]].add(r["img_url"])
    same_sku_ov = sum(1 for r in va_kept if r["img_url"] and r["img_url"] in tr_by_s[r["product_id"]])

    payload = {
        "sku_count": len(sku_rows),
        "seed100_included": sum(int(s["is_seed100"]) for s in sku_rows),
        "slice_counts": dict(Counter(s["slice"] for s in sku_rows)),
        "volume_clusters_count": len({s["cluster_id"] for s in sku_rows if s["slice"] == "volume"}),
        "flavor_clusters_count": len({s["cluster_id"] for s in sku_rows if s["slice"] == "flavor"}),
        "volume_routing_counts": dict(Counter(s["routing_type"] for s in sku_rows if s["slice"] == "volume")),
        "train_crops_total": len(tr_kept),
        "val_crops_total": len(va_kept),
        "same_sku_scene_overlap": same_sku_ov,
        "elapsed_sec": round(time.time() - t0, 1),
        "blacklist_stats": bl_stats,
    }
    with open(out_dir / "twin_clusters.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print("\n=== MVP-1000 DATASET COMPLETE ===")
    print(json.dumps(payload, indent=2, ensure_ascii=False))

    render_1k_sanity_grid(sku_rows, tr_by_sku, root / "results" / "1k" / "figures" / "data_1k_sanity_grid.png")


if __name__ == "__main__":
    main()
