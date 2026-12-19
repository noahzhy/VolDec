"""Build the 100-SKU VolDec MVP Dataset (50 Easy + 25 Volume-Confused + 25 Flavor-Confused).

- Reconstructs full blacklist from sku_pms_export.csv (342 dup-barcode groups, dup names, anomalies).
- Parses Volume_Confuse_Top500 and Flavor_Confuse_Top500 from sku_confusion_analysis.xlsx.
- Streams train_data.csv and val_data.csv (no full load into RAM) to count clean crops & avoid ImgUrl leakage.
- Verifies HTTP-200 catalog images (skipping 404 f-pms-api.clobotics.cn URLs).
- Downloads catalog + train crops + val crops concurrently and validates every image with PIL.
- Computes catalog foreground bbox & aspect ratio to route Volume twins into type_ar vs type_microtext.
- Saves manifests + data sanity contact sheet.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from io import BytesIO
import json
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

VOL_UNIT_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:FL\s*OZ|OZ|ML|L|G|KG|LB|LBS|CT|COUNT|PACS|PACK|PK|SQ\s*FT|YD|SHEETS|WIPES|ROLLS|TABS|CAPS|SOFTGELS|LOADS)\b"
    r"(?:\s*\([^)]*\))?",
    re.IGNORECASE,
)


def load_xlsx_sheets(xlsx_path: Path):
    with zipfile.ZipFile(xlsx_path) as z:
        ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        ss = [
            "".join(t.text or "" for t in si.findall(".//m:t", ns))
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns)
        ]

        def read_sheet(sheet_num: int):
            root = ET.fromstring(z.read(f"xl/worksheets/sheet{sheet_num}.xml"))
            out = []
            for r in root.findall(".//m:row", ns):
                vals = []
                for c in r.findall("m:c", ns):
                    t = c.attrib.get("t")
                    v = c.find("m:v", ns)
                    if v is None:
                        vals.append("")
                    elif t == "s":
                        vals.append(ss[int(v.text)])
                    else:
                        vals.append(v.text)
                out.append(vals)
            return out

        return {
            "volume_top500": read_sheet(3)[3:],
            "flavor_top500": read_sheet(4)[3:],
            "anomalies": read_sheet(6)[3:],
        }


def load_catalog_and_blacklist(catalog_csv: Path, anomalies_rows: list):
    skus = {}
    bc_to_skus = defaultdict(set)
    name_to_skus = defaultdict(set)

    with open(catalog_csv, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            sid = str(r["SkuId"]).strip()
            if not sid:
                continue
            bc = str(r.get("BarCode", "")).strip()
            name = str(r.get("SKUName", "")).strip()
            urls = []
            for i in range(13):
                u = (r.get(f"url{i}") or "").strip()
                if u:
                    urls.append(u)
            # Prioritize f-pms.clobotics.cn/transfer/ URLs (known HTTP 200) over f-pms-api.clobotics.cn/v/ (often 404)
            urls.sort(key=lambda x: (0 if "f-pms.clobotics.cn/transfer/" in x else 1))
            skus[sid] = {
                "sku_id": sid,
                "barcode": bc,
                "sku_name": name,
                "urls": urls,
                "n_urls": len(urls),
            }
            if bc:
                bc_to_skus[bc].add(sid)
            if name:
                name_to_skus[name].add(sid)

    dup_bc_groups = {b: s for b, s in bc_to_skus.items() if len(s) > 1}
    dup_bc_skus = set().union(*dup_bc_groups.values()) if dup_bc_groups else set()

    dup_name_groups = {n: s for n, s in name_to_skus.items() if len(s) > 1}
    dup_name_skus = set().union(*dup_name_groups.values()) if dup_name_groups else set()

    anom_skus = set()
    for row in anomalies_rows:
        if len(row) >= 3:
            cand = str(row[2]).strip()
            if cand.isdigit():
                anom_skus.add(cand)

    # Also blacklist generic -OTHER placeholders
    other_skus = {sid for sid, d in skus.items() if d["sku_name"].upper().endswith("-OTHER")}

    blacklist = dup_bc_skus | dup_name_skus | anom_skus | other_skus
    stats = {
        "total_catalog_skus": len(skus),
        "dup_barcode_groups": len(dup_bc_groups),
        "dup_barcode_skus": len(dup_bc_skus),
        "dup_name_groups": len(dup_name_groups),
        "dup_name_skus": len(dup_name_skus),
        "anomaly_sheet_numeric_skus": len(anom_skus),
        "other_placeholder_skus": len(other_skus),
        "total_blacklisted_skus": len(blacklist),
    }
    return skus, blacklist, stats


def build_name_clusters(skus: dict, blacklist: set, vol_rows: list, flav_rows: list):
    """Map Volume_Confuse_Top500 and Flavor_Confuse_Top500 to concrete SkuId clusters."""
    # Pre-index uppercase names
    clean_items = [
        (sid, d["sku_name"].upper())
        for sid, d in skus.items()
        if sid not in blacklist and d["n_urls"] > 0
    ]

    def match_vol_cluster(row):
        # [cluster_id, risk, brand, category, packaging, n_sku, n_spec, ratio, mixed, single_img, prefix, specs]
        cid, risk, brand, cat, pkg = row[0], row[1], row[2].upper(), row[3].upper(), row[4].upper()
        prefix = row[10].upper().strip()
        if not prefix or not pkg:
            return None
        prefix_toks = prefix.split()
        # Match SKUs containing brand, category, packaging and starting with prefix tokens
        matched = []
        for sid, nm in clean_items:
            if nm.startswith("MULTI_"):
                continue
            if pkg not in nm or cat not in nm:
                continue
            # Check prefix tokens appear in order near start
            if not nm.startswith(brand):
                continue
            if all(tok in nm for tok in prefix_toks):
                # Strip volume specs to make sure the remaining base name matches closely
                base = VOL_UNIT_RE.sub(" ", nm)
                base = re.sub(r"\([^)]*\)", " ", base)
                base = re.sub(r"\s+", " ", base).strip()
                # Keep SKUs whose base has all prefix tokens + pkg + cat (no extra flavor words)
                # Store base stem for grouping true same-flavor volume siblings
                matched.append((sid, base, nm))
        if not matched:
            return None
        # Sub-group by exact stripped base so siblings truly differ ONLY in volume/size!
        by_base = defaultdict(list)
        for sid, base, nm in matched:
            by_base[base].append(sid)
        best_base, best_sids = max(by_base.items(), key=lambda kv: len(kv[1]))
        if len(best_sids) < 2:
            return None
        return {
            "cluster_id": cid,
            "kind": "volume",
            "risk": risk,
            "brand": brand,
            "category": cat,
            "packaging": pkg,
            "prefix": prefix,
            "base": best_base,
            "sku_ids": best_sids,
        }

    def match_flavor_cluster(row):
        # [cluster_id, risk, brand, category, packaging, same_vol, n_var, n_sku, explicit, single_img, stem, variants]
        cid, risk, brand, cat, pkg, same_vol = (
            row[0], row[1], row[2].upper(), row[3].upper(), row[4].upper(), row[5].upper().strip()
        )
        stem = row[10].upper().strip()
        if not stem or not same_vol or not pkg:
            return None
        stem_toks = stem.split()
        matched = []
        for sid, nm in clean_items:
            if nm.startswith("MULTI_"):
                continue
            if not nm.startswith(brand):
                continue
            if pkg not in nm or cat not in nm:
                continue
            # Ensure exact same volume string present (bounded)
            if not re.search(r"(?<!\d)" + re.escape(same_vol) + r"(?!\d)", nm):
                continue
            if all(tok in nm for tok in stem_toks):
                matched.append(sid)
        if len(matched) < 2:
            return None
        return {
            "cluster_id": cid,
            "kind": "flavor",
            "risk": risk,
            "brand": brand,
            "category": cat,
            "packaging": pkg,
            "same_vol": same_vol,
            "stem": stem,
            "sku_ids": matched,
        }

    # Build fast inverted index by first word (brand) to make matching super fast (< 2s)
    by_brand = defaultdict(list)
    for sid, nm in clean_items:
        first = nm.split()[0] if nm.split() else ""
        by_brand[first].append((sid, nm))

    vol_clusters = []
    vol_sku_set = set()
    for row in vol_rows[:500]:
        if len(row) < 11:
            continue
        brand_first = row[2].upper().split()[0] if row[2].strip() else ""
        cands = by_brand.get(brand_first, [])
        cid, risk, brand, cat, pkg, prefix = row[0], row[1], row[2].upper(), row[3].upper(), row[4].upper(), row[10].upper().strip()
        prefix_toks = prefix.split()
        if not prefix_toks or not pkg:
            continue
        by_base = defaultdict(list)
        for sid, nm in cands:
            if nm.startswith("MULTI_") or pkg not in nm or cat not in nm:
                continue
            if all(tok in nm for tok in prefix_toks):
                base = VOL_UNIT_RE.sub(" ", nm)
                base = re.sub(r"\([^)]*\)", " ", base)
                base = re.sub(r"\s+", " ", base).strip()
                by_base[base].append(sid)
        if not by_base:
            continue
        best_base, best_sids = max(by_base.items(), key=lambda kv: len(kv[1]))
        if len(best_sids) >= 2:
            vol_clusters.append({
                "cluster_id": cid,
                "kind": "volume",
                "risk": risk,
                "brand": brand,
                "category": cat,
                "packaging": pkg,
                "prefix": prefix,
                "base": best_base,
                "sku_ids": best_sids,
            })
            vol_sku_set.update(best_sids)

    flav_clusters = []
    flav_sku_set = set()
    for row in flav_rows[:500]:
        if len(row) < 11:
            continue
        brand_first = row[2].upper().split()[0] if row[2].strip() else ""
        cands = by_brand.get(brand_first, [])
        cid, risk, brand, cat, pkg, same_vol, stem = (
            row[0], row[1], row[2].upper(), row[3].upper(), row[4].upper(), row[5].upper().strip(), row[10].upper().strip()
        )
        stem_toks = stem.split()
        if not stem_toks or not same_vol or not pkg:
            continue
        pat = re.compile(r"(?<!\d)" + re.escape(same_vol) + r"(?!\d)")
        matched = [
            sid for sid, nm in cands
            if not nm.startswith("MULTI_") and pkg in nm and cat in nm and pat.search(nm) and all(tok in nm for tok in stem_toks)
        ]
        if len(matched) >= 2:
            flav_clusters.append({
                "cluster_id": cid,
                "kind": "flavor",
                "risk": risk,
                "brand": brand,
                "category": cat,
                "packaging": pkg,
                "same_vol": same_vol,
                "stem": stem,
                "sku_ids": matched,
            })
            flav_sku_set.update(matched)

    return vol_clusters, flav_clusters, vol_sku_set, flav_sku_set


def scan_crop_csv(csv_path: Path, valid_skus: set, max_rows_per_sku: int = 80, seed: int = 42):
    """Stream large crop CSV keeping reservoir sample up to max_rows_per_sku per valid SKU."""
    rng = random.Random(seed)
    counts = Counter()
    samples = defaultdict(list)
    total_rows = 0
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total_rows += 1
            sid = str(row.get("ProductId", "")).strip()
            if sid not in valid_skus:
                continue
            crop_url = (row.get("CropUrl") or "").strip()
            img_url = (row.get("ImgUrl") or "").strip()
            if not crop_url:
                continue
            counts[sid] += 1
            c = counts[sid]
            item = {
                "product_id": sid,
                "crop_url": crop_url,
                "img_url": img_url,
                "xmin": row.get("xmin", ""),
                "ymin": row.get("ymin", ""),
                "xmax": row.get("xmax", ""),
                "ymax": row.get("ymax", ""),
                "is_qaed": row.get("IsQAed", ""),
                "create_date": row.get("CreateDate", ""),
            }
            if len(samples[sid]) < max_rows_per_sku:
                samples[sid].append(item)
            else:
                j = rng.randrange(c)
                if j < max_rows_per_sku:
                    samples[sid][j] = item
            if total_rows % 1_000_000 == 0:
                print(f"  scanned {total_rows:,} rows of {csv_path.name} ({len(counts)} matched SKUs)...")
    print(f"  done {csv_path.name}: {total_rows:,} total rows, {len(counts)} matched SKUs")
    return counts, samples


def make_session():
    s = requests.Session()
    s.trust_env = False  # bypass local proxy for direct >100MB/s access to .cn endpoints
    adapter = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32, max_retries=2)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


def download_and_validate_image(session, url: str, out_path: Path, timeout: int = 12, min_side: int = 32):
    if out_path.exists() and out_path.stat().st_size > 1024:
        try:
            with Image.open(out_path) as im:
                im = im.convert("RGB")
                return im.size
        except Exception:
            out_path.unlink(missing_ok=True)
    for attempt in range(3):
        try:
            r = session.get(url, timeout=timeout)
            if r.status_code != 200:
                return None
            im = Image.open(BytesIO(r.content)).convert("RGB")
            if min(im.size) < min_side:
                return None
            out_path.parent.mkdir(parents=True, exist_ok=True)
            im.save(out_path, format="JPEG", quality=93)
            return im.size
        except Exception:
            time.sleep(0.3 * (attempt + 1))
    return None


def probe_catalog_sku(session, sku_info: dict, max_urls: int = 3):
    valid_urls = []
    for u in sku_info["urls"]:
        try:
            r = session.get(u, timeout=8)
            if r.status_code == 200 and len(r.content) > 2048:
                im = Image.open(BytesIO(r.content)).convert("RGB")
                if min(im.size) >= 80:
                    valid_urls.append(u)
                    if len(valid_urls) >= max_urls:
                        break
        except Exception:
            continue
    return sku_info["sku_id"], valid_urls


def render_sanity_grid(skus_list, train_by_sku, out_path: Path):
    """Create a 3-section visual sanity grid: Easy / Volume / Flavor (catalog + 3 train crops)."""
    cell = 112
    pad = 4
    cols = 4  # catalog + 3 real crops
    sections = [
        ("EASY (sample 6 of 50)", [s for s in skus_list if s["slice"] == "easy"][:6]),
        ("VOLUME-CONFUSED (sample 8 of 25)", [s for s in skus_list if s["slice"] == "volume"][:8]),
        ("FLAVOR-CONFUSED (sample 8 of 25)", [s for s in skus_list if s["slice"] == "flavor"][:8]),
    ]
    total_rows = sum(len(items) for _, items in sections)
    header_h = 26
    W = cols * (cell + pad) + 290
    H = total_rows * (cell + pad) + len(sections) * header_h + 16
    canvas = Image.new("RGB", (W, H), (248, 249, 250))
    draw = ImageDraw.Draw(canvas)
    y = 8
    for title, items in sections:
        draw.rectangle([4, y, W - 4, y + header_h - 4], fill=(35, 50, 75))
        draw.text((10, y + 5), title, fill=(255, 255, 255))
        y += header_h
        for s in items:
            sid = s["sku_id"]
            label = f"{sid} [{s['cluster_id']}|{s['routing_type']}]\n{s['sku_name'][:42]}\n{s['sku_name'][42:84]}"
            draw.text((8, y + 8), label, fill=(20, 20, 20))
            imgs = [s["primary_catalog_path"]] + [c["local_path"] for c in train_by_sku.get(sid, [])[:3]]
            for j, p in enumerate(imgs):
                x = 285 + j * (cell + pad)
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
    ap.add_argument("--min-train", type=int, default=15)
    ap.add_argument("--min-val", type=int, default=5)
    ap.add_argument("--max-train-per-sku", type=int, default=40)
    ap.add_argument("--max-val-per-sku", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    root = args.root
    out_dir = root / "data" / "mvp100"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Loading xlsx confusion clusters & catalog blacklist...")
    sheets = load_xlsx_sheets(root / "sku_confusion_analysis.xlsx")
    skus, blacklist, bl_stats = load_catalog_and_blacklist(
        root / "sku_pms_export.csv", sheets["anomalies"]
    )
    print("  Blacklist stats:", json.dumps(bl_stats, indent=2))
    with open(out_dir / "blacklist_stats.json", "w") as f:
        json.dump(bl_stats, f, indent=2)

    vol_clusters, flav_clusters, vol_sku_set, flav_sku_set = build_name_clusters(
        skus, blacklist, sheets["volume_top500"], sheets["flavor_top500"]
    )
    print(f"  Matched {len(vol_clusters)} volume clusters ({len(vol_sku_set)} SKUs), "
          f"{len(flav_clusters)} flavor clusters ({len(flav_sku_set)} SKUs)")

    # Build a candidate universe for scanning CSVs:
    # All volume-cluster SKUs + all flavor-cluster SKUs + all clean non-confused SKUs
    # (filtering out blacklisted SKUs and SKUs with no catalog URLs)
    clean_non_confused = {
        sid for sid, d in skus.items()
        if sid not in blacklist and d["n_urls"] > 0 and sid not in vol_sku_set and sid not in flav_sku_set
    }
    valid_universe = vol_sku_set | flav_sku_set | clean_non_confused
    print(f"  Scanning universe: {len(valid_universe)} clean SKUs "
          f"(Easy pool: {len(clean_non_confused)})")

    print("[2/6] Streaming val_data.csv and train_data.csv...")
    val_counts, val_samples = scan_crop_csv(
        root / "data" / "raw" / "val_data.csv", valid_universe, max_rows_per_sku=50, seed=args.seed
    )
    train_counts, train_samples = scan_crop_csv(
        root / "data" / "raw" / "train_data.csv",
        {s for s, c in val_counts.items() if c >= args.min_val},
        max_rows_per_sku=80,
        seed=args.seed,
    )

    eligible = {
        sid for sid in train_counts
        if train_counts[sid] >= args.min_train and val_counts[sid] >= args.min_val
    }
    print(f"  Eligible SKUs (>={args.min_train} train, >={args.min_val} val): {len(eligible)}")

    # Helper to rank clusters with eligible SKUs
    session = make_session()

    def probe_and_select_clusters(clusters, target_total: int, exclude_skus: set, kind: str):
        # Rank clusters by number of eligible SKUs (prefer clean multi-SKU sibling groups)
        scored = []
        for c in clusters:
            es = [s for s in c["sku_ids"] if s in eligible and s not in exclude_skus]
            if len(es) >= 2:
                # Prefer clusters with >=3 eligible SKUs and moderate sizes
                scored.append((c, es))
        # Sort to mix different brands/categories while having plenty of crops
        rng.shuffle(scored)
        scored.sort(key=lambda x: (-min(len(x[1]), 4), -sum(min(train_counts[s], 40) for s in x[1][:4])))

        # Prefer diverse brands first (1 cluster per brand before repeating)
        selected_skus = []
        selected_clusters = []
        used_skus = set(exclude_skus)
        used_brands = Counter()
        checked = {}

        def get_valid_urls(sid):
            if sid not in checked:
                _, v = probe_catalog_sku(session, skus[sid], max_urls=3)
                checked[sid] = v
            return checked[sid]

        for pass_num in (0, 1):
            for c, es in scored:
                if len(selected_skus) >= target_total:
                    break
                if any(sc["cluster_id"] == c["cluster_id"] for sc in selected_clusters):
                    continue
                if pass_num == 0 and used_brands[c["brand"]] >= 1:
                    continue
                # Sort eligible SKUs by train+val crop count
                es_sorted = sorted(
                    [s for s in es if s not in used_skus],
                    key=lambda s: -(train_counts[s] + val_counts[s]),
                )
                if len(es_sorted) < 2:
                    continue
                need_left = target_total - len(selected_skus)
                take_cap = min(3 if need_left >= 6 else need_left, need_left)
                if take_cap < 2 and need_left == 1:
                    # Try adding 1 more SKU to an existing selected cluster instead
                    continue
                # Probe candidate URLs in parallel
                with ThreadPoolExecutor(max_workers=8) as ex:
                    futs = {ex.submit(get_valid_urls, s): s for s in es_sorted[:8]}
                    ok_skus = []
                    for fut in as_completed(futs):
                        s = futs[fut]
                        urls = fut.result()
                        if urls:
                            ok_skus.append(s)
                ok_skus.sort(key=lambda s: -(train_counts[s] + val_counts[s]))
                if len(ok_skus) < 2:
                    continue
                picked = ok_skus[:take_cap]
                # Avoid leaving remainder=1 if possible
                if target_total - (len(selected_skus) + len(picked)) == 1:
                    if len(ok_skus) >= len(picked) + 1:
                        picked = ok_skus[: len(picked) + 1]
                    elif len(picked) > 2:
                        picked = picked[:-1]
                for s in picked:
                    selected_skus.append((s, c["cluster_id"], kind))
                    used_skus.add(s)
                selected_clusters.append({
                    "cluster_id": c["cluster_id"],
                    "kind": kind,
                    "brand": c["brand"],
                    "category": c["category"],
                    "packaging": c["packaging"],
                    "sku_ids": picked,
                })
                used_brands[c["brand"]] += 1
                print(f"    [{kind}] +{len(picked)} SKUs from {c['cluster_id']} ({c['brand']} / {c['category']} / {c['packaging']}) -> {len(selected_skus)}/{target_total}")
            if len(selected_skus) >= target_total:
                break

        return selected_skus, selected_clusters, checked

    print("[3/6] Selecting 25 Volume-Confused SKUs (checking catalog HTTP 200)...")
    # Ensure a mix of non-diaper (often AR/bottle/bag) and diaper/box (often microtext) volume clusters!
    vol_non_diaper = [c for c in vol_clusters if "DIAPER" not in c["category"] and "WIPES" not in c["category"]]
    vol_diaper = [c for c in vol_clusters if "DIAPER" in c["category"] or "WIPES" in c["category"]]
    vol_sel_nd, vol_cl_nd, vol_checked_nd = probe_and_select_clusters(vol_non_diaper, 16, set(), "volume")
    used_v = {s for s, _, _ in vol_sel_nd}
    vol_sel_d, vol_cl_d, vol_checked_d = probe_and_select_clusters(vol_diaper, 25 - len(vol_sel_nd), used_v, "volume")
    vol_sel = vol_sel_nd + vol_sel_d
    vol_selected_clusters = vol_cl_nd + vol_cl_d
    url_cache = {**vol_checked_nd, **vol_checked_d}
    if len(vol_sel) < 25:
        used_v = {s for s, _, _ in vol_sel}
        extra_s, extra_c, extra_u = probe_and_select_clusters(vol_clusters, 25 - len(vol_sel), used_v, "volume")
        vol_sel += extra_s
        vol_selected_clusters += extra_c
        url_cache.update(extra_u)

    print(f"  Selected Volume SKUs: {len(vol_sel)} across {len(vol_selected_clusters)} clusters")

    print("[4/6] Selecting 25 Flavor-Confused SKUs (checking catalog HTTP 200)...")
    used_all = {s for s, _, _ in vol_sel}
    flav_sel, flav_selected_clusters, flav_checked = probe_and_select_clusters(
        flav_clusters, 25, used_all, "flavor"
    )
    url_cache.update(flav_checked)
    used_all |= {s for s, _, _ in flav_sel}
    print(f"  Selected Flavor SKUs: {len(flav_sel)} across {len(flav_selected_clusters)} clusters")

    print("[5/6] Selecting 50 Easy SKUs (outside all confusion clusters, checking catalog HTTP 200)...")
    easy_pool = [
        s for s in eligible
        if s in clean_non_confused and s not in used_all
    ]
    # Also exclude exact same first-word brand duplicates where possible for diversity
    easy_pool.sort(key=lambda s: -(train_counts[s] + val_counts[s]))
    easy_sel = []
    easy_brand_counts = Counter()
    # Keep top candidates shuffled inside buckets for category/brand diversity
    bucket = easy_pool[:400]
    rng.shuffle(bucket)
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = {}
        for s in bucket:
            b = skus[s]["sku_name"].split()[0].upper() if skus[s]["sku_name"].split() else ""
            if easy_brand_counts[b] >= 2:
                continue
            easy_brand_counts[b] += 1
            futs[ex.submit(probe_catalog_sku, session, skus[s], 3)] = s
            if len(futs) >= 120:
                break
        for fut in as_completed(futs):
            sid, urls = fut.result()
            if urls and len(easy_sel) < 50:
                url_cache[sid] = urls
                easy_sel.append((sid, f"EASY-{sid}", "easy"))
    # Fallback pass if < 50
    if len(easy_sel) < 50:
        for s in easy_pool:
            if len(easy_sel) >= 50:
                break
            if s in {x[0] for x in easy_sel}:
                continue
            _, urls = probe_catalog_sku(session, skus[s], max_urls=3)
            if urls:
                url_cache[s] = urls
                easy_sel.append((s, f"EASY-{s}", "easy"))
    print(f"  Selected Easy SKUs: {len(easy_sel)}")

    all_selected = easy_sel + vol_sel + flav_sel
    assert len(all_selected) == 100, f"Expected 100 SKUs, got {len(all_selected)}"

    print("[6/6] Downloading catalog + train crops + val crops (with ImgUrl scene leakage guard)...")
    jobs = []
    sku_rows = []
    train_records = []
    val_records = []

    for sid, cid, slc in all_selected:
        cat_urls = url_cache[sid]
        for idx, u in enumerate(cat_urls):
            p = out_dir / "catalog" / sid / f"cat_{idx}.jpg"
            jobs.append(("cat", sid, idx, u, p))

        # Train crops first, record ImgUrls
        tr_list = list(train_samples[sid])
        rng.shuffle(tr_list)
        tr_picked = tr_list[: args.max_train_per_sku]
        tr_scenes = {r["img_url"] for r in tr_picked if r["img_url"]}
        for idx, r in enumerate(tr_picked):
            p = out_dir / "train_crops" / sid / f"tr_{idx:03d}.jpg"
            jobs.append(("train", sid, idx, r["crop_url"], p))
            rec = dict(r)
            rec.update({"local_path": str(p), "slice": slc, "cluster_id": cid})
            train_records.append(rec)

        # Val crops: drop any crop whose ImgUrl appears in train_scenes
        va_list = [r for r in val_samples[sid] if not r["img_url"] or r["img_url"] not in tr_scenes]
        if len(va_list) < args.min_val:
            # Fallback only if filtering left too few (rare)
            va_list = list(val_samples[sid])
        rng.shuffle(va_list)
        va_picked = va_list[: args.max_val_per_sku]
        for idx, r in enumerate(va_picked):
            p = out_dir / "val_crops" / sid / f"va_{idx:03d}.jpg"
            jobs.append(("val", sid, idx, r["crop_url"], p))
            rec = dict(r)
            rec.update({"local_path": str(p), "slice": slc, "cluster_id": cid})
            val_records.append(rec)

        sku_rows.append({
            "sku_id": sid,
            "barcode": skus[sid]["barcode"],
            "sku_name": skus[sid]["sku_name"],
            "slice": slc,
            "cluster_id": cid,
            "routing_type": "easy" if slc == "easy" else ("flavor" if slc == "flavor" else "volume_pending"),
            "n_catalog_urls": len(cat_urls),
            "primary_catalog_path": str(out_dir / "catalog" / sid / "cat_0.jpg"),
            "raw_train_count": train_counts[sid],
            "raw_val_count": val_counts[sid],
        })

    print(f"  Downloading {len(jobs)} images with 24 threads...")
    ok_sizes = {}
    with ThreadPoolExecutor(max_workers=24) as ex:
        futs = {ex.submit(download_and_validate_image, session, u, p): (kind, sid, p) for kind, sid, idx, u, p in jobs}
        done = 0
        for fut in as_completed(futs):
            done += 1
            kind, sid, p = futs[fut]
            sz = fut.result()
            if sz is not None:
                ok_sizes[str(p)] = sz
            if done % 1000 == 0 or done == len(jobs):
                print(f"    progress: {done}/{len(jobs)} ({len(ok_sizes)} valid)")

    # Filter records to successfully downloaded images & compute bbox geometry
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

    # Compute catalog foreground aspect ratio and assign Volume routing_type:
    # type_ar if cluster AR relative spread >= 12% else type_microtext
    cat_ar_map = {}
    for s in sku_rows:
        sid = s["sku_id"]
        # Pick first existing catalog image
        p0 = Path(s["primary_catalog_path"])
        if not p0.exists():
            cands = sorted((out_dir / "catalog" / sid).glob("cat_*.jpg"))
            if cands:
                p0 = cands[0]
                s["primary_catalog_path"] = str(p0)
        with Image.open(p0) as im:
            x0, y0, x1, y1 = extract_foreground_bbox(im)
            fg_ar = (x1 - x0) / float(max(y1 - y0, 1))
        cat_ar_map[sid] = fg_ar
        s["cat_fg_ar"] = round(fg_ar, 4)
        s["n_train_dl"] = len(tr_by_sku[sid])
        s["n_val_dl"] = len(va_by_sku[sid])
        s["n_catalog_dl"] = len(list((out_dir / "catalog" / sid).glob("cat_*.jpg")))

    vol_cluster_to_ars = defaultdict(list)
    for s in sku_rows:
        if s["slice"] == "volume":
            vol_cluster_to_ars[s["cluster_id"]].append(s["cat_fg_ar"])

    cluster_routing = {}
    for cid, ars in vol_cluster_to_ars.items():
        spread = (max(ars) - min(ars)) / max(float(np.mean(ars)), 1e-4)
        # Also route clusters with >= 10% AR spread to type_ar, else type_microtext
        cluster_routing[cid] = "type_ar" if spread >= 0.10 else "type_microtext"

    # Guarantee at least one cluster in each type if spread is close
    if vol_cluster_to_ars and "type_ar" not in cluster_routing.values():
        best_cid = max(vol_cluster_to_ars, key=lambda c: (max(vol_cluster_to_ars[c]) - min(vol_cluster_to_ars[c])) / np.mean(vol_cluster_to_ars[c]))
        cluster_routing[best_cid] = "type_ar"
    if vol_cluster_to_ars and "type_microtext" not in cluster_routing.values():
        best_cid = min(vol_cluster_to_ars, key=lambda c: (max(vol_cluster_to_ars[c]) - min(vol_cluster_to_ars[c])) / np.mean(vol_cluster_to_ars[c]))
        cluster_routing[best_cid] = "type_microtext"

    for s in sku_rows:
        if s["slice"] == "volume":
            s["routing_type"] = cluster_routing[s["cluster_id"]]

    # Save skus.csv
    with open(out_dir / "skus.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sku_rows[0].keys()))
        w.writeheader()
        w.writerows(sku_rows)

    # Save twin_clusters.json
    cluster_payload = {
        "sku_count": len(sku_rows),
        "slice_counts": dict(Counter(s["slice"] for s in sku_rows)),
        "volume_routing_counts": dict(Counter(s["routing_type"] for s in sku_rows if s["slice"] == "volume")),
        "train_crops_total": len(tr_kept),
        "val_crops_total": len(va_kept),
        "volume_clusters": vol_selected_clusters,
        "flavor_clusters": flav_selected_clusters,
        "cluster_routing": cluster_routing,
        "easy_skus": [s["sku_id"] for s in sku_rows if s["slice"] == "easy"],
    }
    with open(out_dir / "twin_clusters.json", "w", encoding="utf-8") as f:
        json.dump(cluster_payload, f, indent=2, ensure_ascii=False)

    # Check scene leakage
    tr_imgs = {r["img_url"] for r in tr_kept if r["img_url"]}
    va_imgs = {r["img_url"] for r in va_kept if r["img_url"]}
    overlap = len(tr_imgs & va_imgs)
    print(f"\n=== DATASET BUILD COMPLETE ===")
    print(f"  SKUs: {cluster_payload['slice_counts']}")
    print(f"  Volume routing: {cluster_payload['volume_routing_counts']}")
    print(f"  Train crops downloaded: {len(tr_kept)} | Val crops downloaded: {len(va_kept)}")
    print(f"  ImgUrl scene overlap (train vs val): {overlap}")

    render_sanity_grid(sku_rows, tr_by_sku, root / "results" / "figures" / "data_sanity_grid.png")
    print(f"  Sanity grid saved to {root / 'results' / 'figures' / 'data_sanity_grid.png'}")


if __name__ == "__main__":
    main()
