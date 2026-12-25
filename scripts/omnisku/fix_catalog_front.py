"""Detect and replace back-of-package / non-front images in OmniSKU catalog_white.

Zero-leakage design:
  - Uses ONLY catalog_white images, PMS titles, and zero-shot SigLIP 2 prompts.
  - NEVER touches real_crop splits (train_full / val_seen / test_unseen / test_coldstart).
  - Enforces single-SKU URL ownership, global URL uniqueness, and image_hash uniqueness
    across all 916,532 samples.
  - Never modifies live data while DINOv3 (PID 3820410) is running; stages everything in
    data/omnisku120k/work/front_fix_stage/ for verify.py --production before atomic swap.

Subcommands:
  scan        Fast zero-shot front-vs-back screen on current catalog_white (siglip2-base-224).
  candidates  Download alternative url0/url1/url2 candidates for suspect SKUs and score
              current + candidates with siglip2-large-384 (cached in cand_cache.sqlite).
  decide      Apply conservative Tier-1/Tier-2 replacement rules from cached scores and
              generate visual audit contact sheets (instant re-run if thresholds adjusted).
  stage       Rewrite catalog_white shards in staging dir + update pack.db/catalog.db/stats.
  install     Verify DINOv3 exited, acquire builder.lock, hardlink backup, atomically swap.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import random
import shutil
import sqlite3
import sys
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

import numpy as np
from PIL import Image, ImageDraw
import requests

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from images import GRAY, SIZE, encode, is_clean_bg, rgb  # noqa: E402

DATA_ROOT = REPO_ROOT / "data" / "omnisku120k"
AUDIT_DIR = DATA_ROOT / "work" / "front_fix_audit"
STAGE_DIR = DATA_ROOT / "work" / "front_fix_stage"
PRIOR_DIR = DATA_ROOT / "work" / "front_fix_prior"
PMS_CSV_DEFAULT = DATA_ROOT / "work" / "sku_pms_export.csv"
SCRATCH_DIR = Path("/home/haoyu/.gemini/antigravity/brain/2ea0d029-cd48-442f-b9cd-569aa673d7e9/scratch")

BASE_MODEL = REPO_ROOT / "models" / "siglip2-base-patch16-224"
LARGE_MODEL = REPO_ROOT / "models" / "siglip2-large-patch16-384"

DINOV3_PID = 3820410

FRONT_PROMPTS = [
    "front side of retail product packaging showing the main brand logo and product name",
    "front view of a consumer product bottle, box, bag, or can with large brand logo",
    "product front packaging display face with hero graphic and brand title",
    "商品正面包装图，展示品牌标志和产品主图",
]
BACK_PROMPTS = [
    "back side of product packaging showing nutrition facts, ingredients list, directions, warnings, and barcode",
    "rear label of retail packaging filled with dense small print instructions and caution text",
    "product back view with ingredients table, usage instructions, safety icons, and barcode",
    "商品背面包装图，显示配料表、营养成分表、使用说明和条形码",
]
STUDIO_PROMPTS = [
    "clean studio packshot of a single retail product isolated on a plain white background",
    "single consumer product centered on a clean white studio background",
]
SHELF_PROMPTS = [
    "a cluttered real-world photo of products sitting on a retail store shelf with background objects",
    "handheld photograph of a supermarket shelf showing multiple products and price tags",
]

_THREAD_LOCAL = threading.local()


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # Check zombie status on Linux
    stat_p = Path(f"/proc/{pid}/stat")
    if stat_p.exists():
        try:
            parts = stat_p.read_text().split()
            if len(parts) >= 3 and parts[2] == "Z":
                return False
        except OSError:
            pass
    return True


def select_device(force_cpu: bool = False) -> tuple[str, int]:
    """Return (device_str, batch_size). Uses CPU strictly if DINOv3 PID is running."""
    import torch

    if force_cpu or pid_alive(DINOV3_PID) or not torch.cuda.is_available():
        torch.set_num_threads(min(18, os.cpu_count() or 8))
        return "cpu", 128
    # Check free VRAM on GPU 0/1
    for dev_i in range(torch.cuda.device_count()):
        free_b, _ = torch.cuda.mem_get_info(dev_i)
        if free_b > 12 * (1024 ** 3):
            return f"cuda:{dev_i}", 128
    torch.set_num_threads(min(18, os.cpu_count() or 8))
    return "cpu", 128


def crop_content_box(img: Image.Image, content_box: list[float]) -> Image.Image:
    w, h = img.size
    x0 = max(0, min(w - 1, int(round(content_box[0] * w))))
    y0 = max(0, min(h - 1, int(round(content_box[1] * h))))
    x1 = max(x0 + 1, min(w, int(round(content_box[2] * w))))
    y1 = max(y0 + 1, min(h, int(round(content_box[3] * h))))
    return img.crop((x0, y0, x1, y1))


def read_tar_jpeg(root: Path, shard: str, offset: int, size: int, fh_cache: dict) -> bytes:
    f = fh_cache.get(shard)
    if f is None:
        f = (root / shard).open("rb")
        fh_cache[shard] = f
    f.seek(offset)
    data = f.read(size)
    if len(data) != size:
        raise IOError(f"Short read {shard}@{offset}: {len(data)} != {size}")
    return data


def load_pms_and_index(root: Path, pms_csv: Path):
    """Load PMS URLs, single-owner filter, and pack.db catalog/non-catalog uniqueness sets."""
    cat_db = sqlite3.connect(f"file:{root / 'work' / 'catalog.db'}?mode=ro", uri=True)
    retained_skus = {s for (s,) in cat_db.execute("SELECT sku FROM anchors")}
    cat_db.close()

    pms_titles: dict[str, str] = {}
    pms_urls: dict[str, list[str]] = {}
    owners: Counter[str] = Counter()
    with pms_csv.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            sku = row["SkuId"].strip()
            if sku not in retained_skus:
                continue
            title = row["SKUName"].strip()
            urls = list(
                dict.fromkeys(
                    row[f"url{i}"].strip()
                    for i in range(13)
                    if row.get(f"url{i}") and urlsplit(row[f"url{i}"].strip()).scheme in {"http", "https"}
                )
            )
            pms_titles[sku] = title
            pms_urls[sku] = urls
            for u in urls:
                owners[u] += 1

    pack_db = sqlite3.connect(f"file:{root / 'work' / 'pack.db'}?mode=ro", uri=True)
    cat_rows = []
    used_non_cat_urls: set[str] = set()
    used_non_cat_hashes: set[str] = set()
    cat_url_to_sku: dict[str, str] = {}
    cat_hash_to_sku: dict[str, str] = {}

    for key, shard, offset, size, jsize, meta_s in pack_db.execute(
        "SELECT key, shard, offset, size, json_size, metadata FROM samples"
    ):
        m = json.loads(meta_s)
        if m["split"] == "catalog_white":
            cat_rows.append((key, shard, offset, size, jsize, m))
            cat_url_to_sku[m["source_url"]] = m["sku_id"]
            cat_hash_to_sku[m["image_hash"]] = m["sku_id"]
        else:
            used_non_cat_urls.add(m["source_url"])
            used_non_cat_hashes.add(m["image_hash"])
    pack_db.close()

    # Build eligible alternative URLs from [url0, url1, url2] preserving original index
    alt_urls_by_sku: dict[str, list[tuple[int, str]]] = {}
    url0_by_sku: dict[str, str | None] = {}
    for _, _, _, _, _, m in cat_rows:
        sku = m["sku_id"]
        cur_url = m["source_url"]
        urls = pms_urls.get(sku, [])
        url0_by_sku[sku] = urls[0] if urls else None
        cands = []
        for idx in range(min(3, len(urls))):
            u = urls[idx]
            if u == cur_url:
                continue
            if owners[u] != 1:
                continue
            if u in used_non_cat_urls:
                continue
            if u in cat_url_to_sku and cat_url_to_sku[u] != sku:
                continue
            cands.append((idx, u))
        alt_urls_by_sku[sku] = cands

    return {
        "pms_titles": pms_titles,
        "pms_urls": pms_urls,
        "owners": owners,
        "cat_rows": cat_rows,
        "url0_by_sku": url0_by_sku,
        "alt_urls_by_sku": alt_urls_by_sku,
        "used_non_cat_urls": used_non_cat_urls,
        "used_non_cat_hashes": used_non_cat_hashes,
        "cat_url_to_sku": cat_url_to_sku,
        "cat_hash_to_sku": cat_hash_to_sku,
    }


def load_siglip_scorer(model_dir: Path, device: str):
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, SiglipImageProcessor, SiglipModel

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    proc = SiglipImageProcessor.from_pretrained(str(model_dir), local_files_only=True)
    dtype = torch.bfloat16
    model = SiglipModel.from_pretrained(str(model_dir), local_files_only=True, torch_dtype=dtype)
    model = model.to(device).eval()

    def encode_texts(texts: list[str], bs: int = 128) -> torch.Tensor:
        outs = []
        with torch.inference_mode():
            for i in range(0, len(texts), bs):
                inp = tok(
                    texts[i : i + bs],
                    padding="max_length",
                    max_length=64,
                    truncation=True,
                    return_tensors="pt",
                )
                inp = {k: v.to(device) for k, v in inp.items()}
                with torch.amp.autocast(device.split(":")[0], dtype=dtype):
                    emb = model.get_text_features(**inp).float()
                outs.append(F.normalize(emb, dim=-1).cpu())
        return torch.cat(outs, dim=0)

    def proto(prompts: list[str]) -> np.ndarray:
        e = encode_texts(prompts, bs=16).mean(dim=0, keepdim=True)
        e = F.normalize(e, dim=-1).numpy()
        return e[0]

    protos = {
        "front": proto(FRONT_PROMPTS),
        "back": proto(BACK_PROMPTS),
        "studio": proto(STUDIO_PROMPTS),
        "shelf": proto(SHELF_PROMPTS),
    }

    def encode_images(imgs: list[Image.Image], bs: int = 64) -> np.ndarray:
        outs = []
        with torch.inference_mode():
            for i in range(0, len(imgs), bs):
                px = proc(images=imgs[i : i + bs], return_tensors="pt")["pixel_values"].to(device, dtype=dtype)
                with torch.amp.autocast(device.split(":")[0], dtype=dtype):
                    emb = model.get_image_features(pixel_values=px).float()
                outs.append(F.normalize(emb, dim=-1).cpu().numpy())
        return np.concatenate(outs, axis=0)

    return protos, encode_images, encode_texts


def border_white_ok(img: Image.Image) -> bool:
    """Reject cluttered/dark full-bleed photos for Tier-2 tight-crop studio fallback.

    Passes if >=2 of the 4 image corners (8x8) have mean RGB >= 235,
    OR >=2 of the 4 edges have >=70% pixels with all channels >= 240.
    """
    arr = np.asarray(img)
    h, w, _ = arr.shape
    c = max(1, min(8, h, w))
    corners = [arr[:c, :c], arr[:c, w - c :], arr[h - c :, :c], arr[h - c :, w - c :]]
    if sum(float(patch.mean()) >= 235.0 for patch in corners) >= 2:
        return True
    edges = [arr[0], arr[-1], arr[:, 0], arr[:, -1]]
    if sum(float((edge.min(axis=1) >= 240).mean()) >= 0.70 for edge in edges) >= 2:
        return True
    return False


def fetch_raw_image(url: str) -> tuple[Image.Image | None, str | None]:
    last_err = "unknown"
    for attempt in range(3):
        route = "default" if attempt == 2 else "direct"
        try:
            sess = getattr(_THREAD_LOCAL, route, None)
            if sess is None:
                sess = requests.Session()
                sess.trust_env = route == "default"
                setattr(_THREAD_LOCAL, route, sess)
            with sess.get(url, timeout=(6, 20)) as resp:
                resp.raise_for_status()
                im = rgb(resp.content)
                return im, None
        except Exception as exc:
            last_err = type(exc).__name__
            if isinstance(exc, requests.HTTPError) and exc.response is not None:
                code = str(exc.response.status_code)
                last_err = code
                if code in {"404", "410"}:
                    break
            if attempt < 2:
                time.sleep(0.25 * (2 ** attempt))
    return None, last_err


def cmd_scan(args):
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    device, bs = select_device(args.force_cpu)
    if device == "cpu":
        bs = 96
    print(f"[scan] device={device} bs={bs} pms_csv={args.pms_csv}", flush=True)

    data = load_pms_and_index(args.root, args.pms_csv)
    cat_rows = data["cat_rows"]
    alt_urls_by_sku = data["alt_urls_by_sku"]
    url0_by_sku = data["url0_by_sku"]

    eligible_rows = [r for r in cat_rows if alt_urls_by_sku[r[5]["sku_id"]]]
    print(
        f"[scan] total catalog_white={len(cat_rows):,}, with >=1 eligible url0/1/2 alt={len(eligible_rows):,}",
        flush=True,
    )

    out_path = AUDIT_DIR / "scan_scores.jsonl"
    done_skus: set[str] = set()
    if out_path.exists():
        with out_path.open() as f:
            for line in f:
                if line.strip():
                    done_skus.add(json.loads(line)["sku_id"])
        print(f"[scan] resuming: {len(done_skus):,} already scored", flush=True)

    todo = [r for r in eligible_rows if r[5]["sku_id"] not in done_skus]
    if args.limit > 0:
        todo = todo[: args.limit]
    if not todo:
        print("[scan] nothing left to scan", flush=True)
        summarize_scan(out_path, url0_by_sku)
        return

    protos, encode_images, _ = load_siglip_scorer(BASE_MODEL, device)
    fh_cache: dict = {}
    t0 = time.time()
    n_done = 0
    try:
        with out_path.open("a") as out_f:
            for start in range(0, len(todo), bs):
                chunk = todo[start : start + bs]
                imgs = []
                metas = []
                for key, shard, offset, size, _, m in chunk:
                    raw = read_tar_jpeg(args.root, shard, offset, size, fh_cache)
                    with Image.open(io.BytesIO(raw)) as im:
                        im = im.convert("RGB")
                        body = crop_content_box(im, m["content_box"])
                    imgs.append(body)
                    metas.append(m)
                embs = encode_images(imgs, bs=len(imgs))
                sf = embs @ protos["front"]
                sb = embs @ protos["back"]
                ss = embs @ protos["studio"]
                sh = embs @ protos["shelf"]
                for i, m in enumerate(metas):
                    sku = m["sku_id"]
                    rec = {
                        "sku_id": sku,
                        "cur_url": m["source_url"],
                        "is_url0": m["source_url"] == url0_by_sku.get(sku),
                        "fb_base": round(float(sf[i] - sb[i]), 5),
                        "studio_base": round(float(ss[i] - sh[i]), 5),
                        "n_alts": len(alt_urls_by_sku[sku]),
                    }
                    out_f.write(json.dumps(rec) + "\n")
                out_f.flush()
                n_done += len(chunk)
                if n_done % (bs * 10) == 0 or n_done == len(todo):
                    el = time.time() - t0
                    rate = n_done / max(1e-3, el)
                    eta = (len(todo) - n_done) / max(1e-3, rate) / 60.0
                    print(f"  [scan] {n_done:,}/{len(todo):,} ({rate:.1f} img/s, eta={eta:.1f}m)", flush=True)
    finally:
        for f in fh_cache.values():
            f.close()

    summarize_scan(out_path, url0_by_sku)


def summarize_scan(out_path: Path, url0_by_sku: dict[str, str | None]):
    vals = []
    suspect_fb = 0
    suspect_non_u0 = 0
    suspect_union = 0
    with out_path.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            v = r["fb_base"]
            vals.append(v)
            s1 = v < 0.010
            s2 = not r["is_url0"]
            if s1:
                suspect_fb += 1
            if s2:
                suspect_non_u0 += 1
            if s1 or s2:
                suspect_union += 1
    arr = np.asarray(vals, dtype=np.float32)
    pcts = np.percentile(arr, [1, 5, 10, 25, 50, 75, 90])
    print(f"\n[scan summary] n={len(arr):,}")
    print("  fb_base percentiles (P1/5/10/25/50/75/90):", [round(float(x), 4) for x in pcts])
    print(
        f"  buckets: <-0.02: {(arr < -0.02).sum():,} | -0.02..0: {((arr >= -0.02) & (arr < 0)).sum():,} "
        f"| 0..0.01: {((arr >= 0) & (arr < 0.01)).sum():,} | >=0.01: {(arr >= 0.01).sum():,}"
    )
    print(
        f"  suspects: fb<0.010={suspect_fb:,} | cur!=url0={suspect_non_u0:,} | UNION={suspect_union:,}",
        flush=True,
    )


def init_cand_db(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=60)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS downloads (
            url TEXT PRIMARY KEY,
            sku_id TEXT,
            url_idx INT,
            status TEXT,
            is_clean_bg INT,
            border_ok INT,
            orig_w INT,
            orig_h INT,
            image_hash TEXT,
            jpeg BLOB,
            meta_json TEXT
        );
        CREATE TABLE IF NOT EXISTS scores_large (
            sku_id TEXT,
            kind TEXT,
            url TEXT,
            url_idx INT,
            fb REAL,
            studio REAL,
            title_sim REAL,
            PRIMARY KEY (sku_id, kind, url)
        );
        """
    )
    return conn


def cmd_candidates(args):
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    scan_path = AUDIT_DIR / "scan_scores.jsonl"
    assert scan_path.exists(), f"Run scan first: missing {scan_path}"

    data = load_pms_and_index(args.root, args.pms_csv)
    cat_by_sku = {r[5]["sku_id"]: r for r in data["cat_rows"]}
    alt_urls_by_sku = data["alt_urls_by_sku"]
    pms_titles = data["pms_titles"]
    used_non_cat_hashes = data["used_non_cat_hashes"]
    cat_hash_to_sku = data["cat_hash_to_sku"]

    suspects = []
    with scan_path.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["fb_base"] < args.fb_base_thresh or (not r["is_url0"]):
                suspects.append(r["sku_id"])
    # Ensure our two known ground-truth debug SKUs are always included if eligible
    for must in ("1067995", "1069549"):
        if must in alt_urls_by_sku and alt_urls_by_sku[must] and must not in suspects:
            suspects.append(must)
    suspects = sorted(set(suspects))
    if args.limit > 0:
        suspects = suspects[: args.limit]
    print(f"[candidates] suspect SKUs={len(suspects):,} (fb_base < {args.fb_base_thresh} or cur != url0)", flush=True)

    db = init_cand_db(AUDIT_DIR / "cand_cache.sqlite")
    done_dl = {u for (u,) in db.execute("SELECT url FROM downloads")}
    dl_jobs = []
    for sku in suspects:
        for uidx, u in alt_urls_by_sku[sku]:
            if u not in done_dl:
                dl_jobs.append((sku, uidx, u))
    print(f"[candidates] alt URLs to download={len(dl_jobs):,} (cached={len(done_dl):,})", flush=True)

    if dl_jobs:
        t0 = time.time()
        ok_cnt = 0
        fail_cnt = 0
        dup_cnt = 0
        pending = []

        def _worker(job):
            sku, uidx, url = job
            im, err = fetch_raw_image(url)
            if im is None:
                return (url, sku, uidx, f"err:{err}", 0, 0, 0, 0, None, None, None)
            clean = int(is_clean_bg(im))
            b_ok = int(border_white_ok(im))
            w, h = im.size
            jpeg, meta = encode(im, clean=True)
            ih = meta["image_hash"]
            if ih in used_non_cat_hashes or (ih in cat_hash_to_sku and cat_hash_to_sku[ih] != sku):
                return (url, sku, uidx, "dup_hash", clean, b_ok, w, h, ih, None, None)
            return (url, sku, uidx, "ok", clean, b_ok, w, h, ih, jpeg, json.dumps(meta))

        with ThreadPoolExecutor(max_workers=args.dl_threads) as pool:
            for i, res in enumerate(pool.map(_worker, dl_jobs), 1):
                st = res[3]
                if st == "ok":
                    ok_cnt += 1
                elif st == "dup_hash":
                    dup_cnt += 1
                else:
                    fail_cnt += 1
                pending.append(res)
                if len(pending) >= 256 or i == len(dl_jobs):
                    db.executemany(
                        "INSERT OR REPLACE INTO downloads VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        pending,
                    )
                    db.commit()
                    pending.clear()
                if i % 500 == 0 or i == len(dl_jobs):
                    el = time.time() - t0
                    print(
                        f"  [dl] {i:,}/{len(dl_jobs):,} ok={ok_cnt:,} dup={dup_cnt:,} fail={fail_cnt:,} "
                        f"({i/max(1e-3,el):.1f} url/s)",
                        flush=True,
                    )

    if args.download_only:
        print("[candidates] --download-only complete; skipping scoring.", flush=True)
        db.close()
        return

    # Phase B2: Score current + eligible downloaded candidates using SigLIP 2-Large-384
    device, bs = select_device(args.force_cpu)
    if device == "cpu":
        bs = 24
    print(f"[candidates] scoring with {LARGE_MODEL.name} on device={device} bs={bs}", flush=True)

    done_scores = {
        (sku, kind, url)
        for sku, kind, url in db.execute("SELECT sku_id, kind, url FROM scores_large")
    }

    # Gather scoring items: (sku, kind, url, url_idx, source_spec)
    score_items = []
    suspect_set = set(suspects)
    # Build url_idx lookup for current URLs
    pms_urls = data["pms_urls"]
    for sku in suspects:
        _, shard, offset, size, _, m = cat_by_sku[sku]
        cur_u = m["source_url"]
        if (sku, "cur", cur_u) not in done_scores:
            u_list = pms_urls.get(sku, [])
            cur_idx = u_list.index(cur_u) if cur_u in u_list else -1
            score_items.append((sku, "cur", cur_u, cur_idx, ("tar", shard, offset, size, m["content_box"])))

    for url, sku, uidx, clean, b_ok, ow, oh, meta_s in db.execute(
        "SELECT url, sku_id, url_idx, is_clean_bg, border_ok, orig_w, orig_h, meta_json FROM downloads WHERE status='ok'"
    ):
        if sku not in suspect_set:
            continue
        min_side = min(ow, oh)
        if clean == 1 and min_side < 120:
            continue
        if clean == 0 and (min_side < 160 or b_ok == 0):
            continue
        if (sku, "cand", url) not in done_scores:
            m = json.loads(meta_s)
            score_items.append((sku, "cand", url, uidx, ("db", m["content_box"])))

    print(f"[candidates] images to score with Large-384={len(score_items):,}", flush=True)
    if not score_items:
        db.close()
        return

    protos, encode_images, encode_texts = load_siglip_scorer(LARGE_MODEL, device)

    # Encode unique SKU titles once
    need_title_skus = sorted({it[0] for it in score_items})
    t_txt = time.time()
    title_embs_arr = encode_texts([pms_titles.get(s, "").lower() for s in need_title_skus], bs=64).numpy()
    sku_title_emb = {s: title_embs_arr[i] for i, s in enumerate(need_title_skus)}
    print(f"[candidates] encoded {len(need_title_skus):,} SKU titles in {time.time()-t_txt:.1f}s", flush=True)

    fh_cache: dict = {}
    t0 = time.time()
    n_done = 0
    try:
        for start in range(0, len(score_items), bs):
            chunk = score_items[start : start + bs]
            imgs = []
            for sku, kind, url, uidx, spec in chunk:
                if spec[0] == "tar":
                    _, shard, offset, size, cbox = spec
                    raw = read_tar_jpeg(args.root, shard, offset, size, fh_cache)
                else:
                    _, cbox = spec
                    raw = db.execute("SELECT jpeg FROM downloads WHERE url=?", (url,)).fetchone()[0]
                with Image.open(io.BytesIO(raw)) as im:
                    body = crop_content_box(im.convert("RGB"), cbox)
                imgs.append(body)
            embs = encode_images(imgs, bs=len(imgs))
            sf = embs @ protos["front"]
            sb = embs @ protos["back"]
            ss = embs @ protos["studio"]
            sh = embs @ protos["shelf"]
            rows_out = []
            for i, (sku, kind, url, uidx, _) in enumerate(chunk):
                tsim = float(embs[i] @ sku_title_emb[sku])
                rows_out.append((sku, kind, url, uidx, float(sf[i] - sb[i]), float(ss[i] - sh[i]), tsim))
            db.executemany("INSERT OR REPLACE INTO scores_large VALUES (?,?,?,?,?,?,?)", rows_out)
            db.commit()
            n_done += len(chunk)
            if n_done % (bs * 5) == 0 or n_done == len(score_items):
                el = time.time() - t0
                rate = n_done / max(1e-3, el)
                eta = (len(score_items) - n_done) / max(1e-3, rate) / 60.0
                print(f"  [score-L] {n_done:,}/{len(score_items):,} ({rate:.1f} img/s, eta={eta:.1f}m)", flush=True)
    finally:
        for f in fh_cache.values():
            f.close()
        db.close()


def _make_audit_grid(pairs: list[dict], root: Path, cand_db: sqlite3.Connection, out_path: Path, title: str):
    if not pairs:
        print(f"[audit grid] skipped empty: {out_path.name}", flush=True)
        return
    tile = 192
    cols = 2
    rows = len(pairs)
    canvas = Image.new("RGB", (tile * cols + 24, rows * (tile + 34) + 34), (242, 242, 242))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), title + "   |   LEFT: Old catalog_white   RIGHT: New replacement", fill=(0, 0, 0))
    fh_cache: dict = {}
    try:
        for ri, d in enumerate(pairs):
            y0 = 32 + ri * (tile + 34)
            l1 = (
                f"[{d['tier']}] {d['sku_id']} ({d['partition']}) u{d['old_idx']}->u{d['new_idx']} bg={d['new_bg']} "
                f"fb:{d['fb_old']:+.3f}->{d['fb_new']:+.3f} (d={d['fb_new']-d['fb_old']:+.3f})"
            )
            l2 = f"st:{d['studio_new']:+.3f} ts:{d['ts_old']:.3f}->{d['ts_new']:.3f} | {d['title'][:58]}"
            draw.text((6, y0), l1, fill=(10, 10, 10))
            draw.text((6, y0 + 13), l2, fill=(60, 60, 60))

            old_raw = read_tar_jpeg(root, d["shard"], d["offset"], d["size"], fh_cache)
            new_raw = cand_db.execute("SELECT jpeg FROM downloads WHERE url=?", (d["new_url"],)).fetchone()[0]
            for ci, raw in enumerate((old_raw, new_raw)):
                with Image.open(io.BytesIO(raw)) as im:
                    im = im.convert("RGB").resize((tile, tile), Image.Resampling.BICUBIC)
                canvas.paste(im, (6 + ci * (tile + 8), y0 + 28))
    finally:
        for f in fh_cache.values():
            f.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"[audit grid] saved {out_path} ({len(pairs)} pairs)", flush=True)


def cmd_decide(args):
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_pms_and_index(args.root, args.pms_csv)
    cat_by_sku = {r[5]["sku_id"]: r for r in data["cat_rows"]}
    pms_titles = data["pms_titles"]

    db = sqlite3.connect(f"file:{AUDIT_DIR / 'cand_cache.sqlite'}?mode=ro", uri=True)
    cur_scores = {}
    cand_scores: dict[str, list[dict]] = {}

    dl_info = {}
    for url, clean, b_ok, ow, oh, ih in db.execute(
        "SELECT url, is_clean_bg, border_ok, orig_w, orig_h, image_hash FROM downloads WHERE status='ok'"
    ):
        dl_info[url] = dict(is_clean_bg=clean, border_ok=b_ok, orig_w=ow, orig_h=oh, image_hash=ih)

    for sku, kind, url, uidx, fb, studio, tsim in db.execute(
        "SELECT sku_id, kind, url, url_idx, fb, studio, title_sim FROM scores_large"
    ):
        if kind == "cur":
            cur_scores[sku] = dict(url=url, url_idx=uidx, fb=fb, studio=studio, title_sim=tsim)
        else:
            info = dl_info.get(url)
            if not info:
                continue
            cand_scores.setdefault(sku, []).append(
                dict(url=url, url_idx=uidx, fb=fb, studio=studio, title_sim=tsim, **info)
            )

    def pick_best(cands: list[dict]) -> dict | None:
        if not cands:
            return None
        best_fb = max(c["fb"] for c in cands)
        close = [c for c in cands if c["fb"] >= best_fb - 0.005]
        close.sort(key=lambda c: (-c["title_sim"], c["url_idx"]))
        return close[0]

    proposals = []
    for sku, cs in sorted(cur_scores.items()):
        cands = cand_scores.get(sku, [])
        if not cands:
            continue
        t1_cands = [c for c in cands if c["is_clean_bg"] == 1 and min(c["orig_w"], c["orig_h"]) >= 120]
        t2_cands = [
            c
            for c in cands
            if c["is_clean_bg"] == 0
            and c["url_idx"] in (0, 1)
            and min(c["orig_w"], c["orig_h"]) >= 160
            and c["border_ok"] == 1
            and c["studio"] >= args.t2_studio_min
        ]

        chosen = None
        tier = None

        b1 = pick_best(t1_cands)
        if (
            b1 is not None
            and cs["fb"] < args.t1_cur_max
            and b1["fb"] >= args.t1_new_min
            and (b1["fb"] - cs["fb"]) >= args.t1_delta_min
            and b1["title_sim"] >= cs["title_sim"] - args.t1_title_drop
        ):
            chosen = b1
            tier = "tier1"
        else:
            any_good_clean = cs["fb"] >= args.t1_cur_max or any(c["fb"] >= args.t1_cur_max for c in t1_cands)
            b2 = pick_best(t2_cands)
            if (
                not any_good_clean
                and b2 is not None
                and cs["fb"] < args.t2_cur_max
                and b2["fb"] >= args.t2_new_min
                and (b2["fb"] - cs["fb"]) >= args.t2_delta_min
                and b2["title_sim"] >= cs["title_sim"] - args.t2_title_drop
            ):
                chosen = b2
                tier = "tier2"

        if chosen is not None:
            key, shard, offset, size, _, m = cat_by_sku[sku]
            proposals.append(
                {
                    "sku_id": sku,
                    "key": key,
                    "shard": shard,
                    "offset": offset,
                    "size": size,
                    "partition": m["partition"],
                    "subtype": m["subtype"],
                    "tier": tier,
                    "old_url": cs["url"],
                    "old_idx": cs["url_idx"],
                    "new_url": chosen["url"],
                    "new_idx": chosen["url_idx"],
                    "new_bg": chosen["is_clean_bg"],
                    "new_hash": chosen["image_hash"],
                    "new_wh": [chosen["orig_w"], chosen["orig_h"]],
                    "fb_old": round(cs["fb"], 5),
                    "fb_new": round(chosen["fb"], 5),
                    "studio_old": round(cs["studio"], 5),
                    "studio_new": round(chosen["studio"], 5),
                    "ts_old": round(cs["title_sim"], 5),
                    "ts_new": round(chosen["title_sim"], 5),
                    "title": pms_titles.get(sku, ""),
                }
            )

    # Enforce global uniqueness of new_url and new_hash across replacements (prefer larger margin)
    proposals.sort(key=lambda d: -(d["fb_new"] - d["fb_old"]))
    used_new_urls: set[str] = set()
    used_new_hashes: set[str] = set()
    decisions = []
    skipped_dup = 0
    for d in proposals:
        if d["new_url"] in used_new_urls or d["new_hash"] in used_new_hashes:
            skipped_dup += 1
            continue
        used_new_urls.add(d["new_url"])
        used_new_hashes.add(d["new_hash"])
        decisions.append(d)
    decisions.sort(key=lambda d: d["sku_id"])

    dec_path = AUDIT_DIR / "decisions.jsonl"
    with dec_path.open("w") as f:
        for d in decisions:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    by_tier = Counter(d["tier"] for d in decisions)
    by_part = Counter(d["partition"] for d in decisions)
    by_tier_part = Counter(f"{d['tier']}|{d['partition']}" for d in decisions)
    summary = {
        "scored_suspect_skus": len(cur_scores),
        "total_replacements": len(decisions),
        "skipped_dup_among_new": skipped_dup,
        "by_tier": dict(by_tier),
        "by_partition": dict(by_part),
        "by_tier_partition": dict(by_tier_part),
        "thresholds": {
            "t1_cur_max": args.t1_cur_max,
            "t1_new_min": args.t1_new_min,
            "t1_delta_min": args.t1_delta_min,
            "t1_title_drop": args.t1_title_drop,
            "t2_cur_max": args.t2_cur_max,
            "t2_new_min": args.t2_new_min,
            "t2_delta_min": args.t2_delta_min,
            "t2_title_drop": args.t2_title_drop,
            "t2_studio_min": args.t2_studio_min,
        },
        "known_cases": {},
    }
    dec_by_sku = {d["sku_id"]: d for d in decisions}
    for must in ("1067995", "1069549"):
        if must in dec_by_sku:
            d = dec_by_sku[must]
            summary["known_cases"][must] = {
                "replaced": True,
                "tier": d["tier"],
                "old_idx": d["old_idx"],
                "new_idx": d["new_idx"],
                "fb": [d["fb_old"], d["fb_new"]],
            }
        else:
            cs = cur_scores.get(must)
            summary["known_cases"][must] = {
                "replaced": False,
                "cur": cs,
                "cands": cand_scores.get(must, []),
            }
    (AUDIT_DIR / "audit_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

    # Generate visual audit contact sheets
    rng = random.Random(42)
    t1_list = [d for d in decisions if d["tier"] == "tier1"]
    t2_list = [d for d in decisions if d["tier"] == "tier2"]
    t1_sample = rng.sample(t1_list, min(20, len(t1_list)))
    t2_sample = rng.sample(t2_list, min(20, len(t2_list)))
    borderline = sorted(decisions, key=lambda d: d["fb_new"] - d["fb_old"])[:20]

    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    for name, items, title in [
        ("audit_tier1_random.png", t1_sample, "Tier-1 (is_clean_bg=True) Random Replacements"),
        ("audit_tier2_random.png", t2_sample, "Tier-2 (Tight-Crop Studio Fallback) Random Replacements"),
        ("audit_borderline.png", borderline, "Lowest-Margin Borderline Replacements (Tier1 + Tier2)"),
    ]:
        out_p = SCRATCH_DIR / name
        _make_audit_grid(items, args.root, db, out_p, title)
        shutil.copy2(out_p, AUDIT_DIR / name)
    db.close()


def _tar_append(fh, key: str, jpeg: bytes, meta: dict) -> tuple[int, int, int]:
    offset = fh.tell() + 512
    payload = json.dumps(meta, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    for suffix, data in (("jpg", jpeg), ("json", payload)):
        hdr = tarfile.TarInfo(f"{key}.{suffix}")
        hdr.size = len(data)
        fh.write(hdr.tobuf(format=tarfile.USTAR_FORMAT))
        fh.write(data)
        fh.write(bytes(-len(data) % 512))
    return offset, len(jpeg), len(payload)


def _inspect_image_basic(jpeg: bytes, meta: dict):
    import math

    im = Image.open(io.BytesIO(jpeg))
    assert im.format == "JPEG" and im.size == (384, 384) and im.mode == "RGB", "Bad JPEG"
    w, h, p = meta["orig_w"], meta["orig_h"], meta["prepad"]
    assert math.isclose(meta["orig_ar"], w / h), "Original aspect ratio mismatch"
    w2, h2 = w + 2 * p, h + 2 * p
    scale = 384 / max(w2, h2)
    nw, nh = max(1, round(w2 * scale)), max(1, round(h2 * scale))
    x, y = (384 - nw) // 2, (384 - nh) // 2
    assert meta["content_box"] == [v / 384 for v in [x, y, x + nw, y + nh]], "Incorrect content box"
    pixels = np.asarray(im).astype(np.int16)
    mask = np.ones((384, 384), dtype=bool)
    mask[max(0, y - 16) : y + nh + 16, max(0, x - 16) : x + nw + 16] = False
    if mask.any():
        assert np.abs(pixels[mask] - 128).max() <= 3, "Gray padding corrupted"


def cmd_stage(args):
    dec_path = AUDIT_DIR / "decisions.jsonl"
    assert dec_path.exists(), f"Run decide first: missing {dec_path}"
    decisions = {json.loads(line)["sku_id"]: json.loads(line) for line in dec_path.open() if line.strip()}
    print(f"[stage] staging {len(decisions):,} catalog_white replacements into {STAGE_DIR}", flush=True)

    root = args.root
    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    (STAGE_DIR / "wds" / "catalog_white").mkdir(parents=True, exist_ok=True)
    (STAGE_DIR / "work").mkdir(parents=True, exist_ok=True)

    # Symlink untouched splits
    for split_dir in sorted((root / "wds").iterdir()):
        if not split_dir.is_dir() or split_dir.name == "catalog_white":
            continue
        dst_dir = STAGE_DIR / "wds" / split_dir.name
        dst_dir.mkdir(parents=True, exist_ok=True)
        for tar_p in sorted(split_dir.glob("shard-*.tar")):
            (dst_dir / tar_p.name).symlink_to(tar_p.resolve())

    # Copy control files and SQLite DBs
    for rel in ("inputs.json", "blacklist_stats.json", "sampling_stats.json", "READY", "work/catalog_complete.json"):
        shutil.copy2(root / rel, STAGE_DIR / rel)
    shutil.copy2(root / "work" / "pack.db", STAGE_DIR / "work" / "pack.db")
    shutil.copy2(root / "work" / "catalog.db", STAGE_DIR / "work" / "catalog.db")

    cand_db = sqlite3.connect(f"file:{AUDIT_DIR / 'cand_cache.sqlite'}?mode=ro", uri=True)
    pack_db = sqlite3.connect(str(STAGE_DIR / "work" / "pack.db"))
    cat_db = sqlite3.connect(str(STAGE_DIR / "work" / "catalog.db"))

    shards = [
        s
        for (s,) in pack_db.execute(
            "SELECT DISTINCT shard FROM samples WHERE shard LIKE 'wds/catalog_white/%' ORDER BY shard"
        )
    ]
    assert len(shards) == 14, f"Expected 14 catalog_white shards, got {len(shards)}"

    old_cat_bytes = sum((root / s).stat().st_size for s in shards)
    new_cat_bytes = 0
    replaced_cnt = 0
    bytes_delta = 0

    for shard in shards:
        rows = pack_db.execute(
            "SELECT key, offset, size, json_size, metadata FROM samples WHERE shard=? ORDER BY offset",
            (shard,),
        ).fetchall()
        old_p = root / shard
        new_p = STAGE_DIR / shard
        with old_p.open("rb") as src_f, new_p.open("xb") as dst_f:
            for key, off, sz, jsz, meta_s in rows:
                m = json.loads(meta_s)
                sku = m["sku_id"]
                if sku in decisions:
                    d = decisions[sku]
                    jpeg, dl_meta_s = cand_db.execute(
                        "SELECT jpeg, meta_json FROM downloads WHERE url=?", (d["new_url"],)
                    ).fetchone()
                    dl_m = json.loads(dl_meta_s)
                    new_m = dict(m)
                    new_m["source_url"] = d["new_url"]
                    for k in ("orig_w", "orig_h", "orig_ar", "prepad", "content_box", "is_clean_bg", "image_hash"):
                        new_m[k] = dl_m[k]
                    _inspect_image_basic(jpeg, new_m)
                    new_off, new_sz, new_jsz = _tar_append(dst_f, key, jpeg, new_m)
                    old_blk = 1024 + (sz + 511) // 512 * 512 + (jsz + 511) // 512 * 512
                    new_blk = 1024 + (new_sz + 511) // 512 * 512 + (new_jsz + 511) // 512 * 512
                    bytes_delta += new_blk - old_blk
                    pack_db.execute(
                        "UPDATE samples SET offset=?, size=?, json_size=?, metadata=? WHERE key=?",
                        (new_off, new_sz, new_jsz, json.dumps(new_m), key),
                    )
                    cat_meta = {
                        k: new_m[k]
                        for k in ("orig_w", "orig_h", "orig_ar", "prepad", "content_box", "is_clean_bg", "image_hash")
                    }
                    cat_db.execute(
                        "UPDATE anchors SET url=?, jpeg=?, metadata=? WHERE sku=?",
                        (d["new_url"], jpeg, json.dumps(cat_meta), sku),
                    )
                    replaced_cnt += 1
                else:
                    src_f.seek(off)
                    jpeg = src_f.read(sz)
                    new_off, new_sz, new_jsz = _tar_append(dst_f, key, jpeg, m)
                    if new_off != off or new_sz != sz or new_jsz != jsz:
                        pack_db.execute(
                            "UPDATE samples SET offset=?, size=?, json_size=? WHERE key=?",
                            (new_off, new_sz, new_jsz, key),
                        )
            dst_f.write(bytes(1024))
            dst_f.flush()
            os.fsync(dst_f.fileno())
        new_cat_bytes += new_p.stat().st_size
        print(f"  [stage] wrote {shard} ({len(rows)} imgs)", flush=True)

    assert replaced_cnt == len(decisions), f"{replaced_cnt} != {len(decisions)}"
    state = json.loads(pack_db.execute("SELECT state FROM progress").fetchone()[0])
    state["bytes"] += bytes_delta
    pack_db.execute("UPDATE progress SET state=?", (json.dumps(state),))
    pack_db.commit()
    cat_db.commit()
    pack_db.close()
    cat_db.close()
    cand_db.close()

    # Update sampling_stats.json with audit summary
    sampling = json.loads((STAGE_DIR / "sampling_stats.json").read_text())
    audit_sum = json.loads((AUDIT_DIR / "audit_summary.json").read_text())
    sampling["catalog_front_fix"] = {
        "total_replacements": audit_sum["total_replacements"],
        "by_tier": audit_sum["by_tier"],
        "by_partition": audit_sum["by_partition"],
        "old_catalog_bytes": old_cat_bytes,
        "new_catalog_bytes": new_cat_bytes,
        "decisions_sha256": hashlib.sha256(dec_path.read_bytes()).hexdigest(),
    }
    (STAGE_DIR / "sampling_stats.json").write_text(json.dumps(sampling, indent=2, ensure_ascii=False))
    print(
        f"[stage] DONE: replaced={replaced_cnt:,} | catalog bytes {old_cat_bytes/1e9:.3f}GB -> {new_cat_bytes/1e9:.3f}GB",
        flush=True,
    )


def cmd_install(args):
    root = args.root
    if pid_alive(DINOV3_PID) and not args.force:
        raise RuntimeError(f"DINOv3 pipeline PID {DINOV3_PID} is still running! Refuse to swap live data.")

    # Verify stage manifests match live manifests identically
    for mf in ("sorted_train_skus.json", "stage2_twin_skus.json", "test_1shot.json"):
        live_h = hashlib.sha256((root / mf).read_bytes()).hexdigest()
        stg_h = hashlib.sha256((STAGE_DIR / mf).read_bytes()).hexdigest()
        assert live_h == stg_h, f"Manifest drift detected in {mf}!"
    assert (STAGE_DIR / "report.json").exists(), "Run verify.py on stage before install!"
    stg_report = json.loads((STAGE_DIR / "report.json").read_text())
    assert stg_report["total_images"] == 916532
    assert stg_report["unique_skus"] == 106253
    assert stg_report["splits"]["catalog_white"]["images"] == 56516
    assert stg_report["leak_checks"].startswith("PASS")

    lock_f = (root / "work" / "builder.lock").open("a")
    fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)

    rels = [f"wds/catalog_white/shard-{i:06d}.tar" for i in range(14)]
    rels += [
        "work/pack.db",
        "work/catalog.db",
        "sku_to_shard_index.parquet",
        "report.json",
        "README.md",
        "sampling_stats.json",
    ]
    assert not (root / "work" / "pack.db-journal").exists()
    assert not (root / "work" / "catalog.db-wal").exists()

    if PRIOR_DIR.exists():
        shutil.rmtree(PRIOR_DIR)
    PRIOR_DIR.mkdir(parents=True)

    def _replace(new_p: Path, dst_p: Path):
        tmp_p = dst_p.with_name(dst_p.name + ".pending")
        if tmp_p.exists():
            tmp_p.unlink()
        os.link(new_p, tmp_p)
        tmp_p.replace(dst_p)

    for rel in rels:
        bak_p = PRIOR_DIR / rel
        bak_p.parent.mkdir(parents=True, exist_ok=True)
        os.link(root / rel, bak_p)

    try:
        for rel in rels:
            _replace(STAGE_DIR / rel, root / rel)
        db = sqlite3.connect(f"file:{root / 'work' / 'pack.db'}?mode=ro", uri=True)
        assert db.execute("SELECT count(*) FROM samples").fetchone()[0] == 916532
        db.close()
        print(f"[install] Atomically swapped {len(rels)} files into {root}", flush=True)
    except BaseException:
        for rel in rels:
            _replace(PRIOR_DIR / rel, root / rel)
        raise
    finally:
        lock_f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DATA_ROOT)
    ap.add_argument("--pms-csv", type=Path, default=PMS_CSV_DEFAULT)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_scan = sub.add_parser("scan")
    p_scan.add_argument("--force-cpu", action="store_true")
    p_scan.add_argument("--limit", type=int, default=0)

    p_cand = sub.add_parser("candidates")
    p_cand.add_argument("--fb-base-thresh", type=float, default=0.010)
    p_cand.add_argument("--dl-threads", type=int, default=24)
    p_cand.add_argument("--force-cpu", action="store_true")
    p_cand.add_argument("--download-only", action="store_true")
    p_cand.add_argument("--limit", type=int, default=0)

    p_dec = sub.add_parser("decide")
    p_dec.add_argument("--t1-cur-max", type=float, default=0.005)
    p_dec.add_argument("--t1-new-min", type=float, default=0.010)
    p_dec.add_argument("--t1-delta-min", type=float, default=0.025)
    p_dec.add_argument("--t1-title-drop", type=float, default=0.03)
    p_dec.add_argument("--t2-cur-max", type=float, default=0.000)
    p_dec.add_argument("--t2-new-min", type=float, default=0.015)
    p_dec.add_argument("--t2-delta-min", type=float, default=0.035)
    p_dec.add_argument("--t2-title-drop", type=float, default=0.02)
    p_dec.add_argument("--t2-studio-min", type=float, default=0.015)

    sub.add_parser("stage")

    p_inst = sub.add_parser("install")
    p_inst.add_argument("--force", action="store_true")

    args = ap.parse_args()
    if args.cmd == "scan":
        cmd_scan(args)
    elif args.cmd == "candidates":
        cmd_candidates(args)
    elif args.cmd == "decide":
        cmd_decide(args)
    elif args.cmd == "stage":
        cmd_stage(args)
    elif args.cmd == "install":
        cmd_install(args)


if __name__ == "__main__":
    main()
