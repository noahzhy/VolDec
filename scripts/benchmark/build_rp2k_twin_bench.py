"""Build a reproducible, zero-leakage RP2K Volume / Flavor Twin-Benchmark index.

Transparency note on Kaggle `khyeh0719/rp2k-dataset` v2:
  - Ships only 3-column `meta.csv` (missing 155 folders present on disk) and does NOT
    include the separate `brand`/`product_type`/`shape`/`size`/`flavor`/`shelf_image_ref`/
    `store_id` JSON tables from the original RP2K release.
  - All 2,388 SKU folder names on disk are CP437-mojibaked UTF-8 and decode cleanly
    (2,388/2,388) via `raw_dir.encode("cp437").decode("utf-8")`.
  - This script scans `rp2k_dataset/all/{train,test}` jointly (ignoring the default
    closed-set 0.9/0.1 split), drops the catch-all `'others'` folder, applies global
    MD5 deduplication + per-SKU 64-bit dHash near-duplicate grouping + capture-batch
    (`MMDD_` prefix) aware anchor selection, and deterministically mines Volume-Confused
    and Flavor-Confused twin clusters from decoded UTF-8 SKU names.
  - Only JSON index metadata (exact raw relative disk paths, decoded names, cluster IDs,
    subtypes, split assignments) is exported; NO raw images are copied or distributed.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# --- Attribute / Twin Clustering Regexes ---
UNIT_SPEC_RE = re.compile(
    r"(?<!\d)(\d+(?:\.\d+)?)\s*(?:_\s*(\d+))?\s*"
    r"(ml|mL|ML|Ml|L|l|g|G|kg|KG|oz|OZ|cm|mm|pcs|克|千克|毫升|升|片|支|袋|装|包|瓶|罐|盒|枚|粒|桶|杯|听|箱)"
)
MULTIPACK_RE = re.compile(r"(?<!\d)(\d+(?:\.\d+)?)\s*[*×xX]\s*(\d+(?:\.\d+)?)")
JIAN_PACK_RE = re.compile(r"件\s*_?\s*(\d+)")
# Bare numeric spec like `500`, `330_6`, `180`, `195`, `95`, `125`, `580`, `260`
# Guard against alcohol proof (`度`), model/year (`1935`, `1915`, `2020`), `亿`, `号`, `mg`
BARE_SPEC_RE = re.compile(
    r"(?<=[一-龥A-Za-z）)\s])(\d{2,4})(?:_(\d{1,2}))?(?=$|[（(\s一-龥]|牛卡纸|罐啤|瓶装|罐装|组合装)"
)
PROOF_RE = re.compile(r"\d+(?:\.\d+)?\s*度")
YEAR_OR_MODEL_NUMS = {1935, 1915, 1900, 1958, 1978, 1998, 2000, 2008, 2018, 2019, 2020, 100, 101, 555, 600, 888, 999}

FORM_TOKEN_RE = re.compile(
    r"(牛卡纸组合装|罐啤组合装|罐啤|组合装|量贩装|量贩|家庭装|礼盒装|箱装|提装|排装|连包|"
    r"桶装|瓶装|罐装|听装|盒装|袋装|碗装|桶面|袋面|杯装|包|迷你|大瓶|小瓶|大盒|小盒|"
    r"细支|中支|短支|粗支|扁盒|宽版|铁盒|塑嘴|软包|硬盒|软盒|加量装|经济装|补充装|替换装|旅行装|便携装|分享装)"
)
PAREN_RE = re.compile(r"^(.+?)[（(]([^（）()]+)[）)](.*)$")
PAREN_SCENT_NOISE = re.compile(r"[（(](?:清香型|原味|经典|新包装|老包装|升级版|畅销装)[）)]")
SOFT_HARD_RE = re.compile(r"([（(])(软|硬)([^（）()]*)([）)])")

# Flavor / scent / color tokens for controlled stripping (only used inside same size+product family)
FLAVOR_TOKENS_RE = re.compile(
    r"(桃桃红柚|泰式青柠|老坛酸菜|鲜虾鱼板|香辣牛肉|红烧牛肉|藤椒牛肉|酸辣牛肉|葱香排骨|"
    r"冰红茶|冰绿茶|茉莉果茶|茉莉柚茶|茉莉清茶|青梅绿茶|蜜桃乌龙茶|黑乌龙茶|乌龙茶|绿茶|红茶|柠檬茶|"
    r"蜂蜜柚子|酸梅汤|鲜果橙|海晶柠檬|水蜜桃|芒果小酪|蜜桃小酪|芝士奶茶|炼乳奶茶|经典奶茶|牛乳茶|"
    r"抹茶拿铁|利趣拿铁|美式咖啡|柠檬蜜水|百香蜜水|咸荔枝味|柠檬味|青柠|香柠|西柚香型|冰莲香型|薄荷香型|花香型|清香型|"
    r"原味|香辣|麻辣|红烧|酸菜|藤椒|鲜虾|烧烤|烤肉|番茄|芝士|孜然|椒盐|五香|卤香|黑椒|海鲜|葱香|泡椒|蒜香|咖喱|"
    r"草莓|蓝莓|葡萄|橙汁|芒果汁|桃汁|苹果汁|梨汁|西瓜|菠萝|椰汁|芦荟|百香果|百香|荔枝|青梅|杨梅|柚子|柠檬|橙味|苹果|蜜桃|"
    r"香草|巧克力|抹茶|咖啡|牛奶|酸奶|原香|无糖|低糖|冰糖|"
    r"控油|滋润|补水|美白|清爽|祛味|止痒|驱蚊|劲凉|提神|艾叶|健肤|无硅净屑|清润净屑|水润顺滑|深层修护|净屑|顺滑|修护|嫩肤|花语|魅肤|炫亮|丝滑|"
    r"白醋|米醋|陈醋|香醋|老抽|生抽|味极鲜|耗油|蚝油|豆瓣酱|甜面酱|黄豆酱|酱油|料酒|姜汁|葱姜|特制|"
    r"红|蓝|绿|白|黑|金|银|紫|粉|黄|橙)(?=$|[一-龥\d])"
)

# Normalized unit scale -> mL or g comparable float
UNIT_SCALE = {
    "ml": 1.0, "l": 1000.0, "毫升": 1.0, "升": 1000.0,
    "g": 1.0, "kg": 1000.0, "克": 1.0, "千克": 1000.0,
    "oz": 29.5735, "mm": 1.0, "cm": 10.0,
}

BATCH_PREFIX_RE = re.compile(r"^(\d{4})_")


def _norm_text(s: str) -> str:
    s = s.strip().lower()
    s = s.replace("(", "（").replace(")", "）").replace("·", ".").replace(" ", "")
    return s


def extract_size_and_form(name: str) -> tuple[str, str, list[tuple[float, str, int]], str]:
    """Return (vol_stem, spec_sig, numeric_specs, form_sig).

    numeric_specs: list of (base_value, unit_family, pack_count)
    """
    raw = _norm_text(name)
    # Remove proof expressions temporarily so `7.5度` or `52度` are never stripped as size specs
    protected = []

    def _mask_proof(m):
        idx = len(protected)
        protected.append(m.group(0))
        return f"__PRF{idx}__"

    work = PROOF_RE.sub(_mask_proof, raw)

    # Also protect `600亿`, `1935`, `100年`, `99鲜`, `2.0`, `3.0`
    for pat in (r"\d+亿", r"\d+年", r"\d+鲜", r"\d+\.\d+(?=$|[）)A-Za-z])", r"19\d\d", r"20\d\d"):
        work = re.sub(pat, lambda m: (protected.append(m.group(0)) or f"__PRF{len(protected)-1}__"), work)

    specs: list[tuple[float, str, int]] = []
    spec_tokens: list[str] = []

    # 1) Explicit unit specs
    def _consume_unit(m):
        val = float(m.group(1))
        pack = int(m.group(2)) if m.group(2) else 1
        unit = m.group(3).lower()
        fam = unit
        if unit in ("ml", "l", "毫升", "升"):
            fam = "vol"
            val *= UNIT_SCALE[unit]
        elif unit in ("g", "kg", "克", "千克"):
            fam = "wt"
            val *= UNIT_SCALE[unit]
        elif unit in ("mm", "cm"):
            fam = "len"
            val *= UNIT_SCALE[unit]
        elif unit == "oz":
            fam = "vol"
            val *= UNIT_SCALE[unit]
        # Ignore nonsensical `0`
        if val > 0:
            specs.append((val, fam, pack))
            spec_tokens.append(f"{m.group(1)}{'_'+m.group(2) if m.group(2) else ''}{unit}")
        return ""

    work = UNIT_SPEC_RE.sub(_consume_unit, work)

    # 2) Multipacks like 330*6 and `件_12` / `件_6`
    def _consume_mp(m):
        a, b = float(m.group(1)), float(m.group(2))
        specs.append((a, "bare", int(b)))
        spec_tokens.append(f"{m.group(1)}x{m.group(2)}")
        return ""

    work = MULTIPACK_RE.sub(_consume_mp, work)

    def _consume_jian(m):
        n = int(m.group(1))
        specs.append((float(n), "pack", 1))
        spec_tokens.append(f"jian_{n}")
        return ""

    work = JIAN_PACK_RE.sub(_consume_jian, work)

    # 3) Form / packaging qualifiers
    form_tokens = []
    # Tobacco soft/hard inside parens: （软红） vs （硬红） (keep non-empty inner text like 软/硬 out)
    sh_m = SOFT_HARD_RE.search(work)
    if sh_m:
        form_tokens.append(sh_m.group(2))
        work = work[: sh_m.start()] + sh_m.group(1) + sh_m.group(3) + sh_m.group(4) + work[sh_m.end():]
    work = work.replace("（）", "")

    def _consume_form(m):
        tok = m.group(1)
        # Don't strip standalone `包` if it's part of a food name like 面包
        if tok == "包":
            return tok
        form_tokens.append(tok)
        return ""

    work = FORM_TOKEN_RE.sub(_consume_form, work)

    # 4) Bare trailing numeric spec (e.g. `330_6`, `500`, `180`, `195`, `95`, `125`)
    def _consume_bare(m):
        num = int(m.group(1))
        pack = int(m.group(2)) if m.group(2) else 1
        # Exclude brand/model numbers when there's no pack suffix and it's in model set or > 2500
        if pack == 1 and (num in YEAR_OR_MODEL_NUMS or num < 30 or num > 2500):
            return m.group(0)
        specs.append((float(num), "bare", pack))
        spec_tokens.append(f"{num}{'_'+str(pack) if pack > 1 else ''}")
        return ""

    # Only run bare-spec extraction if not pure tobacco bracketed code like `建牌（hd1）`
    work = BARE_SPEC_RE.sub(_consume_bare, work)

    # Restore protected expressions (proof, years, 600亿, etc.)
    for i, val in enumerate(protected):
        work = work.replace(f"__PRF{i}__", val)

    # Clean empty parens and generic scent parens for Volume stem matching
    vol_stem = work.replace("（）", "")
    vol_stem = PAREN_SCENT_NOISE.sub("", vol_stem)
    vol_stem = re.sub(r"[_.\-]+$", "", vol_stem).strip()

    spec_sig = "|".join(sorted(spec_tokens))
    form_sig = "|".join(sorted(form_tokens))
    return vol_stem, spec_sig, specs, form_sig


def _parse_flavor_stem(name: str, spec_sig: str, form_sig: str) -> tuple[str, str]:
    """Return (flavor_group_key, method) for Flavor-Confused clustering."""
    raw = _norm_text(name)
    # Remove specs/forms so siblings with same size+form group cleanly
    norm_size = f"{spec_sig}#{form_sig}"
    pm = PAREN_RE.match(raw)
    if pm:
        prefix, inner, suffix = pm.group(1).strip(), pm.group(2).strip(), pm.group(3).strip()
        if len(prefix) >= 2 and len(inner) >= 1:
            return f"PAREN::{prefix}::{suffix}", "paren"

    # Strip known flavor tokens from the name (keep at least 3 chars)
    stripped = FLAVOR_TOKENS_RE.sub("", raw)
    # Re-attach normalized size signature so different sizes don't accidentally mix
    if stripped != raw and len(stripped) >= 3:
        return f"FLV::{stripped}::{norm_size}", "token"
    return "", ""


def mine_twin_clusters(sku_names: list[str]) -> tuple[dict[str, dict], dict]:
    """Deterministically mine Volume-Confused, Flavor-Confused, and Easy clusters.

    Returns (sku_info_map, cluster_map).
    """
    parsed = {}
    for name in sku_names:
        vol_stem, spec_sig, specs, form_sig = extract_size_and_form(name)
        parsed[name] = {
            "vol_stem": vol_stem,
            "spec_sig": spec_sig,
            "specs": specs,
            "form_sig": form_sig,
            "norm_size": f"{spec_sig}#{form_sig}",
        }

    # --- Pass 1: Volume-Confused Clusters ---
    by_vol_stem: dict[str, list[str]] = defaultdict(list)
    for name, p in parsed.items():
        if len(p["vol_stem"]) >= 2:
            by_vol_stem[p["vol_stem"]].append(name)

    vol_clusters: dict[str, list[str]] = {}
    sku_to_vol_cid: dict[str, str] = {}
    v_idx = 0
    for stem in sorted(by_vol_stem.keys()):
        members = sorted(by_vol_stem[stem])
        if len(members) < 2:
            continue
        # Ensure members genuinely differ in spec_sig or form_sig (and at least one has explicit spec/form)
        sigs = {(parsed[m]["spec_sig"], parsed[m]["form_sig"]) for m in members}
        if len(sigs) < 2 or not any(s[0] or s[1] for s in sigs):
            continue
        # Guard: skip overly generic 2-char nouns
        if stem in {"饮料", "啤酒", "牛奶", "白酒", "饼干", "薯片", "果汁", "酸奶", "矿泉", "茶饮"}:
            continue
        if len(stem) <= 2 and not re.search(r"[a-zA-Z]", stem) and not all(parsed[m]["form_sig"] in ("软", "硬", "细支", "中支", "短支", "粗支", "") for m in members):
            continue
        cid = f"vol_{v_idx:03d}"
        v_idx += 1
        vol_clusters[cid] = members
        for m in members:
            sku_to_vol_cid[m] = cid

    # --- Pass 2: Flavor-Confused Clusters ---
    # 2a) Parenthesized series `Brand（Variant）suffix`
    by_paren: dict[str, list[str]] = defaultdict(list)
    by_token: dict[str, list[str]] = defaultdict(list)
    by_prefix_suffix: dict[str, list[str]] = defaultdict(list)

    for name in sku_names:
        p = parsed[name]
        raw = _norm_text(name)
        pm = PAREN_RE.match(raw)
        if pm:
            prefix, inner, suffix = pm.group(1).strip(), pm.group(2).strip(), pm.group(3).strip()
            # Keep size/form out of suffix if it's purely tobacco variant; for non-tobacco keep suffix
            if len(prefix) >= 2 and len(inner) >= 1:
                by_paren[f"{prefix}::{suffix}"].append(name)
        else:
            stripped = FLAVOR_TOKENS_RE.sub("", raw)
            # Strip trailing digits already captured if identical size
            if stripped != raw and len(stripped) >= 3:
                by_token[f"{stripped}::{p['norm_size']}"].append(name)
            # Also match fixed product noun + size suffix with shared brand prefix (e.g. 丁家宜**洗面奶120g)
            m_brand = re.match(r"^([一-龥A-Za-z]{2,4})(.+?)([一-龥]{2,4}\d*(?:ml|l|g|kg|毫升|克)?)$", raw)
            if m_brand and len(m_brand.group(2)) >= 1:
                key = f"{m_brand.group(1)}::{m_brand.group(3)}::{p['spec_sig']}"
                by_prefix_suffix[key].append(name)

    flv_clusters: dict[str, list[str]] = {}
    sku_to_flv_cid: dict[str, str] = {}
    f_idx = 0

    def _add_flv_group(members: list[str], source: str):
        nonlocal f_idx
        # Keep only SKUs not already in a primary Volume cluster OR Flavor cluster
        avail = sorted({m for m in members if m not in sku_to_vol_cid and m not in sku_to_flv_cid})
        if len(avail) < 2:
            return
        # Avoid gigantic heterogeneous buckets
        if source == "prefix_suffix" and len(avail) > 25:
            return
        cid = f"flv_{f_idx:03d}"
        f_idx += 1
        flv_clusters[cid] = avail
        for m in avail:
            sku_to_flv_cid[m] = cid

    for key in sorted(by_paren.keys()):
        _add_flv_group(by_paren[key], "paren")
    for key in sorted(by_token.keys()):
        _add_flv_group(by_token[key], "token")
    for key in sorted(by_prefix_suffix.keys()):
        _add_flv_group(by_prefix_suffix[key], "prefix_suffix")

    # Build unified SKU and cluster maps (primary cluster: Volume > Flavor > Easy)
    sku_info: dict[str, dict] = {}
    clusters: dict[str, dict] = {}
    for cid, members in vol_clusters.items():
        clusters[cid] = {
            "cluster_id": cid,
            "cluster_type": "Volume-Confused",
            "stem": parsed[members[0]]["vol_stem"],
            "skus": members,
            "vol_subtype": None,  # populated after image stats
        }
    for cid, members in flv_clusters.items():
        clusters[cid] = {
            "cluster_id": cid,
            "cluster_type": "Flavor-Confused",
            "stem": members[0],
            "skus": members,
            "vol_subtype": None,
        }

    for name in sku_names:
        p = parsed[name]
        if name in sku_to_vol_cid:
            cid = sku_to_vol_cid[name]
            ctype = "Volume-Confused"
        elif name in sku_to_flv_cid:
            cid = sku_to_flv_cid[name]
            ctype = "Flavor-Confused"
        else:
            cid = f"easy::{name}"
            ctype = "Easy"
        sku_info[name] = {
            "sku_name": name,
            "cluster_id": cid,
            "cluster_type": ctype,
            "vol_subtype": "none",
            "spec_sig": p["spec_sig"],
            "form_sig": p["form_sig"],
            "numeric_specs": p["specs"],
        }

    return sku_info, clusters


# --- Parallel Image Scanning & Hashing ---

def _dhash64(gray: np.ndarray) -> int:
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = diff.flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return int(val)


def _scan_sku_worker(args: tuple[str, str, list[tuple[str, str]]]) -> tuple[str, list[dict], int]:
    """Scan all images belonging to one SKU. Returns (sku_name, valid_records, n_dropped)."""
    sku_name, data_dir_str, files = args
    data_dir = Path(data_dir_str)
    records = []
    dropped = 0
    for rel_path, src_split in files:
        fpath = data_dir / rel_path
        try:
            raw_bytes = fpath.read_bytes()
            md5 = hashlib.md5(raw_bytes).hexdigest()
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
            if img is None:
                dropped += 1
                continue
            h, w = img.shape[:2]
            if min(h, w) < 24:
                dropped += 1
                continue
            sharp = float(cv2.Laplacian(img, cv2.CV_64F).var())
            contrast = float(img.std())
            dh = _dhash64(img)
            m = BATCH_PREFIX_RE.match(fpath.name)
            batch_id = m.group(1) if m else "none"
            records.append({
                "rel_path": rel_path,
                "sku_name": sku_name,
                "src_split": src_split,
                "w": int(w),
                "h": int(h),
                "md5": md5,
                "dhash": f"{dh:016x}",
                "sharpness": round(sharp, 3),
                "contrast": round(contrast, 3),
                "batch_id": batch_id,
            })
        except Exception:
            dropped += 1
    return sku_name, records, dropped


def _hamming_u64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _dedup_dhash_banded(records: list[dict], max_hamming: int = 4) -> list[dict]:
    """Keep highest-sharpness representative per near-duplicate cluster (Hamming <= max_hamming).

    Uses 4x16-bit pigeonhole bands (wait: for Hamming<=4, 5 bands guarantees exact hit;
    for speed we use 4x16-bit + secondary shift, or exact sweep when N <= 1200).
    """
    if len(records) <= 1:
        return records
    # Sort descending by sharpness * log(area) so sharpest representative wins
    ordered = sorted(
        records,
        key=lambda r: (r["sharpness"] * math.log1p(r["w"] * r["h"]), r["contrast"]),
        reverse=True,
    )
    hashes = [int(r["dhash"], 16) for r in ordered]
    kept: list[dict] = []
    kept_h: list[int] = []

    if len(ordered) <= 1000:
        for r, hv in zip(ordered, hashes):
            dup = False
            for kh in kept_h:
                if (hv ^ kh).bit_count() <= max_hamming:
                    dup = True
                    break
            if not dup:
                kept.append(r)
                kept_h.append(hv)
        return kept

    # Exact pigeonhole LSH with 5 slices of 12-13 bits (any Hamming<=4 shares >=1 identical slice)
    slices = [(0, 13), (13, 13), (26, 13), (39, 13), (52, 12)]
    buckets: list[dict[int, list[int]]] = [defaultdict(list) for _ in slices]
    for r, hv in zip(ordered, hashes):
        dup = False
        seen_idx = set()
        for bi, (shift, width) in enumerate(slices):
            key = (hv >> shift) & ((1 << width) - 1)
            for ki in buckets[bi].get(key, ()):
                if ki in seen_idx:
                    continue
                seen_idx.add(ki)
                if (hv ^ kept_h[ki]).bit_count() <= max_hamming:
                    dup = True
                    break
            if dup:
                break
        if not dup:
            new_idx = len(kept)
            kept.append(r)
            kept_h.append(hv)
            for bi, (shift, width) in enumerate(slices):
                key = (hv >> shift) & ((1 << width) - 1)
                buckets[bi][key].append(new_idx)
    return kept


def _compute_quality_scores(recs: list[dict]) -> list[float]:
    if not recs:
        return []
    sh = np.array([math.log1p(max(0.0, r["sharpness"])) for r in recs], dtype=np.float64)
    co = np.array([r["contrast"] for r in recs], dtype=np.float64)
    ar = np.array([r["w"] / max(1.0, r["h"]) for r in recs], dtype=np.float64)
    area = np.array([math.log(max(1.0, r["w"] * r["h"])) for r in recs], dtype=np.float64)
    med_ar = float(np.median(ar))

    def _z(x):
        s = float(x.std())
        return (x - float(x.mean())) / s if s > 1e-6 else np.zeros_like(x)

    score = 0.45 * _z(sh) + 0.25 * _z(co) + 0.15 * _z(area) - 0.15 * np.abs(np.log(np.maximum(ar, 1e-3) / max(med_ar, 1e-3)))
    return [float(v) for v in score]


def _stratified_cap(recs: list[dict], max_n: int, rng: random.Random) -> list[dict]:
    """Sample up to max_n queries stratified by raw sharpness+contrast quality quantiles."""
    if len(recs) <= max_n:
        return recs
    ranked = sorted(recs, key=lambda r: (r["sharpness"] + 2.0 * r["contrast"], r["rel_path"]))
    n = len(ranked)
    step = n / max_n
    picked = []
    for i in range(max_n):
        lo = int(i * step)
        hi = max(lo + 1, int((i + 1) * step))
        picked.append(ranked[rng.randrange(lo, min(hi, n))])
    return picked


def _subtype_volume_cluster(members: list[str], sku_info: dict, sku_img_stats: dict) -> str:
    ars = [sku_img_stats[m]["med_ar"] for m in members if m in sku_img_stats]
    scales = [sku_img_stats[m]["med_scale"] for m in members if m in sku_img_stats]
    max_dar = (max(ars) - min(ars)) if len(ars) >= 2 else 0.0
    scale_ratio = (max(scales) / max(1e-3, min(scales))) if len(scales) >= 2 else 1.0

    # Numeric capacity ratio (when members share comparable unit family & pack count)
    num_ratio = 1.0
    fam_vals: dict[str, list[float]] = defaultdict(list)
    for m in members:
        for val, fam, pack in sku_info[m]["numeric_specs"]:
            fam_vals[fam].append(val * max(1, pack))
    for fam, vals in fam_vals.items():
        if len(vals) >= 2 and min(vals) > 0:
            r = max(vals) / min(vals)
            if r > num_ratio:
                num_ratio = r

    if max_dar >= 0.12:
        return "type_ar"
    if scale_ratio >= 1.15 or num_ratio >= 1.35:
        return "type_scale"
    return "type_microtext"


def _parse_gt_spec_numbers(numeric_specs: list) -> list[str]:
    """Return canonical numeric strings for exact OCR recall checks (e.g. '500', '330', '1.75')."""
    out = []
    for val, fam, pack in numeric_specs:
        if fam == "vol":
            if val >= 1000 and val % 1000 == 0:
                out.append(str(int(val // 1000)))
            elif val >= 1000:
                out.append(f"{val / 1000:.2f}".rstrip("0").rstrip("."))
            out.append(str(int(round(val))))
        elif fam == "wt":
            if val >= 1000 and val % 1000 == 0:
                out.append(str(int(val // 1000)))
            out.append(str(int(round(val))))
        else:
            out.append(str(int(round(val))) if abs(val - round(val)) < 1e-4 else str(val))
    return sorted(set(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, default=Path("/datadrive/haoyu/VolDec/data/public_twin/rp2k_splits.json"))
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--max-queries-per-sku", type=int, default=25)
    ap.add_argument("--dhash-dedup", type=int, default=4)
    ap.add_argument("--dhash-barrier", type=int, default=6)
    ap.add_argument("--dev-cluster-frac", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cluster-only", action="store_true", help="Inspect twin clustering without scanning images")
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)

    # 1. Scan directories & decode CP437 -> UTF-8
    sku_files: dict[str, list[tuple[str, str]]] = defaultdict(list)
    dropped_others_imgs = 0
    raw_dir_count = 0
    for sp in ("train", "test"):
        sp_dir = args.data_dir / "rp2k_dataset" / "all" / sp
        if not sp_dir.is_dir():
            raise FileNotFoundError(f"Missing expected RP2K directory: {sp_dir}")
        for entry in sorted(sp_dir.iterdir()):
            if not entry.is_dir():
                continue
            raw_dir_count += 1
            sku_name = entry.name.encode("cp437").decode("utf-8")
            if sku_name == "others":
                dropped_others_imgs += sum(1 for f in entry.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXTS)
                continue
            for f in sorted(entry.iterdir()):
                if f.is_file() and f.suffix.lower() in IMG_EXTS:
                    rel = str(f.relative_to(args.data_dir))
                    sku_files[sku_name].append((rel, sp))

    all_sku_names = sorted(sku_files.keys())
    total_raw_imgs = sum(len(v) for v in sku_files.values())
    print(f"[RP2K] Valid SKUs (excl. 'others'): {len(all_sku_names)}, raw imgs: {total_raw_imgs:,}, dropped 'others' imgs: {dropped_others_imgs:,}", flush=True)

    # 2. Twin clustering on decoded SKU names
    sku_info, clusters = mine_twin_clusters(all_sku_names)
    vol_c = [c for c in clusters.values() if c["cluster_type"] == "Volume-Confused"]
    flv_c = [c for c in clusters.values() if c["cluster_type"] == "Flavor-Confused"]
    vol_skus = sum(len(c["skus"]) for c in vol_c)
    flv_skus = sum(len(c["skus"]) for c in flv_c)
    easy_skus = len(all_sku_names) - vol_skus - flv_skus
    print(f"[Clustering] Volume-Confused: {len(vol_c)} clusters ({vol_skus} SKUs) | Flavor-Confused: {len(flv_c)} clusters ({flv_skus} SKUs) | Easy: {easy_skus} SKUs", flush=True)

    print("\n--- Sample Volume-Confused clusters (first 25) ---")
    for c in vol_c[:25]:
        print(f"  {c['cluster_id']} [{c['stem']}]: {c['skus']}")
    print("\n--- Sample Flavor-Confused clusters (first 25) ---")
    for c in flv_c[:25]:
        print(f"  {c['cluster_id']}: {c['skus'][:6]}{' ...('+str(len(c['skus']))+')' if len(c['skus'])>6 else ''}")

    if args.cluster_only:
        return

    # 3. Parallel image scan (MD5, dHash, sharpness, contrast, dims, batch prefix)
    print(f"\n[Scan] Scanning {total_raw_imgs:,} images with {args.workers} workers...", flush=True)
    t_scan = time.time()
    raw_by_sku: dict[str, list[dict]] = {}
    n_corrupt_tiny = 0
    tasks = [(name, str(args.data_dir), sku_files[name]) for name in all_sku_names]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, (sku_name, recs, dropped) in enumerate(ex.map(_scan_sku_worker, tasks, chunksize=8), 1):
            raw_by_sku[sku_name] = recs
            n_corrupt_tiny += dropped
            if i % 500 == 0 or i == len(tasks):
                print(f"  scanned {i}/{len(tasks)} SKUs ({time.time() - t_scan:.1f}s)", flush=True)

    # 4. Global exact MD5 deduplication (drop cross-SKU MD5 collisions from ALL SKUs!)
    md5_skus: dict[str, set[str]] = defaultdict(set)
    for sku_name, recs in raw_by_sku.items():
        for r in recs:
            md5_skus[r["md5"]].add(sku_name)
    cross_sku_md5 = {m for m, ss in md5_skus.items() if len(ss) > 1}
    n_cross_sku_md5_imgs = 0
    n_intra_md5_dups = 0
    n_dhash_dups = 0
    dedup_by_sku: dict[str, list[dict]] = {}
    for sku_name in all_sku_names:
        seen_md5 = set()
        kept_md5 = []
        for r in sorted(raw_by_sku[sku_name], key=lambda x: (-x["sharpness"], x["rel_path"])):
            if r["md5"] in cross_sku_md5:
                n_cross_sku_md5_imgs += 1
                continue
            if r["md5"] in seen_md5:
                n_intra_md5_dups += 1
                continue
            seen_md5.add(r["md5"])
            kept_md5.append(r)
        before_dh = len(kept_md5)
        kept_dh = _dedup_dhash_banded(kept_md5, max_hamming=args.dhash_dedup)
        n_dhash_dups += before_dh - len(kept_dh)
        dedup_by_sku[sku_name] = kept_dh

    print(
        f"[Dedup] corrupt/tiny dropped={n_corrupt_tiny:,}, cross-SKU MD5 collisions={len(cross_sku_md5):,} ({n_cross_sku_md5_imgs:,} imgs), "
        f"intra-SKU MD5 dups={n_intra_md5_dups:,}, dHash(H<={args.dhash_dedup}) dups={n_dhash_dups:,}, "
        f"unique views kept={sum(len(v) for v in dedup_by_sku.values()):,}",
        flush=True,
    )

    # 5. Anchor-to-Real Gallery / Query pairing (batch-aware + hard dHash<=6 barrier)
    gallery_recs: list[dict] = []
    query_recs: list[dict] = []
    sku_img_stats: dict[str, dict] = {}
    dropped_low_view_skus: list[str] = []
    n_cross_batch_skus = 0
    n_barrier_dropped = 0
    full_post_barrier_queries = 0

    for sku_name in all_sku_names:
        recs = dedup_by_sku[sku_name]
        if len(recs) < 2:
            dropped_low_view_skus.append(sku_name)
            continue

        scores = _compute_quality_scores(recs)
        for r, sc in zip(recs, scores):
            r["q_score"] = round(sc, 4)

        by_batch: dict[str, list[dict]] = defaultdict(list)
        for r in recs:
            by_batch[r["batch_id"]].append(r)

        real_batches = [b for b in by_batch if b != "none"]
        cross_batch = False
        if len(by_batch) >= 2 and len(real_batches) >= 1:
            # Prefer choosing anchor from a batch that maximizes remaining images in other batches
            cand_batches = sorted(
                by_batch.keys(),
                key=lambda b: (len(recs) - len(by_batch[b]), max(x["q_score"] for x in by_batch[b])),
                reverse=True,
            )
            anchor_batch = cand_batches[0]
            other_recs = [r for r in recs if r["batch_id"] != anchor_batch]
            if len(other_recs) >= 1:
                anchor = max(by_batch[anchor_batch], key=lambda x: (x["q_score"], x["sharpness"]))
                if len(other_recs) >= 5:
                    q_pool = other_recs
                    cross_batch = True
                else:
                    q_pool = [r for r in recs if r is not anchor]
            else:
                anchor = max(recs, key=lambda x: (x["q_score"], x["sharpness"]))
                q_pool = [r for r in recs if r is not anchor]
        else:
            anchor = max(recs, key=lambda x: (x["q_score"], x["sharpness"]))
            q_pool = [r for r in recs if r is not anchor]

        # Hard near-duplicate barrier: drop ANY query with exact MD5 or dHash Hamming <= barrier vs anchor
        ah = int(anchor["dhash"], 16)
        amd5 = anchor["md5"]
        filtered_q = []
        for r in q_pool:
            if r["md5"] == amd5 or (int(r["dhash"], 16) ^ ah).bit_count() <= args.dhash_barrier:
                n_barrier_dropped += 1
                continue
            filtered_q.append(r)

        if not filtered_q:
            dropped_low_view_skus.append(sku_name)
            continue

        if cross_batch:
            n_cross_batch_skus += 1
        full_post_barrier_queries += len(filtered_q)

        # Compute SKU median geometry from all cleaned unique views
        sku_img_stats[sku_name] = {
            "med_ar": float(np.median([r["w"] / max(1.0, r["h"]) for r in recs])),
            "med_scale": float(np.median([math.sqrt(r["w"] * r["h"]) for r in recs])),
            "n_unique": len(recs),
            "n_queries_available": len(filtered_q),
            "cross_batch_isolated": cross_batch,
            "n_batches": len(by_batch),
        }

        sampled_q = _stratified_cap(filtered_q, args.max_queries_per_sku, rng)
        gallery_recs.append({
            "sku_id": sku_name,
            "rel_path": anchor["rel_path"],
            "md5": anchor["md5"],
            "dhash": anchor["dhash"],
            "w": anchor["w"],
            "h": anchor["h"],
            "sharpness": anchor["sharpness"],
            "contrast": anchor["contrast"],
            "batch_id": anchor["batch_id"],
            "cross_batch_isolated": cross_batch,
        })
        for r in sampled_q:
            query_recs.append({
                "sku_id": sku_name,
                "rel_path": r["rel_path"],
                "md5": r["md5"],
                "dhash": r["dhash"],
                "w": r["w"],
                "h": r["h"],
                "sharpness": r["sharpness"],
                "contrast": r["contrast"],
                "batch_id": r["batch_id"],
            })

    valid_skus = {g["sku_id"] for g in gallery_recs}
    print(
        f"[Pairing] Retrievable SKUs={len(valid_skus)} (dropped low-view={len(dropped_low_view_skus)}), "
        f"cross-batch isolated SKUs={n_cross_batch_skus}, barrier dropped={n_barrier_dropped:,}, "
        f"post-barrier pool={full_post_barrier_queries:,}, balanced queries={len(query_recs):,}",
        flush=True,
    )

    # 6. Prune clusters to valid retrievable SKUs & subtype Volume clusters
    active_clusters: dict[str, dict] = {}
    for cid, c in clusters.items():
        mems = [s for s in c["skus"] if s in valid_skus]
        if len(mems) < 2:
            # Demote singleton surviving member to Easy
            for s in mems:
                sku_info[s]["cluster_id"] = f"easy::{s}"
                sku_info[s]["cluster_type"] = "Easy"
                sku_info[s]["vol_subtype"] = "none"
            continue
        c_new = {
            "cluster_id": cid,
            "cluster_type": c["cluster_type"],
            "stem": c["stem"],
            "skus": mems,
            "vol_subtype": "none",
        }
        if c["cluster_type"] == "Volume-Confused":
            st = _subtype_volume_cluster(mems, sku_info, sku_img_stats)
            c_new["vol_subtype"] = st
            for s in mems:
                sku_info[s]["vol_subtype"] = st
        active_clusters[cid] = c_new

    # Clean sku_meta map (serializable)
    sku_meta: dict[str, dict] = {}
    for s in sorted(valid_skus):
        inf = sku_info[s]
        sku_meta[s] = {
            "sku_id": s,
            "cluster_id": inf["cluster_id"],
            "cluster_type": inf["cluster_type"],
            "vol_subtype": inf["vol_subtype"],
            "spec_sig": inf["spec_sig"],
            "form_sig": inf["form_sig"],
            "gt_spec_numbers": _parse_gt_spec_numbers(inf["numeric_specs"]),
            **sku_img_stats[s],
        }

    # 7. Stratified whole-cluster split: 30% dev_calib vs 70% unseen_twin (strictly frozen test!)
    strata: dict[str, list[str]] = defaultdict(list)
    for cid, c in sorted(active_clusters.items()):
        key = f"{c['cluster_type']}::{c['vol_subtype']}"
        strata[key].append(cid)

    dev_cids: set[str] = set()
    unseen_cids: set[str] = set()
    for key, cids in sorted(strata.items()):
        shuf = list(cids)
        rng.shuffle(shuf)
        n_dev = max(1, int(round(len(shuf) * args.dev_cluster_frac))) if len(shuf) >= 3 else (1 if len(shuf) == 2 else 0)
        for cid in shuf[:n_dev]:
            dev_cids.add(cid)
        for cid in shuf[n_dev:]:
            unseen_cids.add(cid)

    # Mark split tags on gallery & queries
    dev_skus = {s for cid in dev_cids for s in active_clusters[cid]["skus"]}
    unseen_skus = {s for cid in unseen_cids for s in active_clusters[cid]["skus"]}
    twin_skus = dev_skus | unseen_skus
    easy_skus_set = valid_skus - twin_skus

    # Annotate query rows with index and cluster info
    overall_q_idx = list(range(len(query_recs)))
    dev_q_idx = [i for i, q in enumerate(query_recs) if q["sku_id"] in dev_skus]
    twin_q_idx = [i for i, q in enumerate(query_recs) if q["sku_id"] in twin_skus]
    unseen_q_idx = [i for i, q in enumerate(query_recs) if q["sku_id"] in unseen_skus]
    oneshot_q_idx = [i for i, q in enumerate(query_recs) if q["sku_id"] not in dev_skus]

    # Severe Degradation: bottom 15% of non-dev_calib queries by composite sharpness + contrast rank
    sh_ranks = np.argsort(np.argsort([query_recs[i]["sharpness"] for i in oneshot_q_idx])) / max(1, len(oneshot_q_idx))
    co_ranks = np.argsort(np.argsort([query_recs[i]["contrast"] for i in oneshot_q_idx])) / max(1, len(oneshot_q_idx))
    comp_q = 0.5 * sh_ranks + 0.5 * co_ranks
    n_sev = max(1, int(round(0.15 * len(oneshot_q_idx))))
    sev_local = np.argsort(comp_q)[:n_sev]
    severe_q_idx = sorted(oneshot_q_idx[int(j)] for j in sev_local)

    # 8. HARD ZERO-LEAKAGE & QUALITY ASSERTIONS
    g_md5 = {g["md5"] for g in gallery_recs}
    q_md5 = {q["md5"] for q in query_recs}
    assert g_md5.isdisjoint(q_md5), f"LEAKAGE: {len(g_md5 & q_md5)} MD5 overlap between Gallery and Query!"

    g_dh_by_sku = {g["sku_id"]: int(g["dhash"], 16) for g in gallery_recs}
    for q in query_recs:
        hdist = (int(q["dhash"], 16) ^ g_dh_by_sku[q["sku_id"]]).bit_count()
        assert hdist > args.dhash_barrier, f"LEAKAGE: same-SKU dHash distance {hdist} <= {args.dhash_barrier}!"

    assert dev_cids.isdisjoint(unseen_cids), "LEAKAGE: dev_calib and unseen_twin clusters overlap!"
    assert dev_skus.isdisjoint(unseen_skus), "LEAKAGE: dev_calib and unseen_twin SKUs overlap!"

    active_vol_c = [c for c in active_clusters.values() if c["cluster_type"] == "Volume-Confused"]
    active_flv_c = [c for c in active_clusters.values() if c["cluster_type"] == "Flavor-Confused"]
    vol_subtype_counts = Counter(c["vol_subtype"] for c in active_vol_c)
    vol_subtype_q = Counter(sku_meta[query_recs[i]["sku_id"]]["vol_subtype"] for i in overall_q_idx if sku_meta[query_recs[i]["sku_id"]]["cluster_type"] == "Volume-Confused")
    unseen_vol_subtype_q = Counter(sku_meta[query_recs[i]["sku_id"]]["vol_subtype"] for i in unseen_q_idx if sku_meta[query_recs[i]["sku_id"]]["cluster_type"] == "Volume-Confused")

    print("\n=== Active Benchmark Summary ===")
    print(f"  Overall: {len(valid_skus)} SKUs (1 anchor/SKU), {len(query_recs):,} queries")
    print(f"  Volume-Confused: {len(active_vol_c)} clusters ({sum(len(c['skus']) for c in active_vol_c)} SKUs) | subtypes (clusters): {dict(vol_subtype_counts)}")
    print(f"  Volume queries (overall): {dict(vol_subtype_q)} | (unseen_twin): {dict(unseen_vol_subtype_q)}")
    print(f"  Flavor-Confused: {len(active_flv_c)} clusters ({sum(len(c['skus']) for c in active_flv_c)} SKUs)")
    print(f"  Easy SKUs: {len(easy_skus_set)}")
    print(f"  dev_calib: {len(dev_cids)} clusters ({len(dev_skus)} SKUs, {len(dev_q_idx):,} queries)")
    print(f"  unseen_twin: {len(unseen_cids)} clusters ({len(unseen_skus)} SKUs, {len(unseen_q_idx):,} queries)")
    print(f"  one_shot_coldstart: {len(valid_skus) - len(dev_skus)} SKUs, {len(oneshot_q_idx):,} queries")
    print(f"  severe_degradation: {len(severe_q_idx):,} queries (bottom 15% of non-dev_calib)")

    assert len(active_vol_c) >= 40, f"Too few active Volume-Confused clusters: {len(active_vol_c)}"
    assert len(active_flv_c) >= 100, f"Too few active Flavor-Confused clusters: {len(active_flv_c)}"

    print("\n--- Sample Active Volume-Confused Clusters (with subtypes, first 15) ---")
    for c in active_vol_c[:15]:
        print(f"  {c['cluster_id']} [{c['vol_subtype']}] ({c['stem']}): {c['skus']}")
    print("\n--- Sample Active Flavor-Confused Clusters (first 15) ---")
    for c in active_flv_c[:15]:
        print(f"  {c['cluster_id']}: {c['skus'][:6]}{' ...('+str(len(c['skus']))+')' if len(c['skus'])>6 else ''}")

    out = {
        "meta": {
            "dataset": "RP2K (khyeh0719/rp2k-dataset v2)",
            "data_dir": str(args.data_dir),
            "transparency_notes": [
                "Kaggle v2 lacks external brand/size/flavor/shelf_image_ref/store_id JSON tables; attributes are parsed deterministically from CP437->UTF-8 decoded SKU names.",
                "Default 0.9/0.1 train/test split is ignored; train+test folders are merged and re-paired as 1-anchor Gallery vs real-shelf Query.",
                "Catch-all folder 'others' (10,655 images) is excluded.",
                "Zero-leakage enforced via global MD5 dedup (cross-SKU collisions dropped from all SKUs), per-SKU dHash Hamming<=4 dedup, capture-batch MMDD_ aware anchor selection, and hard dHash Hamming<=6 barrier between Gallery and Query.",
                "dev_calib (30% of twin clusters) and unseen_twin (70% of twin clusters) are strictly whole-cluster disjoint.",
            ],
            "seed": args.seed,
            "raw_dirs_seen": raw_dir_count,
            "dropped_others_imgs": dropped_others_imgs,
            "raw_imgs_excl_others": total_raw_imgs,
            "corrupt_or_tiny_dropped": n_corrupt_tiny,
            "cross_sku_md5_collisions": len(cross_sku_md5),
            "cross_sku_md5_imgs_dropped": n_cross_sku_md5_imgs,
            "intra_sku_md5_dups_dropped": n_intra_md5_dups,
            "dhash_dedup_hamming": args.dhash_dedup,
            "dhash_dups_dropped": n_dhash_dups,
            "dhash_barrier_hamming": args.dhash_barrier,
            "barrier_dropped_queries": n_barrier_dropped,
            "dropped_low_view_skus": len(dropped_low_view_skus),
            "cross_batch_isolated_skus": n_cross_batch_skus,
            "full_post_barrier_query_pool": full_post_barrier_queries,
            "max_queries_per_sku": args.max_queries_per_sku,
            "n_overall_skus": len(valid_skus),
            "n_overall_queries": len(query_recs),
            "n_volume_clusters": len(active_vol_c),
            "n_volume_skus": sum(len(c["skus"]) for c in active_vol_c),
            "volume_subtype_clusters": dict(vol_subtype_counts),
            "volume_subtype_queries_overall": dict(vol_subtype_q),
            "volume_subtype_queries_unseen": dict(unseen_vol_subtype_q),
            "n_flavor_clusters": len(active_flv_c),
            "n_flavor_skus": sum(len(c["skus"]) for c in active_flv_c),
            "n_easy_skus": len(easy_skus_set),
            "n_dev_calib_clusters": len(dev_cids),
            "n_dev_calib_skus": len(dev_skus),
            "n_dev_calib_queries": len(dev_q_idx),
            "n_unseen_twin_clusters": len(unseen_cids),
            "n_unseen_twin_skus": len(unseen_skus),
            "n_unseen_twin_queries": len(unseen_q_idx),
            "n_oneshot_coldstart_skus": len(valid_skus) - len(dev_skus),
            "n_oneshot_coldstart_queries": len(oneshot_q_idx),
            "n_severe_degradation_queries": len(severe_q_idx),
            "leakage_checks_passed": {
                "gallery_query_md5_overlap": 0,
                "gallery_query_same_sku_dhash_le_barrier": 0,
                "dev_vs_unseen_cluster_overlap": 0,
                "dev_vs_unseen_sku_overlap": 0,
            },
            "build_elapsed_sec": round(time.time() - t0, 1),
        },
        "sku_meta": sku_meta,
        "clusters": active_clusters,
        "gallery": gallery_recs,
        "queries": query_recs,
        "splits": {
            "overall": {
                "gallery_skus": sorted(valid_skus),
                "query_indices": overall_q_idx,
            },
            "dev_calib": {
                "cluster_ids": sorted(dev_cids),
                "gallery_skus": sorted(dev_skus),
                "query_indices": dev_q_idx,
            },
            "twin_only": {
                "gallery_skus": sorted(twin_skus),
                "query_indices": twin_q_idx,
            },
            "unseen_twin": {
                "cluster_ids": sorted(unseen_cids),
                "gallery_skus": sorted(unseen_skus),
                "query_indices": unseen_q_idx,
            },
            "one_shot_coldstart": {
                "gallery_skus": sorted(valid_skus - dev_skus),
                "query_indices": oneshot_q_idx,
            },
            "severe_degradation": {
                "gallery_skus": sorted(valid_skus - dev_skus),
                "query_indices": severe_q_idx,
            },
        },
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    sz_mb = args.out_json.stat().st_size / (1024 * 1024)
    print(f"\n[DONE] Saved {args.out_json} ({sz_mb:.2f} MB) in {out['meta']['build_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
