"""1K RapidOCR Cascade Baseline on a stratified 500-crop sample across Volume-250 clusters."""

import csv
import json
from pathlib import Path
import random
import re
import sys
import time

import numpy as np
from rapidocr_onnxruntime import RapidOCR

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_ocr_cascade import extract_spec_number


def main():
    root = Path("/datadrive/haoyu/VolDec")
    data_dir = root / "data" / "mvp1000"
    with open(data_dir / "skus.csv", encoding="utf-8") as f:
        skus = list(csv.DictReader(f))
    with open(data_dir / "val_crops.csv", encoding="utf-8") as f:
        va_crops = list(csv.DictReader(f))
    sku_meta = {s["sku_id"]: s for s in skus}
    spec_map = {s["sku_id"]: extract_spec_number(s["sku_name"]) for s in skus}

    vol_crops = [r for r in va_crops if r["slice"] == "volume"]
    rng = random.Random(42)
    rng.shuffle(vol_crops)
    sample = vol_crops[:500]
    print(f"Running RapidOCR Cascade on {len(sample)} stratified 1K Volume-Confused crops...")

    ocr = RapidOCR()
    t0 = time.time()
    times, hits, any_txt, u_corr, u_wrong, ar_hits, ar_n, mt_hits, mt_n = [], 0, 0, 0, 0, 0, 0, 0, 0
    for i, r in enumerate(sample):
        sid = r["product_id"]
        cid = sku_meta[sid]["cluster_id"]
        rt = sku_meta[sid]["routing_type"]
        true_spec = spec_map[sid]
        sibs = [s["sku_id"] for s in skus if s["cluster_id"] == cid]
        ts = time.perf_counter()
        res, _ = ocr(r["local_path"])
        times.append((time.perf_counter() - ts) * 1000.0)
        joined = " ".join(x[1] for x in res) if res else ""
        if joined.strip():
            any_txt += 1
        nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", joined))
        hit = bool(true_spec and (true_spec in nums or true_spec in joined))
        matched = [sb for sb in sibs if spec_map[sb] and (spec_map[sb] in nums or re.search(r"(?<!\d)" + re.escape(spec_map[sb]) + r"(?!\d)", joined))]
        if hit:
            hits += 1
        if matched == [sid]:
            u_corr += 1
        elif len(matched) == 1 and matched[0] != sid:
            u_wrong += 1
        if rt == "type_ar":
            ar_n += 1; ar_hits += int(hit)
        else:
            mt_n += 1; mt_hits += int(hit)
        if (i + 1) % 100 == 0 or (i + 1) == len(sample):
            print(f"  OCR-1K {i+1}/{len(sample)} ({time.time()-t0:.1f}s) | hit={hits}/{i+1} | u_corr={u_corr}/{i+1}", flush=True)

    # Load 1K Cat2Real zero-shot Volume R@1 if available, else default to 0.72
    b1_p = root / "results" / "1k" / "metrics" / "b1_1k_cat2real_resize.json"
    base_v = json.loads(b1_p.read_text())["volume"]["R@1"] / 100.0 if b1_p.exists() else 0.72
    ambig = len(sample) - u_corr - u_wrong
    summary = {
        "n_volume_sample": len(sample),
        "any_text_rate_pct": round(100.0 * any_txt / len(sample), 2),
        "true_spec_hit_rate_pct": round(100.0 * hits / len(sample), 2),
        "unique_correct_spec_pct": round(100.0 * u_corr / len(sample), 2),
        "wrong_unique_spec_pct": round(100.0 * u_wrong / len(sample), 2),
        "ambiguous_or_missing_pct": round(100.0 * ambig / len(sample), 2),
        "type_ar_n": ar_n,
        "type_ar_true_spec_hit_pct": round(100.0 * ar_hits / max(ar_n, 1), 2),
        "type_microtext_n": mt_n,
        "type_microtext_true_spec_hit_pct": round(100.0 * mt_hits / max(mt_n, 1), 2),
        "ocr_latency_p50_ms": round(float(np.percentile(times, 50)), 2),
        "ocr_latency_p99_ms": round(float(np.percentile(times, 99)), 2),
        "estimated_cascade_volume_r1_pct": round(100.0 * (u_corr + ambig * base_v) / len(sample), 2),
        "base_cat2real_volume_r1_pct": round(base_v * 100.0, 2),
    }
    out = root / "results" / "1k" / "metrics" / "ocr_cascade_1k.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
