"""CPU-only RootSIFT + RANSAC geometric registration for OmniSKU-120K Diffusion pairs.

Strictly follows tranSynthPOSM/posm/match.py verification rules:
  - Builds zero-leakage cluster-disjoint & scene-disjoint train/dev splits first.
  - Extracts RootSIFT keypoints once per SKU on its foreground-segmented white-bg catalog.
  - Estimates perspective homography (RANSAC) to each real crop, verifying convexity,
    area ratio, inlier span, inlier count, inside coverage, and blurred intensity correlation.
  - Rejects unregistrable crops (backs/sides/occlusions/mismatches) AND near-exact copies.
  - Emits lightweight JSONL with quad corners & 3-channel RGB gain (0 GB image cache!).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from multiprocessing import Pool
import os
from pathlib import Path
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voldec.data.omnisku_index import TarShardReader, crop_content_box  # noqa: E402
from voldec.diffusion.omnisku_diff_data import build_omnisku_diffusion_splits  # noqa: E402
from voldec.diffusion.sim_compose import segment_white_bg_foreground  # noqa: E402

CORNERS = np.float32([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])

_G_DATA_DIR: Path | None = None
_G_READER: TarShardReader | None = None


def _init_worker(data_dir_str: str):
    global _G_DATA_DIR, _G_READER
    cv2.setNumThreads(1)
    _G_DATA_DIR = Path(data_dir_str)
    _G_READER = TarShardReader(_G_DATA_DIR)


def _keypoints(rgb: np.ndarray):
    h, w = rgb.shape[:2]
    if h < 12 or w < 12:
        return rgb, None, None
    scale = 352.0 / float(max(h, w))
    nw = max(8, int(round(w * scale)))
    nh = max(8, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    small = cv2.resize(rgb, (nw, nh), interpolation=interp)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    pts, desc = cv2.SIFT_create(nfeatures=300, contrastThreshold=0.025).detectAndCompute(gray, None)
    if desc is None or len(pts) < 6:
        return small, None, None
    points = np.float32([k.pt for k in pts]) / np.float32([gray.shape[1], gray.shape[0]])
    desc = np.sqrt(desc / (desc.sum(axis=1, keepdims=True) + 1e-6)).astype(np.float32)
    return small, points, desc


def _verify_pair(ref, query):
    src, p, d = ref
    dst, q, e = query
    if d is None or e is None:
        return None, "no_desc"
    knn = cv2.BFMatcher().knnMatch(d, e, k=2)
    pairs = [m for pair in knn if len(pair) == 2 for m, n in [pair] if m.distance < 0.78 * n.distance]
    if len(pairs) < 7:
        return None, "few_matches"
    a = [m.queryIdx for m in pairs]
    b = [m.trainIdx for m in pairs]
    x, y = p[a], q[b]
    H, mask = cv2.findHomography(x, y, cv2.RANSAC, 0.025, maxIters=500)
    if H is None or mask is None:
        return None, "no_h"
    inliers = int(mask.sum())
    if inliers < 9:
        return None, "few_inliers"
    span = float(cv2.contourArea(cv2.convexHull(y[mask.ravel() > 0])))
    if span < 0.04:
        return None, "small_span"
    corners = cv2.perspectiveTransform(CORNERS[None], H)[0]
    area = float(cv2.contourArea(corners, oriented=True))
    if not cv2.isContourConvex(corners) or not (0.15 < area < 3.0) or float(np.abs(corners - CORNERS).max()) > 0.90:
        return None, "bad_quad"

    h, w = dst.shape[:2]
    Hpx = np.diag([w, h, 1.0]) @ H @ np.diag([1.0 / src.shape[1], 1.0 / src.shape[0], 1.0])
    warp = cv2.warpPerspective(src, Hpx, (w, h))
    inside = cv2.warpPerspective(np.ones(src.shape[:2], dtype=np.uint8), Hpx, (w, h)) > 0
    inside_cov = float(inside.mean())
    if inside_cov < 0.30:
        return None, "low_cov"

    x1 = cv2.GaussianBlur(warp, (7, 7), 2.0)[inside].astype(np.float32)
    y1 = cv2.GaussianBlur(dst, (7, 7), 2.0)[inside].astype(np.float32)
    xs, ys = x1.mean(axis=1), y1.mean(axis=1)
    xs = xs - xs.mean()
    ys = ys - ys.mean()
    corr = float((xs @ ys) / max(float(np.linalg.norm(xs) * np.linalg.norm(ys)), 1e-5))
    if corr <= 0.39:
        return None, "low_corr"
    if corr > 0.985:
        return None, "near_copy"

    score = (
        0.40 * corr
        + 0.25 * min(inliers / 32.0, 1.0)
        + 0.20 * min(span / 0.32, 1.0)
        + 0.15 * (inliers / float(len(pairs)))
    )
    if score <= 0.49:
        return None, "low_score"

    gain = np.clip((y1.mean(axis=0) + 8.0) / (x1.mean(axis=0) + 8.0), 0.38, 1.42)
    return (
        {
            "quad": [round(float(v), 6) for v in corners.flatten()],
            "gain": [round(float(v), 5) for v in gain.tolist()],
            "score": round(float(score), 5),
            "inliers": inliers,
            "corr": round(float(corr), 5),
            "inside_cov": round(inside_cov, 4),
        },
        "ok",
    )


def _process_sku(job: tuple[dict, list[tuple[str, dict]]]):
    c_rec, items = job
    assert _G_READER is not None
    stats = Counter()
    accepted = []
    try:
        cat_384 = _G_READER.read_rec(c_rec)
        cat_body, _ = crop_content_box(cat_384, c_rec["content_box"])
        cat_rgb, _ = segment_white_bg_foreground(cat_body)
        ref = _keypoints(cat_rgb)
        if ref[2] is None:
            stats["cat_no_desc"] += len(items)
            return accepted, dict(stats)
    except Exception:
        stats["cat_err"] += len(items)
        return accepted, dict(stats)

    for split_name, rec in items:
        try:
            real_384 = _G_READER.read_rec(rec)
            real_body, _ = crop_content_box(real_384, rec["content_box"])
            query = _keypoints(np.asarray(real_body))
            reg, reason = _verify_pair(ref, query)
            stats[reason] += 1
            if reg is not None:
                accepted.append(
                    {
                        "sample_key": rec["sample_key"],
                        "sku_id": rec["sku_id"],
                        "split": split_name,
                        "cluster_id": rec["cluster_id"],
                        "scene_id": rec.get("scene_id") or "",
                        "shard": rec["shard"],
                        "offset": int(rec["offset"]),
                        "size": int(rec["size"]),
                        "content_box": rec["content_box"],
                        "orig_w": int(rec["orig_w"]),
                        "orig_h": int(rec["orig_h"]),
                        "cluster_type": rec["cluster_type"],
                        "subtype": rec["subtype"],
                        **reg,
                    }
                )
        except Exception:
            stats["real_err"] += 1
    return accepted, dict(stats)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path("/datadrive/haoyu/VolDec/data/omnisku120k"))
    ap.add_argument("--dev-skus", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--chunksize", type=int, default=16)
    ap.add_argument("--max-skus", type=int, default=0, help="If >0, process only first N SKUs (preview mode)")
    ap.add_argument("--out", type=Path, default=Path("/datadrive/haoyu/VolDec/data/omnisku120k/diffusion_registered_pairs.jsonl"))
    ap.add_argument("--audit-out", type=Path, default=Path("/datadrive/haoyu/VolDec/results/omnisku120k/diffusion/registration_audit.json"))
    args = ap.parse_args()

    t0 = time.time()
    print(f"[reg-cpu] Building zero-leakage split from {args.data_dir}...", flush=True)
    bundle = build_omnisku_diffusion_splits(args.data_dir, dev_skus_target=args.dev_skus, seed=args.seed)
    cat_map = bundle["cat_map"]

    by_sku: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for r in bundle["train"]:
        by_sku[r["sku_id"]].append(("train", r))
    for r in bundle["dev"]:
        by_sku[r["sku_id"]].append(("dev", r))

    sku_ids = sorted(by_sku.keys())
    if args.max_skus > 0:
        # Ensure preview includes both dev and train SKUs across diverse cluster types
        dev_ids = [s for s in sku_ids if by_sku[s][0][0] == "dev"][: max(1, args.max_skus // 4)]
        tr_ids = [s for s in sku_ids if by_sku[s][0][0] == "train"][: max(1, args.max_skus - len(dev_ids))]
        sku_ids = dev_ids + tr_ids

    jobs = [(cat_map[sid], by_sku[sid]) for sid in sku_ids]
    total_pairs_in = sum(len(items) for _, items in jobs)
    print(
        f"[reg-cpu] Starting RootSIFT+RANSAC registration: {len(jobs)} SKUs, {total_pairs_in} candidate pairs, "
        f"workers={args.workers}",
        flush=True,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.out.with_suffix(args.out.suffix + ".tmp")
    total_stats = Counter()
    n_written = 0
    n_tr, n_dv = 0, 0
    tr_skus, dv_skus = set(), set()
    tr_cl, dv_cl = set(), set()
    tr_sc, dv_sc = set(), set()
    tr_keys, dv_keys = [], []
    by_type_ok = Counter()

    with tmp_out.open("w", encoding="utf-8") as fout:
        with Pool(processes=args.workers, initializer=_init_worker, initargs=(str(args.data_dir),)) as pool:
            for done_i, (acc, st) in enumerate(pool.imap_unordered(_process_sku, jobs, chunksize=args.chunksize), 1):
                total_stats.update(st)
                for row in acc:
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n_written += 1
                    by_type_ok[row["cluster_type"]] += 1
                    if row["split"] == "train":
                        n_tr += 1
                        tr_skus.add(row["sku_id"])
                        tr_cl.add(row["cluster_id"])
                        if row["scene_id"]:
                            tr_sc.add(row["scene_id"])
                        tr_keys.append(row["sample_key"])
                    else:
                        n_dv += 1
                        dv_skus.add(row["sku_id"])
                        dv_cl.add(row["cluster_id"])
                        if row["scene_id"]:
                            dv_sc.add(row["scene_id"])
                        dv_keys.append(row["sample_key"])
                if done_i % 2000 == 0 or done_i == len(jobs):
                    dt = time.time() - t0
                    rate = done_i / max(dt, 1e-3)
                    eta = (len(jobs) - done_i) / max(rate, 1e-3)
                    print(
                        f"  [reg-cpu] {done_i}/{len(jobs)} SKUs | accepted={n_written} "
                        f"(tr={n_tr}, dv={n_dv}) | {rate:.1f} SKU/s | elapsed={dt:.1f}s | ETA={eta:.1f}s",
                        flush=True,
                    )

    # Hard zero-leakage re-verification on registered output
    assert tr_skus.isdisjoint(dv_skus), "LEAK: registered train/dev SKU overlap!"
    assert tr_cl.isdisjoint(dv_cl), "LEAK: registered train/dev cluster overlap!"
    assert tr_sc.isdisjoint(dv_sc), "LEAK: registered train/dev scene overlap!"

    tmp_out.replace(args.out)

    tr_sha = hashlib.sha256("\n".join(sorted(tr_keys)).encode("utf-8")).hexdigest()
    dv_sha = hashlib.sha256("\n".join(sorted(dv_keys)).encode("utf-8")).hexdigest()
    audit = {
        "data_dir": str(args.data_dir),
        "out_jsonl": str(args.out),
        "seed": args.seed,
        "max_skus": args.max_skus,
        "elapsed_sec": round(time.time() - t0, 1),
        "candidate_skus": len(jobs),
        "candidate_pairs": total_pairs_in,
        "accepted_pairs": n_written,
        "accept_rate_pct": round(100.0 * n_written / max(1, total_pairs_in), 2),
        "n_train_pairs": n_tr,
        "n_train_skus": len(tr_skus),
        "n_train_clusters": len(tr_cl),
        "n_train_scenes": len(tr_sc),
        "n_dev_pairs": n_dv,
        "n_dev_skus": len(dv_skus),
        "n_dev_clusters": len(dv_cl),
        "n_dev_scenes": len(dv_sc),
        "by_cluster_type_accepted": dict(by_type_ok),
        "reject_stats": dict(total_stats.most_common()),
        "reg_split_sha256": hashlib.sha256(f"{args.seed}|{tr_sha}|{dv_sha}".encode("utf-8")).hexdigest(),
        "zero_leakage_checks": {
            "train_dev_sku_disjoint": True,
            "train_dev_cluster_disjoint": True,
            "train_dev_scene_disjoint": True,
            "source_split_sha256": bundle["audit"]["split_sha256"],
        },
    }
    args.audit_out.parent.mkdir(parents=True, exist_ok=True)
    args.audit_out.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.max_skus == 0:
        done_flag = args.out.with_suffix(args.out.suffix + ".done")
        done_flag.write_text(json.dumps({"accepted_pairs": n_written, "elapsed_sec": audit["elapsed_sec"]}), encoding="utf-8")

    print(f"[reg-cpu] DONE in {audit['elapsed_sec']}s | accepted={n_written}/{total_pairs_in} ({audit['accept_rate_pct']}%)", flush=True)
    print(f"[reg-cpu] Saved {args.out} & {args.audit_out}", flush=True)


if __name__ == "__main__":
    main()
