"""Offline CPU sharpness/contrast scorer for OmniSKU-120K Stage 2 training real crops.

ZERO LEAKAGE: Reads ONLY idx.get_stage2_train_records() (partition == train_full,
within stage2_twin_skus.json). NEVER scores val_seen, test_unseen_clusters,
test_coldstart, test_1shot, or RP2K.

Outputs JSON:
  {
    "meta": {
      "n_records": ...,
      "n_skus": ...,
      "quantiles_global": {...},
      "quantiles_by_slice": {...}
    },
    "scores": {
      "<sample_key>": [lap_var, contrast, q_score, sharpness_u]
    }
  }
where:
  - lap_var: Laplacian variance on content_box grayscale (longest side capped at 256px)
  - contrast: grayscale standard deviation
  - q_score: 0.7 * global_rank_pct(lap_var) + 0.3 * global_rank_pct(contrast) in [0, 1]
  - sharpness_u: sigmoid((log1p(lap_var) - 4.8) / 1.2)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voldec.data.omnisku_index import TarShardReader, crop_content_box, load_omnisku_index


def _compute_metrics(img_384, content_box) -> tuple[float, float, float]:
    body, _ = crop_content_box(img_384, content_box)
    arr = np.asarray(body.convert("L"))
    h, w = arr.shape
    if min(h, w) < 8:
        return 0.0, 0.0, 0.05
    if max(h, w) > 256:
        scale = 256.0 / float(max(h, w))
        nw = max(8, int(round(w * scale)))
        nh = max(8, int(round(h * scale)))
        arr = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA)
    lap_var = float(cv2.Laplacian(arr, cv2.CV_64F).var())
    contrast = float(arr.std())
    z = (np.log1p(max(lap_var, 0.0)) - 4.8) / 1.2
    sharp_u = float(1.0 / (1.0 + np.exp(-np.clip(z, -10.0, 10.0))))
    if not (np.isfinite(lap_var) and np.isfinite(contrast) and np.isfinite(sharp_u)):
        return 0.0, 0.0, 0.05
    return lap_var, contrast, sharp_u


def _worker_shard(args: tuple[str, list[dict]]) -> list[tuple[str, float, float, float, str, str]]:
    data_dir_str, recs = args
    reader = TarShardReader(Path(data_dir_str))
    out = []
    for r in recs:
        im = reader.read_rec(r)
        lv, con, su = _compute_metrics(im, r["content_box"])
        out.append((r["sample_key"], lv, con, su, r["cluster_type"], r["subtype"]))
    return out


def _rank_pct(values: np.ndarray) -> np.ndarray:
    """Average-tie percentile ranks in [0, 1]."""
    n = len(values)
    if n <= 1:
        return np.ones(n, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64) / float(n - 1)
    return ranks


def _quantiles(arr: np.ndarray) -> dict[str, float]:
    if len(arr) == 0:
        return {}
    qs = (5, 10, 12, 15, 25, 50, 75)
    vals = np.percentile(arr, qs)
    return {f"p{q}": round(float(v), 4) for q, v in zip(qs, vals)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "omnisku120k")
    ap.add_argument("--out-json", type=Path, default=ROOT / "data" / "omnisku120k" / "stage2_train_blur_scores.json")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    idx = load_omnisku_index(args.data_dir)
    recs = idx.get_stage2_train_records()
    forbidden = idx.test_unseen_skus | idx.test_coldstart_skus
    assert all(r["partition"] == "train_full" for r in recs)
    assert all(r["sku_id"] in idx.stage2_sku_set and r["sku_id"] not in forbidden for r in recs)

    # Group by shard for fast sequential tar reads with minimal open FDs
    by_shard: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        by_shard[r["shard"]].append(r)
    tasks = [(str(args.data_dir), shard_recs) for _, shard_recs in sorted(by_shard.items())]
    skus_n = len({r["sku_id"] for r in recs})
    print(
        f"[BlurScore] Scoring {len(recs):,} Stage 2 train real crops "
        f"({skus_n:,} SKUs, {len(tasks)} shards) with {args.workers} CPU workers...",
        flush=True,
    )

    rows = []
    done_shards = 0
    with mp.Pool(processes=args.workers) as pool:
        for res in pool.imap_unordered(_worker_shard, tasks):
            rows.extend(res)
            done_shards += 1
            if done_shards % 20 == 0 or done_shards == len(tasks):
                print(
                    f"  shards {done_shards}/{len(tasks)} | scored={len(rows):,}/{len(recs):,} "
                    f"elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    keys = [x[0] for x in rows]
    lap_arr = np.array([x[1] for x in rows], dtype=np.float64)
    con_arr = np.array([x[2] for x in rows], dtype=np.float64)
    su_arr = np.array([x[3] for x in rows], dtype=np.float64)
    ctypes = [x[4] for x in rows]
    subtypes = [x[5] for x in rows]

    assert np.all(np.isfinite(lap_arr)) and np.all(np.isfinite(con_arr)) and np.all(np.isfinite(su_arr)), (
        "Non-finite sharpness score detected!"
    )

    r_lap = _rank_pct(lap_arr)
    r_con = _rank_pct(con_arr)
    q_arr = 0.7 * r_lap + 0.3 * r_con

    # Collect per-slice stats
    by_slice_lap: dict[str, list[float]] = defaultdict(list)
    by_slice_q: dict[str, list[float]] = defaultdict(list)
    scores_map: dict[str, list[float]] = {}
    for k, lv, con, su, qs, ct, st in zip(keys, lap_arr, con_arr, su_arr, q_arr, ctypes, subtypes):
        scores_map[k] = [round(float(lv), 3), round(float(con), 3), round(float(qs), 5), round(float(su), 4)]
        sl = "volume" if ct == "Volume-Confused" else ("flavor" if ct == "Flavor-Confused" else "easy")
        by_slice_lap[sl].append(float(lv))
        by_slice_q[sl].append(float(qs))
        if st == "type_microtext":
            by_slice_lap["type_microtext"].append(float(lv))
            by_slice_q["type_microtext"].append(float(qs))

    meta = {
        "n_records": len(keys),
        "n_skus": skus_n,
        "elapsed_sec": round(time.time() - t0, 1),
        "formula": "q_score = 0.7 * rank_pct(lap_var) + 0.3 * rank_pct(contrast)",
        "quantiles_global": {
            "lap_var": _quantiles(lap_arr),
            "contrast": _quantiles(con_arr),
            "q_score": _quantiles(q_arr),
        },
        "quantiles_by_slice": {
            sl: {
                "n": len(by_slice_q[sl]),
                "lap_var": _quantiles(np.asarray(by_slice_lap[sl], dtype=np.float64)),
                "q_score": _quantiles(np.asarray(by_slice_q[sl], dtype=np.float64)),
            }
            for sl in sorted(by_slice_q.keys())
        },
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_json.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "scores": scores_map}, f)
    tmp.replace(args.out_json)

    print(f"\n[BlurScore] DONE in {meta['elapsed_sec']}s -> {args.out_json}", flush=True)
    print(f"  Global q_score quantiles: {meta['quantiles_global']['q_score']}", flush=True)
    print(f"  Global lap_var quantiles: {meta['quantiles_global']['lap_var']}", flush=True)
    for sl, info in meta["quantiles_by_slice"].items():
        print(f"  [{sl:14s}] n={info['n']:7,} | lap_p10={info['lap_var']['p10']:6.1f} p15={info['lap_var']['p15']:6.1f} p50={info['lap_var']['p50']:6.1f} | q_p12={info['q_score']['p12']:.4f} q_p15={info['q_score']['p15']:.4f}", flush=True)


if __name__ == "__main__":
    main()
