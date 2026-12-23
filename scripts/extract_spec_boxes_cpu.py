"""Parallel CPU-Only RapidOCR Extraction of spec_boxes for Stage 2 SKUs.

STRICT ANTI-LEAKAGE & GPU-ISOLATION GUARANTEE:
  - Forces CUDA_VISIBLE_DEVICES="" before importing ONNXRuntime/RapidOCR so it
    NEVER allocates GPU VRAM or steals compute from Stage 1 DDP.
  - Reads EXCLUSIVELY the 34,120 catalog_white images in stage2_twin_skus.json
    (verified subset of sorted_train_skus.json). ZERO real crops, ZERO test SKUs!
  - Crops content_box -> tight_crop_catalog -> RapidOCR -> r'\\d' filter ->
    4px pad -> normalized [x0, y0, x1, y1] in [0, 1]^4 (area <= 0.35).
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import json
import multiprocessing as mp
from pathlib import Path
import re
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voldec.data.omnisku_index import TarShardReader, crop_content_box, load_omnisku_index
from voldec.data.transforms import tight_crop_catalog

_DIGIT_RE = re.compile(r"\d")
_WORKER_OCR = None
_WORKER_READER = None


def _clamp_box(x0, y0, x1, y1, w, h, pad=4):
    return (
        max(0, int(round(x0)) - pad),
        max(0, int(round(y0)) - pad),
        min(w, int(round(x1)) + pad),
        min(h, int(round(y1)) + pad),
    )


def _box_area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _init_worker(data_dir_str: str):
    global _WORKER_OCR, _WORKER_READER
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from rapidocr_onnxruntime import RapidOCR
    _WORKER_OCR = RapidOCR(
        intra_op_num_threads=1,
        inter_op_num_threads=1,
        det_use_cuda=False,
        cls_use_cuda=False,
        rec_use_cuda=False,
    )
    _WORKER_READER = TarShardReader(data_dir_str)


def _process_item(item: tuple[str, str, int, int, list[float]]):
    sid, shard, offset, size, content_box = item
    try:
        im_384 = _WORKER_READER.read_pil(shard, offset, size)
        im_body, _ = crop_content_box(im_384, content_box)
        im_tight = tight_crop_catalog(im_body)
        w, h = im_tight.size
        res, _ = _WORKER_OCR(np.asarray(im_tight))
        boxes = []
        if res:
            for poly, txt, _conf in res:
                if _DIGIT_RE.search(str(txt)):
                    xs = [pt[0] for pt in poly]
                    ys = [pt[1] for pt in poly]
                    x0, y0, x1, y1 = _clamp_box(min(xs), min(ys), max(xs), max(ys), w, h, pad=4)
                    nb = [
                        round(x0 / max(1, w), 4),
                        round(y0 / max(1, h), 4),
                        round(x1 / max(1, w), 4),
                        round(y1 / max(1, h), 4),
                    ]
                    if 0.0 < _box_area(nb) <= 0.35:
                        boxes.append(nb)
        return sid, boxes, None
    except Exception as e:
        return sid, [], f"{type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("/datadrive/haoyu/VolDec/data/omnisku120k"))
    ap.add_argument("--out", type=Path, default=Path("/datadrive/haoyu/VolDec/data/omnisku120k/spec_boxes_cache.json"))
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--chunksize", type=int, default=16)
    ap.add_argument("--checkpoint-every", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=0, help="If >0, process only N SKUs for smoke test")
    args = ap.parse_args()

    t0 = time.time()
    idx = load_omnisku_index(args.data_dir)
    cat_map = idx.get_stage2_catalog_map()  # STRICT 34,120 train_full catalog_white anchors ONLY
    forbidden = idx.test_unseen_skus | idx.test_coldstart_skus
    assert set(cat_map.keys()).issubset(idx.sorted_train_set)
    assert set(cat_map.keys()).isdisjoint(forbidden)

    target_skus = sorted(cat_map.keys())
    if args.limit > 0:
        target_skus = target_skus[: args.limit]

    partial_p = args.out.with_suffix(".partial.json")
    done_p = args.out.with_suffix(".done")
    results: dict[str, list[list[float]]] = {}
    if partial_p.exists() and args.limit == 0:
        try:
            old = json.loads(partial_p.read_text(encoding="utf-8"))
            results = {k: v for k, v in old.items() if k in cat_map}
            print(f"[SpecOCR CPU] Resuming from {len(results):,} cached entries in {partial_p}", flush=True)
        except Exception:
            results = {}

    todo = [
        (sid, cat_map[sid]["shard"], cat_map[sid]["offset"], cat_map[sid]["size"], cat_map[sid]["content_box"])
        for sid in target_skus
        if sid not in results
    ]
    print(
        f"[SpecOCR CPU] Total={len(target_skus):,} | Todo={len(todo):,} | workers={args.workers} | "
        f"CUDA_VISIBLE_DEVICES='{os.environ.get('CUDA_VISIBLE_DEVICES')}' (CATALOG ONLY — 0 real/test!)",
        flush=True,
    )

    n_err = 0
    n_hit = sum(1 for v in results.values() if len(v) > 0)
    if todo:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=args.workers, initializer=_init_worker, initargs=(str(args.data_dir),)) as pool:
            for i, (sid, boxes, err) in enumerate(pool.imap_unordered(_process_item, todo, chunksize=args.chunksize), start=1):
                results[sid] = boxes
                if boxes:
                    n_hit += 1
                if err is not None:
                    n_err += 1
                    if n_err <= 10:
                        print(f"  [WARN] sku={sid}: {err}", flush=True)
                if i % 1000 == 0 or i == len(todo):
                    el = time.time() - t0
                    rate = i / max(1e-3, el)
                    eta_m = (len(todo) - i) / max(1e-3, rate) / 60.0
                    print(
                        f"  [SpecOCR CPU] {len(results):,}/{len(target_skus):,} "
                        f"hits={n_hit:,} ({100.0*n_hit/max(1,len(results)):.1f}%) "
                        f"errs={n_err} {rate:.1f}img/s eta={eta_m:.1f}m",
                        flush=True,
                    )
                if args.limit == 0 and (i % args.checkpoint_every == 0):
                    tmp_part = partial_p.with_suffix(".partial.tmp")
                    tmp_part.write_text(json.dumps(results), encoding="utf-8")
                    os.replace(tmp_part, partial_p)

    # Final anti-leakage assertion & atomic save
    assert set(results.keys()) == set(target_skus), "Key mismatch in spec_boxes_cache!"
    assert set(results.keys()).issubset(idx.sorted_train_set)
    assert set(results.keys()).isdisjoint(forbidden)

    mt_tot = sum(1 for s in target_skus if idx.stage2_twin_skus[s]["subtype"] == "type_microtext")
    mt_hit = sum(1 for s in target_skus if idx.stage2_twin_skus[s]["subtype"] == "type_microtext" and results[s])
    payload = {
        "meta": {
            "source": "omnisku120k catalog_white ONLY (stage2_twin_skus whitelist, 0 real/test)",
            "coord_space": "tight_crop_catalog(content_box) normalized [x0, y0, x1, y1] in [0,1]",
            "n_skus": len(results),
            "n_hits": n_hit,
            "n_errors": n_err,
            "hit_rate_pct": round(100.0 * n_hit / max(1, len(results)), 2),
            "mt_spec_coverage": f"{mt_hit}/{mt_tot}",
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "spec_boxes": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.out.with_suffix(".json.tmp")
    tmp_out.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp_out, args.out)
    done_p.write_text(f"OK n_skus={len(results)} n_hits={n_hit} elapsed={time.time()-t0:.1f}s\n", encoding="utf-8")
    if partial_p.exists() and args.limit == 0:
        partial_p.unlink()
    print(f"[SpecOCR CPU] DONE -> {args.out} ({args.out.stat().st_size/1024/1024:.2f} MB) | MT={mt_hit}/{mt_tot}", flush=True)


if __name__ == "__main__":
    main()
