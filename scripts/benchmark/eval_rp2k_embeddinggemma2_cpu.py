"""Resumable Zero-Shot Evaluation of google/embeddinggemma-2 on RP2K Twin-Benchmark.

Runs cleanly inside isolated `.venv_eg2` (`transformers>=5.18`, `sentence-transformers>=6.1`).
Design:
  - Omits unused 300M audio encoder (`config_kwargs={"audio_config": None}`) -> ~438.8M active.
  - Pure RGB PIL images with NO text prefix (per official README: prefixes apply to text only).
  - `tight_white=False` (raw RP2K real-shelf crops; Gemma4ImageProcessor preserves aspect ratio).
  - Strictly bfloat16 or float32 (NEVER float16, per official numerical precision warning).
  - Resumable chunked encoding with atomic `.tmp` -> `os.replace` checkpoints.
  - Evaluates all 7 official RP2K views + MRL truncations (768d, 512d, 256d, 128d) with
    exact apples-to-apples metric logic matching `scripts/benchmark/eval_rp2k_twin_bench.py`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]


def _l2_norm(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, eps)


def compute_topk_cpu(q_emb: np.ndarray, g_emb: np.ndarray, top_k: int = 50) -> np.ndarray:
    """Return ordered Top-K gallery indices (N_q, K) via exact float32 cosine similarity."""
    k = min(top_k, g_emb.shape[0])
    sims = q_emb.astype(np.float32) @ g_emb.astype(np.float32).T
    if k == g_emb.shape[0]:
        return np.argsort(-sims, axis=1).astype(np.int32)
    part = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
    part_sc = np.take_along_axis(sims, part, axis=1)
    ord_local = np.argsort(-part_sc, axis=1)
    return np.take_along_axis(part, ord_local, axis=1).astype(np.int32)


def compute_intra_cluster_hits(
    q_emb: np.ndarray,
    g_emb: np.ndarray,
    q_ids: list[str],
    g_ids: list[str],
    sku_meta: dict,
) -> np.ndarray:
    g_row_by_sku = {s: i for i, s in enumerate(g_ids)}
    cl_members: dict[str, list[int]] = {}
    for s, gi in g_row_by_sku.items():
        cid = sku_meta[s]["cluster_id"]
        if sku_meta[s]["cluster_type"] != "Easy":
            cl_members.setdefault(cid, []).append(gi)

    out = np.full(len(q_ids), np.nan, dtype=np.float32)
    qf = q_emb.astype(np.float32)
    gf = g_emb.astype(np.float32)
    for i, s in enumerate(q_ids):
        m = sku_meta[s]
        if m["cluster_type"] == "Easy":
            continue
        rows = cl_members.get(m["cluster_id"], [])
        if len(rows) < 2:
            continue
        sims = gf[rows] @ qf[i]
        pred_s = g_ids[rows[int(np.argmax(sims))]]
        out[i] = 1.0 if pred_s == s else 0.0
    return out


def summarize_ranking(
    top_idx_ordered: np.ndarray,
    q_ids: list[str],
    g_ids: list[str],
    sku_meta: dict,
    intra_hits: np.ndarray | None = None,
) -> dict:
    g_sku_map = {s: i for i, s in enumerate(g_ids)}
    g_cl_map = {c: i for i, c in enumerate(sorted({sku_meta[s]["cluster_id"] for s in g_ids}))}
    g_sku_arr = np.array([g_sku_map[s] for s in g_ids], dtype=np.int32)
    g_cl_arr = np.array([g_cl_map[sku_meta[s]["cluster_id"]] for s in g_ids], dtype=np.int32)

    q_sku_arr = np.array([g_sku_map[s] for s in q_ids], dtype=np.int32)
    q_cl_arr = np.array([g_cl_map[sku_meta[s]["cluster_id"]] for s in q_ids], dtype=np.int32)
    q_ctype = np.array([sku_meta[s]["cluster_type"] for s in q_ids])
    q_vsub = np.array([sku_meta[s]["vol_subtype"] for s in q_ids])

    pred_skus = g_sku_arr[top_idx_ordered]
    pred_top1_cl = g_cl_arr[top_idx_ordered[:, 0]]

    hit1 = (pred_skus[:, 0] == q_sku_arr).astype(np.float32)
    k5 = min(5, pred_skus.shape[1])
    hit5 = (pred_skus[:, :k5] == q_sku_arr[:, None]).any(axis=1).astype(np.float32)
    tsr = ((pred_skus[:, 0] != q_sku_arr) & (pred_top1_cl == q_cl_arr)).astype(np.float32)

    matches = (pred_skus == q_sku_arr[:, None])
    has_match = matches.any(axis=1)
    first_rank = np.argmax(matches, axis=1) + 1
    ap = np.where(has_match, 1.0 / first_rank, 0.0).astype(np.float32)

    sku_accs = [float(hit1[q_sku_arr == sq].mean()) for sq in np.unique(q_sku_arr)]
    macro_r1 = float(np.mean(sku_accs) * 100.0) if sku_accs else 0.0

    def _pack(mask: np.ndarray) -> dict:
        n = int(mask.sum())
        if n == 0:
            return {"n": 0, "R@1": 0.0, "R@5": 0.0, "gap_r5_r1": 0.0, "mAP@50": 0.0, "TSR": 0.0}
        r1 = float(hit1[mask].mean() * 100.0)
        r5 = float(hit5[mask].mean() * 100.0)
        d = {
            "n": n,
            "R@1": round(r1, 2),
            "R@5": round(r5, 2),
            "gap_r5_r1": round(r5 - r1, 2),
            "mAP@50": round(float(ap[mask].mean() * 100.0), 2),
            "TSR": round(float(tsr[mask].mean() * 100.0), 2),
        }
        if intra_hits is not None:
            valid = mask & (~np.isnan(intra_hits))
            if valid.any():
                d["intra_cluster_R@1"] = round(float(intra_hits[valid].mean() * 100.0), 2)
                d["intra_cluster_n"] = int(valid.sum())
        return d

    am = np.ones(len(q_ids), dtype=bool)
    return {
        "overall": {**_pack(am), "macro_R@1": round(macro_r1, 2)},
        "volume": _pack(q_ctype == "Volume-Confused"),
        "flavor": _pack(q_ctype == "Flavor-Confused"),
        "easy": _pack(q_ctype == "Easy"),
        "type_ar": _pack(q_vsub == "type_ar"),
        "type_scale": _pack(q_vsub == "type_scale"),
        "type_microtext": _pack(q_vsub == "type_microtext"),
    }


def _load_pil_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def _load_batch_images(data_dir: Path, recs: list[dict], io_workers: int = 4) -> list[Image.Image]:
    paths = [data_dir / r["rel_path"] for r in recs]
    if io_workers <= 1 or len(paths) < 16:
        return [_load_pil_rgb(p) for p in paths]
    with concurrent.futures.ThreadPoolExecutor(max_workers=io_workers) as ex:
        return list(ex.map(_load_pil_rgb, paths))


def _save_cache(path: Path, g_emb: np.ndarray, q_emb: np.ndarray, q_done: int, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        g_emb=g_emb,
        q_emb=q_emb,
        q_done=np.array([q_done], dtype=np.int64),
        meta_json=np.array([json.dumps(meta)], dtype=object),
    )
    os.replace(tmp, path)


def _evaluate_all_dims(
    g_raw: np.ndarray,
    q_raw: np.ndarray,
    eval_views: list[tuple[str, list[int], list[str]]],
    all_q_ids: list[str],
    g_ids: list[str],
    sku_meta: dict,
    dims: tuple[int, ...] = (768, 512, 256, 128),
) -> dict:
    g_sku_to_row = {s: i for i, s in enumerate(g_ids)}
    out: dict = {}
    for d in dims:
        gd = _l2_norm(g_raw[:, :d])
        qd = _l2_norm(q_raw[:, :d])
        intra_all = compute_intra_cluster_hits(qd, gd, all_q_ids, g_ids, sku_meta)
        dim_res: dict = {}
        for vn, qi_list, g_skus in eval_views:
            qi = np.asarray(qi_list, dtype=np.int64)
            gr = np.asarray([g_sku_to_row[s] for s in g_skus], dtype=np.int64)
            qids_v = [all_q_ids[i] for i in qi_list]
            ti = compute_topk_cpu(qd[qi], gd[gr], top_k=50)
            dim_res[vn] = summarize_ranking(ti, qids_v, g_skus, sku_meta, intra_hits=intra_all[qi])
        out[f"{d}d"] = dim_res
        ov = dim_res["overall_full_gal"]["overall"]
        un_f = dim_res["unseen_twin_full_gal"]["overall"]["R@1"]
        un_s = dim_res["unseen_twin_split_gal"]["overall"]["R@1"]
        sd = dim_res["severe_degradation"]["overall"]["R@1"]
        sd_v = dim_res["severe_degradation"]["volume"]["R@1"]
        sd_f = dim_res["severe_degradation"]["flavor"]["R@1"]
        print(
            f"  [RP2K EG2 {d}d] Ov={ov['R@1']:.2f}% (R@5={ov['R@5']:.2f}% mAP={ov['mAP@50']:.2f}%) | "
            f"UnseenTwin(full/sp)={un_f:.2f}%/{un_s:.2f}% | "
            f"SevereDeg={sd:.2f}% (Vol={sd_v:.2f}% Flv={sd_f:.2f}%)",
            flush=True,
        )
    return out


def _load_reference_comparison(rp2k_ref_json: Path, eg2_768: dict) -> dict:
    refs: dict = {}
    if rp2k_ref_json.exists():
        ref_d = json.loads(rp2k_ref_json.read_text(encoding="utf-8")).get("models", {})
        for k in ("dinov3_l16_384_lb128_cls", "siglip2_l384_lb128", "cat2real_dinov3_lb_w255", "omnisku_stage1_lb128", "hybrid_devcalib"):
            if k in ref_d:
                v = ref_d[k]
                refs[k] = {
                    "overall_full_gal": v["overall_full_gal"]["overall"]["R@1"],
                    "unseen_twin_full_gal": v["unseen_twin_full_gal"]["overall"]["R@1"],
                    "unseen_twin_split_gal": v["unseen_twin_split_gal"]["overall"]["R@1"],
                    "severe_degradation": v["severe_degradation"]["overall"]["R@1"],
                }
    # Pre-recorded from results/DINOV3_STAGE1_BENCHMARK_REPORT.md
    refs["omnisku_s1_dinov3_l16_384_ref"] = {
        "overall_full_gal": 73.50,
        "unseen_twin_full_gal": 71.12,
        "unseen_twin_split_gal": 75.99,
        "severe_degradation": 71.50,
    }
    refs["embeddinggemma2_768d"] = {
        "overall_full_gal": eg2_768["overall_full_gal"]["overall"]["R@1"],
        "unseen_twin_full_gal": eg2_768["unseen_twin_full_gal"]["overall"]["R@1"],
        "unseen_twin_split_gal": eg2_768["unseen_twin_split_gal"]["overall"]["R@1"],
        "severe_degradation": eg2_768["severe_degradation"]["overall"]["R@1"],
    }
    return refs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, default=ROOT / "models" / "embeddinggemma-2")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "rp2k_cache" / "datasets" / "khyeh0719" / "rp2k-dataset" / "versions" / "2")
    ap.add_argument("--splits-json", type=Path, default=ROOT / "data" / "public_twin" / "rp2k_splits.json")
    ap.add_argument("--out-json", type=Path, default=ROOT / "results" / "public_twin" / "rp2k_embeddinggemma2_results.json")
    ap.add_argument("--cache-npz", type=Path, default=ROOT / "results" / "public_twin" / "rp2k_embeddinggemma2_embs_fp16.npz")
    ap.add_argument("--rp2k-ref-json", type=Path, default=ROOT / "results" / "public_twin" / "rp2k_eval_results.json")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    ap.add_argument("--max-soft-tokens", type=int, default=140)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--io-workers", type=int, default=4)
    ap.add_argument("--checkpoint-every", type=int, default=2000)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    if args.device == "cpu":
        torch.set_num_threads(args.threads)

    bench = json.loads(args.splits_json.read_text(encoding="utf-8"))
    sku_meta = bench["sku_meta"]
    gallery = bench["gallery"]
    queries = bench["queries"]
    splits = bench["splits"]
    g_ids = [g["sku_id"] for g in gallery]
    all_q_ids = [q["sku_id"] for q in queries]
    n_g, n_q = len(gallery), len(queries)

    eval_views = [
        ("overall_full_gal", splits["overall"]["query_indices"], splits["overall"]["gallery_skus"]),
        ("twin_only_full_gal", splits["twin_only"]["query_indices"], splits["overall"]["gallery_skus"]),
        ("twin_only_split_gal", splits["twin_only"]["query_indices"], splits["twin_only"]["gallery_skus"]),
        ("unseen_twin_full_gal", splits["unseen_twin"]["query_indices"], splits["overall"]["gallery_skus"]),
        ("unseen_twin_split_gal", splits["unseen_twin"]["query_indices"], splits["unseen_twin"]["gallery_skus"]),
        ("one_shot_coldstart", splits["one_shot_coldstart"]["query_indices"], splits["one_shot_coldstart"]["gallery_skus"]),
        ("severe_degradation", splits["severe_degradation"]["query_indices"], splits["severe_degradation"]["gallery_skus"]),
    ]

    cache_meta = {
        "model_dir": str(args.model_dir),
        "dtype": args.dtype,
        "max_soft_tokens": args.max_soft_tokens,
        "n_gallery": n_g,
        "n_queries": n_q,
    }

    g_done = False
    q_done = 0
    g_emb = np.zeros((n_g, 768), dtype=np.float16)
    q_emb = np.zeros((n_q, 768), dtype=np.float16)
    if args.cache_npz.exists():
        ck = np.load(args.cache_npz, allow_pickle=True)
        ck_meta = json.loads(str(ck["meta_json"][0]))
        if (
            ck_meta.get("max_soft_tokens") == args.max_soft_tokens
            and ck_meta.get("dtype") == args.dtype
            and ck_meta.get("n_gallery") == n_g
            and ck_meta.get("n_queries") == n_q
        ):
            g_emb = ck["g_emb"]
            q_emb = ck["q_emb"]
            q_done = int(ck["q_done"][0])
            g_done = True
            print(f"[EG2 RP2K] Resumed cache {args.cache_npz}: gallery done ({n_g}), queries {q_done:,}/{n_q:,}", flush=True)
        else:
            print(f"[EG2 RP2K] Cache meta mismatch ({ck_meta} vs {cache_meta}), starting fresh.", flush=True)

    if not args.eval_only and (not g_done or q_done < n_q):
        dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
        print(
            f"[EG2 RP2K] Loading {args.model_dir} | device={args.device} dtype={args.dtype} "
            f"max_soft_tokens={args.max_soft_tokens} bs={args.batch_size} threads={args.threads}",
            flush=True,
        )
        model = SentenceTransformer(
            str(args.model_dir),
            device=args.device,
            config_kwargs={"audio_config": None},
            model_kwargs={"dtype": dtype},
            processor_kwargs={"max_soft_tokens": args.max_soft_tokens},
        )
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[EG2 RP2K] Loaded active params={n_params/1e6:.1f}M (audio encoder omitted)", flush=True)

        if not g_done:
            t_g = time.time()
            g_imgs = _load_batch_images(args.data_dir, gallery, io_workers=args.io_workers)
            ge = model.encode(g_imgs, batch_size=args.batch_size, normalize_embeddings=True, show_progress_bar=False)
            assert np.isfinite(ge).all(), "Non-finite gallery embeddings!"
            g_emb = ge.astype(np.float16)
            g_done = True
            _save_cache(args.cache_npz, g_emb, q_emb, 0, cache_meta)
            dt = time.time() - t_g
            print(f"[EG2 RP2K] Gallery {n_g:,} encoded in {dt:.1f}s ({n_g/max(dt,1e-3):.2f} img/s)", flush=True)

        t_q = time.time()
        q_start_offset = q_done
        while q_done < n_q:
            q_end = min(n_q, q_done + args.checkpoint_every)
            chunk_recs = queries[q_done:q_end]
            imgs = _load_batch_images(args.data_dir, chunk_recs, io_workers=args.io_workers)
            qe = model.encode(imgs, batch_size=args.batch_size, normalize_embeddings=True, show_progress_bar=False)
            assert np.isfinite(qe).all(), f"Non-finite query embeddings at [{q_done}:{q_end}]!"
            q_emb[q_done:q_end] = qe.astype(np.float16)
            q_done = q_end
            _save_cache(args.cache_npz, g_emb, q_emb, q_done, cache_meta)
            elapsed = time.time() - t_q
            done_now = q_done - q_start_offset
            ips = done_now / max(elapsed, 1e-3)
            eta_h = (n_q - q_done) / max(ips, 1e-6) / 3600.0
            print(
                f"  [EG2 RP2K] queries {q_done:6,}/{n_q:,} ({100.0*q_done/n_q:5.1f}%) | "
                f"{ips:.2f} img/s | elapsed={elapsed/60:.1f}m | eta={eta_h:.2f}h",
                flush=True,
            )
        del model

    print("\n=== [EG2 RP2K] Evaluating all 7 views x MRL (768/512/256/128d) ===", flush=True)
    mrl_results = _evaluate_all_dims(g_emb, q_emb, eval_views, all_q_ids, g_ids, sku_meta, dims=(768, 512, 256, 128))
    refs = _load_reference_comparison(args.rp2k_ref_json, mrl_results["768d"])

    payload = {
        "meta": {
            **cache_meta,
            "device": args.device,
            "threads": args.threads,
            "batch_size": args.batch_size,
            "audio_encoder_omitted": True,
            "text_prefix_used": False,
            "tight_white_used": False,
            "total_elapsed_sec": round(time.time() - t_all, 1),
        },
        "models": {f"embeddinggemma2_{k}": v for k, v in mrl_results.items()},
        "comparison_summary": refs,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_j = args.out_json.with_suffix(".json.tmp")
    tmp_j.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_j, args.out_json)
    print(f"\n[EG2 RP2K] COMPLETE in {(time.time()-t_all)/60:.1f} min -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
