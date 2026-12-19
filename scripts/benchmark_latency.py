"""Reviewer Defense #3: End-to-End Stage-1 (Faiss HNSW) + Stage-2 Gated Reranker Latency Benchmark.

Benchmarks both:
  - Actual 100-SKU MVP gallery
  - Simulated 10,000-SKU full industrial gallery (same embedding dims: 256-d series, 256-d vol, 144x128-d detail)
Verifies Stage-2 Top-50 reranking latency is well under 5 ms (P99).
"""

import argparse
import json
from pathlib import Path
import time

import faiss
import numpy as np


def benchmark_gallery(n_gallery: int, n_queries: int = 500, top_k: int = 50, n_patches: int = 144, d_det: int = 128, seed: int = 42):
    rng = np.random.default_rng(seed)
    g_ser = rng.standard_normal((n_gallery, 256)).astype(np.float32)
    g_ser /= np.linalg.norm(g_ser, axis=1, keepdims=True)
    g_vol = rng.standard_normal((n_gallery, 256)).astype(np.float32)
    g_vol /= np.linalg.norm(g_vol, axis=1, keepdims=True)
    g_det = rng.standard_normal((n_gallery, n_patches, d_det)).astype(np.float32)
    g_det /= np.linalg.norm(g_det, axis=2, keepdims=True)

    q_ser = rng.standard_normal((n_queries, 256)).astype(np.float32)
    q_ser /= np.linalg.norm(q_ser, axis=1, keepdims=True)
    q_vol = rng.standard_normal((n_queries, 256)).astype(np.float32)
    q_vol /= np.linalg.norm(q_vol, axis=1, keepdims=True)
    q_det = rng.standard_normal((n_queries, n_patches, d_det)).astype(np.float32)
    q_det /= np.linalg.norm(q_det, axis=2, keepdims=True)

    if n_gallery <= 1000:
        index = faiss.IndexFlatIP(256)
    else:
        index = faiss.IndexHNSWFlat(256, 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efSearch = 64
    index.add(g_ser)

    k = min(top_k, n_gallery)
    s1_times, s2_times, total_times = [], [], []
    # Warmup
    for i in range(10):
        sims, idxs = index.search(q_ser[i : i + 1], k)
        cand = idxs[0]
        _ = g_vol[cand] @ q_vol[i]

    for i in range(n_queries):
        t0 = time.perf_counter()
        sims, idxs = index.search(q_ser[i : i + 1], k)
        t1 = time.perf_counter()
        cand = idxs[0]
        ss = sims[0]
        margin = float(ss[0] - ss[min(1, k - 1)])
        eta = 1.0 / (1.0 + np.exp(-((0.12 - margin) / 0.04)))
        if eta > 0.05:
            sv = g_vol[cand] @ q_vol[i]
            # Vectorized ColBERT MaxSim on Top-K candidates only (CPU numpy)
            # (k, P, D) @ (D, P) -> (k, P, P) -> max last -> mean
            # Using float32 BLAS gemm for speed
            prod = np.einsum("kpd,qd->kpq", g_det[cand], q_det[i], optimize=True)
            sd = prod.max(axis=1).mean(axis=1)
            _ = ss + eta * (0.6 * sv + 0.6 * sd)
        t2 = time.perf_counter()
        s1_times.append((t1 - t0) * 1000.0)
        s2_times.append((t2 - t1) * 1000.0)
        total_times.append((t2 - t0) * 1000.0)

    def stats(arr):
        a = np.array(arr)
        return {
            "p50_ms": round(float(np.percentile(a, 50)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3),
            "p99_ms": round(float(np.percentile(a, 99)), 3),
            "mean_ms": round(float(np.mean(a)), 3),
        }

    return {
        "n_gallery": n_gallery,
        "top_k": k,
        "stage1_faiss": stats(s1_times),
        "stage2_gated_rerank_cpu": stats(s2_times),
        "total_cpu": stats(total_times),
    }


def benchmark_gpu_stage2(n_gallery: int = 10000, n_queries: int = 500, top_k: int = 50, n_patches: int = 144, d_det: int = 128):
    import torch
    if not torch.cuda.is_available():
        return None
    device = torch.device("cuda:0")
    g_vol = torch.randn(n_gallery, 256, device=device, dtype=torch.float16)
    g_vol = torch.nn.functional.normalize(g_vol, dim=-1)
    g_det = torch.randn(n_gallery, n_patches, d_det, device=device, dtype=torch.float16)
    g_det = torch.nn.functional.normalize(g_det, dim=-1)
    q_vol = torch.nn.functional.normalize(torch.randn(n_queries, 256, device=device, dtype=torch.float16), dim=-1)
    q_det = torch.nn.functional.normalize(torch.randn(n_queries, n_patches, d_det, device=device, dtype=torch.float16), dim=-1)
    rng = np.random.default_rng(42)
    cands = [torch.tensor(rng.choice(n_gallery, size=top_k, replace=False), device=device) for _ in range(n_queries)]

    # Warmup
    for i in range(20):
        idx = cands[i]
        _ = g_vol[idx] @ q_vol[i]
        _ = torch.matmul(g_det[idx], q_det[i].T).max(dim=1).values.mean(dim=1)
    torch.cuda.synchronize()

    s2_times = []
    for i in range(n_queries):
        idx = cands[i]
        t0 = time.perf_counter()
        sv = g_vol[idx] @ q_vol[i]
        sd = torch.matmul(g_det[idx], q_det[i].T).max(dim=1).values.mean(dim=1)
        _ = 0.6 * sv + 0.6 * sd
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        s2_times.append((t1 - t0) * 1000.0)
    a = np.array(s2_times)
    return {
        "n_gallery": n_gallery,
        "top_k": top_k,
        "p50_ms": round(float(np.percentile(a, 50)), 3),
        "p95_ms": round(float(np.percentile(a, 95)), 3),
        "p99_ms": round(float(np.percentile(a, 99)), 3),
        "mean_ms": round(float(np.mean(a)), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/datadrive/haoyu/VolDec"))
    args = ap.parse_args()

    res = {
        "mvp_100_cpu": benchmark_gallery(100, n_queries=500, top_k=20),
        "full_10k_cpu_fp32": benchmark_gallery(10000, n_queries=200, top_k=50),
        "full_10k_gpu_fp16": benchmark_gpu_stage2(10000, n_queries=500, top_k=50),
    }
    out = args.root / "results" / "metrics" / "latency_benchmark.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
