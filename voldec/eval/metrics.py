"""Unified evaluation metrics for VolDec MVP retrieval benchmark.

Always reports:
- Overall (100 SKUs), Easy (50), Volume-Confused (25), Flavor-Confused (25)
- Volume Twin-Only Accuracy & Flavor Twin-Only Accuracy
- Type-AR vs Type-MicroText sub-slices (inside Volume-25)
- R@1, R@5, mAP, TSR (Twin Substitution Rate), CFPR (Cross-Family FP Rate)
"""

import json
from pathlib import Path
import numpy as np


def compute_retrieval_metrics(
    sim_matrix: np.ndarray,
    query_sku_ids: list,
    gallery_sku_ids: list,
    sku_meta: dict,
):
    """Args:
        sim_matrix: (N_q, N_g) float32 similarity matrix (higher = more similar)
        query_sku_ids: list[str] len N_q
        gallery_sku_ids: list[str] len N_g (1 entry per SKU, or multiple entries/SKU)
        sku_meta: dict[sku_id -> {'slice': str, 'cluster_id': str, 'routing_type': str}]
    """
    sim = np.asarray(sim_matrix, dtype=np.float32)
    N_q, N_g = sim.shape
    assert N_q == len(query_sku_ids) and N_g == len(gallery_sku_ids)

    g_skus = np.array(gallery_sku_ids)
    g_clusters = np.array([sku_meta[s]["cluster_id"] for s in gallery_sku_ids])

    order = np.argsort(-sim, axis=1)

    records = []
    for i in range(N_q):
        q_sku = query_sku_ids[i]
        meta = sku_meta[q_sku]
        q_cluster = meta["cluster_id"]
        q_slice = meta["slice"]
        q_route = meta.get("routing_type", "easy")

        ranked_idx = order[i]
        ranked_skus = g_skus[ranked_idx]
        ranked_clusters = g_clusters[ranked_idx]

        top1_sku = ranked_skus[0]
        top1_cluster = ranked_clusters[0]
        top5_skus = ranked_skus[:5]

        r1 = int(top1_sku == q_sku)
        r5 = int(q_sku in top5_skus)

        # Average precision (for 1 or multiple gallery items of q_sku)
        rel = (ranked_skus == q_sku).astype(np.float32)
        if rel.sum() > 0:
            cumsum = np.cumsum(rel)
            ranks = np.arange(1, N_g + 1, dtype=np.float32)
            ap = float((cumsum * rel / ranks).sum() / rel.sum())
        else:
            ap = 0.0

        is_wrong = 1 - r1
        tsr = int(is_wrong and (top1_cluster == q_cluster))
        cfpr = int(is_wrong and (top1_cluster != q_cluster))

        # Twin-only accuracy (restrict candidates to true twin cluster)
        twin_mask = g_clusters == q_cluster
        twin_indices = np.where(twin_mask)[0]
        twin_only_r1 = None
        if len(twin_indices) >= 2:
            best_in_twin = twin_indices[np.argmax(sim[i, twin_indices])]
            twin_only_r1 = int(g_skus[best_in_twin] == q_sku)

        # Score margin between Top-1 and Top-2 distinct SKUs
        s_top1 = float(sim[i, ranked_idx[0]])
        s_top2 = float(sim[i, ranked_idx[1]]) if N_g > 1 else 0.0

        records.append(
            {
                "slice": q_slice,
                "routing_type": q_route,
                "r1": r1,
                "r5": r5,
                "ap": ap,
                "tsr": tsr,
                "cfpr": cfpr,
                "twin_only_r1": twin_only_r1,
                "margin12": s_top1 - s_top2,
                "cluster_hit_r5": int(q_cluster in ranked_clusters[:5]),
                "cluster_hit_r1": int(top1_cluster == q_cluster),
            }
        )

    def summarize(subset):
        if not subset:
            return {"n": 0}
        tw = [r["twin_only_r1"] for r in subset if r["twin_only_r1"] is not None]
        return {
            "n": len(subset),
            "R@1": round(100.0 * float(np.mean([r["r1"] for r in subset])), 2),
            "R@5": round(100.0 * float(np.mean([r["r5"] for r in subset])), 2),
            "mAP": round(100.0 * float(np.mean([r["ap"] for r in subset])), 2),
            "Cluster@1": round(100.0 * float(np.mean([r["cluster_hit_r1"] for r in subset])), 2),
            "Cluster@5": round(100.0 * float(np.mean([r["cluster_hit_r5"] for r in subset])), 2),
            "TSR": round(100.0 * float(np.mean([r["tsr"] for r in subset])), 2),
            "CFPR": round(100.0 * float(np.mean([r["cfpr"] for r in subset])), 2),
            "TwinOnly_R@1": round(100.0 * float(np.mean(tw)), 2) if tw else None,
            "avg_margin12": round(float(np.mean([r["margin12"] for r in subset])), 4),
        }

    out = {
        "overall": summarize(records),
        "easy": summarize([r for r in records if r["slice"] == "easy"]),
        "volume": summarize([r for r in records if r["slice"] == "volume"]),
        "flavor": summarize([r for r in records if r["slice"] == "flavor"]),
        "volume_type_ar": summarize(
            [r for r in records if r["slice"] == "volume" and r["routing_type"] == "type_ar"]
        ),
        "volume_type_microtext": summarize(
            [r for r in records if r["slice"] == "volume" and r["routing_type"] == "type_microtext"]
        ),
    }
    return out


def save_metrics(metrics: dict, path: str | Path, extra: dict | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(metrics)
    if extra:
        payload["meta"] = extra
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return path


def print_metrics_summary(name: str, metrics: dict):
    print(f"\n=== {name} ===")
    for k in ["overall", "easy", "volume", "flavor", "volume_type_ar", "volume_type_microtext"]:
        m = metrics.get(k, {})
        if not m or m.get("n", 0) == 0:
            continue
        tw = f" | TwinR@1={m['TwinOnly_R@1']:.2f}%" if m.get("TwinOnly_R@1") is not None else ""
        print(
            f"  {k:22s} (n={m['n']:4d}): R@1={m['R@1']:6.2f}% | R@5={m['R@5']:6.2f}% | "
            f"mAP={m['mAP']:6.2f}% | TSR={m['TSR']:5.2f}% | CFPR={m['CFPR']:5.2f}%{tw}"
        )
