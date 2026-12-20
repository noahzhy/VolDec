"""Evaluate 1,000-SKU Zero-Shot Baselines (Cat2Real Resize/Letterbox, DINOv2-S/14),
Mutual k-NN auto twin-cluster mining on 1,000 SKUs, AND Unseen-40-Cluster zero-shot baseline.
"""

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from transformers import AutoModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_baselines import encode_images, evaluate_mutual_knn_mining, load_mvp_manifests
from voldec.eval.metrics import compute_retrieval_metrics, print_metrics_summary, save_metrics


def get_unseen_40_clusters(skus: list):
    vol_cls = sorted({s["cluster_id"] for s in skus if s["slice"] == "volume"})
    flav_cls = sorted({s["cluster_id"] for s in skus if s["slice"] == "flavor"})
    # Hold out every 4th cluster (~20 vol + ~20 flav = ~40 unseen clusters) for balanced brand diversity
    u_vol = [c for i, c in enumerate(vol_cls) if i % 4 == 3][:20]
    u_flav = [c for i, c in enumerate(flav_cls) if i % 4 == 3][:20]
    return set(u_vol + u_flav), sorted(u_vol), sorted(u_flav)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/datadrive/haoyu/VolDec"))
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data_dir = args.root / "data" / "mvp1000"
    out_dir = args.root / "results" / "1k" / "metrics"
    stress_dir = out_dir / "stress"
    out_dir.mkdir(parents=True, exist_ok=True)
    stress_dir.mkdir(parents=True, exist_ok=True)

    skus, val_crops, sku_meta = load_mvp_manifests(data_dir)
    g_ids = [s["sku_id"] for s in skus]
    g_paths = [s["primary_catalog_path"] for s in skus]
    q_ids = [r["product_id"] for r in val_crops]
    q_paths = [r["local_path"] for r in val_crops]
    print(f"Loaded MVP-1000: {len(g_ids)} gallery SKUs, {len(q_ids)} val queries")

    unseen_set, u_vol, u_flav = get_unseen_40_clusters(skus)
    unseen_idx = [i for i, r in enumerate(val_crops) if sku_meta[r["product_id"]]["cluster_id"] in unseen_set]
    uq_ids = [q_ids[i] for i in unseen_idx]
    print(f"Unseen-40-Cluster split: {len(u_vol)} vol + {len(u_flav)} flav clusters -> {len(uq_ids)} val queries")
    with open(data_dir / "unseen_40_clusters.json", "w") as f:
        json.dump({"unseen_clusters": sorted(unseen_set), "unseen_vol": u_vol, "unseen_flav": u_flav, "n_val_queries": len(uq_ids)}, f, indent=2)

    bb_path = str(args.root / "models" / "Cat2Real-DINOv3-384")
    cat2real = AutoModel.from_pretrained(bb_path, local_files_only=True).to(device).eval()

    # 1. Cat2Real Resize
    g_b1 = encode_images(cat2real, g_paths, device, size=384, mode="resize", batch_size=32, model_kind="hf_dinov3")
    q_b1 = encode_images(cat2real, q_paths, device, size=384, mode="resize", batch_size=32, model_kind="hf_dinov3")
    sim_b1 = q_b1 @ g_b1.T
    m_b1 = compute_retrieval_metrics(sim_b1, q_ids, g_ids, sku_meta)
    print_metrics_summary("B1-1K: Zero-Shot Cat2Real-DINOv3-384 (Resize)", m_b1)
    save_metrics(m_b1, out_dir / "b1_1k_cat2real_resize.json")

    m_u1 = compute_retrieval_metrics(sim_b1[unseen_idx], uq_ids, g_ids, sku_meta)
    print_metrics_summary("Unseen-40-Cluster B1 Resize", m_u1)
    save_metrics(m_u1, stress_dir / "unseen1k_b1_resize.json")

    # Mutual k-NN mining stats on 1,000 SKUs
    mining = evaluate_mutual_knn_mining(g_b1, skus, k=3)
    print("Mutual k-NN 1K mining stats:", json.dumps(mining, indent=2))
    with open(data_dir / "mutual_knn_mining_stats.json", "w") as f:
        json.dump(mining, f, indent=2)

    # 2. Cat2Real Letterbox
    g_lb = encode_images(cat2real, g_paths, device, size=384, mode="letterbox", tight_white=True, batch_size=32, model_kind="hf_dinov3")
    q_lb = encode_images(cat2real, q_paths, device, size=384, mode="letterbox", tight_white=False, batch_size=32, model_kind="hf_dinov3")
    sim_lb = q_lb @ g_lb.T
    m_lb = compute_retrieval_metrics(sim_lb, q_ids, g_ids, sku_meta)
    print_metrics_summary("B1-LB-1K: Zero-Shot Cat2Real-DINOv3-384 (Letterbox)", m_lb)
    save_metrics(m_lb, out_dir / "b1_1k_cat2real_letterbox.json")

    m_ulb = compute_retrieval_metrics(sim_lb[unseen_idx], uq_ids, g_ids, sku_meta)
    print_metrics_summary("Unseen-40-Cluster B1 Letterbox", m_ulb)
    save_metrics(m_ulb, stress_dir / "unseen1k_b1_letterbox.json")

    del cat2real
    torch.cuda.empty_cache()

    # 3. DINOv2-ViT-S/14 (local dino.pth)
    import timm
    d2 = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=False, num_classes=0, img_size=224)
    sd = torch.load("/datadrive/haoyu/tranSynthPOSM/weights/dino.pth", map_location="cpu", weights_only=True)
    if "pos_embed" in sd and sd["pos_embed"].shape != d2.pos_embed.shape:
        from timm.layers import resample_abs_pos_embed
        sd["pos_embed"] = resample_abs_pos_embed(sd["pos_embed"], new_size=(16, 16), num_prefix_tokens=1)
    d2.load_state_dict(sd, strict=False)
    d2 = d2.to(device).eval()
    g_b2 = encode_images(d2, g_paths, device, size=224, mode="resize", batch_size=64, model_kind="timm")
    q_b2 = encode_images(d2, q_paths, device, size=224, mode="resize", batch_size=64, model_kind="timm")
    m_b2 = compute_retrieval_metrics(q_b2 @ g_b2.T, q_ids, g_ids, sku_meta)
    print_metrics_summary("B2-1K: Zero-Shot DINOv2-ViT-S/14 (Resize 224)", m_b2)
    save_metrics(m_b2, out_dir / "b2_1k_dinov2_zeroshot.json")


if __name__ == "__main__":
    main()
