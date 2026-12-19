"""Compute exact Zero-Shot Cat2Real-DINOv3-384 (Resize & Letterbox) baseline on the
exact same 8 held-out UNSEEN twin clusters used by run_coldstart_stress.py --unseen-split.
"""

import csv
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_baselines import encode_images, load_mvp_manifests
from voldec.eval.metrics import compute_retrieval_metrics, print_metrics_summary, save_metrics
from transformers import AutoModel


def main():
    root = Path("/datadrive/haoyu/VolDec")
    data_dir = root / "data" / "mvp100"
    out_dir = root / "results" / "metrics" / "stress"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

    skus, val_crops, sku_meta = load_mvp_manifests(data_dir)
    vol_cls = sorted({s["cluster_id"] for s in skus if s["slice"] == "volume"})
    flav_cls = sorted({s["cluster_id"] for s in skus if s["slice"] == "flavor"})
    unseen_clusters = set(vol_cls[4:] + flav_cls[4:])
    print("Unseen held-out clusters:", sorted(unseen_clusters))

    eval_va = [r for r in val_crops if sku_meta[r["product_id"]]["cluster_id"] in unseen_clusters]
    g_ids = [s["sku_id"] for s in skus]
    g_paths = [s["primary_catalog_path"] for s in skus]
    q_ids = [r["product_id"] for r in eval_va]
    q_paths = [r["local_path"] for r in eval_va]
    print(f"Gallery: {len(g_ids)} SKUs | Unseen Eval Queries: {len(q_ids)}")

    model = AutoModel.from_pretrained(str(root / "models" / "Cat2Real-DINOv3-384"), local_files_only=True).to(device).eval()

    for tag, mode, tw in [("unseen_b1_resize", "resize", False), ("unseen_b1_letterbox", "letterbox", True)]:
        g_e = encode_images(model, g_paths, device, size=384, mode=mode, tight_white=tw, batch_size=32, model_kind="hf_dinov3")
        q_e = encode_images(model, q_paths, device, size=384, mode=mode, tight_white=False, batch_size=32, model_kind="hf_dinov3")
        m = compute_retrieval_metrics(q_e @ g_e.T, q_ids, g_ids, sku_meta)
        print_metrics_summary(tag, m)
        save_metrics(m, out_dir / f"{tag}.json", extra={"unseen_clusters": sorted(unseen_clusters), "mode": mode})


if __name__ == "__main__":
    main()
