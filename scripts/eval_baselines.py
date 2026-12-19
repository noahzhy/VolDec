"""Evaluate Zero-Shot Baselines (Cat2Real-DINOv3-384, DINOv2) & Validate Mutual k-NN Twin Mining.

Also supports evaluating frozen Cat2Real-DINOv3-384 with expanded galleries
(Catalog-only vs Catalog+Simulated vs Catalog+POSM-Diffused vs Catalog+Finetuned-Diffused).
"""

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import AutoModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voldec.data.transforms import letterbox_with_meta, tight_crop_catalog
from voldec.eval.metrics import compute_retrieval_metrics, print_metrics_summary, save_metrics


class ImagePathDataset(Dataset):
    def __init__(self, paths, size=384, mode="resize", tight_white=False):
        self.paths = list(paths)
        self.size = size
        self.mode = mode
        self.tight_white = tight_white
        self.norm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        p = self.paths[idx]
        im = Image.open(p).convert("RGB")
        if self.mode == "letterbox":
            im, _, _ = letterbox_with_meta(im, size=self.size, tight_white=self.tight_white)
        else:
            if self.tight_white:
                im = tight_crop_catalog(im)
            im = im.resize((self.size, self.size), Image.BICUBIC)
        return self.norm(im), idx


@torch.inference_mode()
def encode_images(model, paths, device, size=384, mode="resize", batch_size=32, tight_white=False, model_kind="hf_dinov3"):
    ds = ImagePathDataset(paths, size=size, mode=mode, tight_white=tight_white)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    feats = []
    for x, _ in dl:
        x = x.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
            if model_kind == "hf_dinov3":
                out = model(pixel_values=x)
                z = out.pooler_output if getattr(out, "pooler_output", None) is not None else out.last_hidden_state[:, 0]
            else:
                z = model(x)
        z = F.normalize(z.float(), dim=-1)
        feats.append(z.cpu().numpy())
    return np.concatenate(feats, axis=0)


def load_mvp_manifests(data_dir: Path):
    with open(data_dir / "skus.csv", encoding="utf-8") as f:
        skus = list(csv.DictReader(f))
    with open(data_dir / "val_crops.csv", encoding="utf-8") as f:
        val_crops = list(csv.DictReader(f))
    sku_meta = {
        s["sku_id"]: {
            "slice": s["slice"],
            "cluster_id": s["cluster_id"],
            "routing_type": s["routing_type"],
            "sku_name": s["sku_name"],
        }
        for s in skus
    }
    return skus, val_crops, sku_meta


def evaluate_mutual_knn_mining(cat_embs: np.ndarray, skus: list, k: int = 3):
    """Test automated Mutual k-NN twin-cluster discovery on white-bg catalog embeddings."""
    sim = cat_embs @ cat_embs.T
    np.fill_diagonal(sim, -2.0)
    N = len(skus)
    nn_sets = [set(np.argsort(-sim[i])[:k].tolist()) for i in range(N)]

    # Build undirected graph of mutual k-NN edges
    parent = list(range(N))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    edges = 0
    same_cluster_edges = 0
    for i in range(N):
        for j in nn_sets[i]:
            if j > i and i in nn_sets[j]:
                # Require cosine similarity >= 0.45 to avoid linking unrelated easy SKUs
                if sim[i, j] >= 0.45:
                    union(i, j)
                    edges += 1
                    if skus[i]["cluster_id"] == skus[j]["cluster_id"]:
                        same_cluster_edges += 1

    # Recall on true twin pairs
    total_true_pairs = 0
    found_true_pairs = 0
    for i in range(N):
        for j in range(i + 1, N):
            if skus[i]["cluster_id"] == skus[j]["cluster_id"]:
                total_true_pairs += 1
                if find(i) == find(j):
                    found_true_pairs += 1

    return {
        "k": k,
        "sim_thresh": 0.45,
        "mutual_knn_edges": edges,
        "edge_precision": round(100.0 * same_cluster_edges / max(edges, 1), 2),
        "true_twin_pairs_total": total_true_pairs,
        "true_twin_pairs_recovered": found_true_pairs,
        "twin_pair_recall": round(100.0 * found_true_pairs / max(total_true_pairs, 1), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/datadrive/haoyu/VolDec"))
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--backbone", default="/datadrive/haoyu/VolDec/models/Cat2Real-DINOv3-384")
    ap.add_argument("--extra-gallery-dir", type=Path, default=None, help="Optional dir with {sku_id}/*.jpg augmented gallery views")
    ap.add_argument("--extra-gallery-tag", default=None)
    ap.add_argument("--extra-gallery-alpha", type=float, default=0.45, help="Blend weight for augmented prototype vs white-bg catalog")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data_dir = args.root / "data" / "mvp100"
    metrics_dir = args.root / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    skus, val_crops, sku_meta = load_mvp_manifests(data_dir)
    g_ids = [s["sku_id"] for s in skus]
    g_paths = [s["primary_catalog_path"] for s in skus]
    q_ids = [r["product_id"] for r in val_crops]
    q_paths = [r["local_path"] for r in val_crops]
    print(f"Loaded MVP-100: {len(g_ids)} gallery SKUs, {len(q_ids)} val queries")

    if args.extra_gallery_dir is not None:
        # Frozen Cat2Real-DINOv3-384 gallery expansion test
        tag = args.extra_gallery_tag or args.extra_gallery_dir.name
        print(f"Evaluating frozen Cat2Real-DINOv3-384 with extra gallery: {args.extra_gallery_dir} (tag={tag})")
        model = AutoModel.from_pretrained(args.backbone, local_files_only=True).to(device).eval()
        g_cat = encode_images(model, g_paths, device, size=384, mode="resize", batch_size=32, model_kind="hf_dinov3")
        q_emb = encode_images(model, q_paths, device, size=384, mode="resize", batch_size=32, model_kind="hf_dinov3")

        # Prototype average of extra gallery images per SKU
        aug_protos = []
        n_aug_total = 0
        for sid, base_vec in zip(g_ids, g_cat):
            extra_imgs = sorted((args.extra_gallery_dir / sid).glob("*.jpg")) + sorted((args.extra_gallery_dir / sid).glob("*.png"))
            if extra_imgs:
                n_aug_total += len(extra_imgs)
                ev = encode_images(model, [str(p) for p in extra_imgs], device, size=384, mode="resize", batch_size=32, model_kind="hf_dinov3")
                proto = ev.mean(axis=0)
                proto = proto / max(np.linalg.norm(proto), 1e-8)
                blended = (1.0 - args.extra_gallery_alpha) * base_vec + args.extra_gallery_alpha * proto
                blended = blended / max(np.linalg.norm(blended), 1e-8)
                aug_protos.append(blended)
            else:
                aug_protos.append(base_vec)
        g_blend = np.stack(aug_protos, axis=0)
        m_base = compute_retrieval_metrics(q_emb @ g_cat.T, q_ids, g_ids, sku_meta)
        m_aug = compute_retrieval_metrics(q_emb @ g_blend.T, q_ids, g_ids, sku_meta)
        print_metrics_summary("Frozen Cat2Real (Catalog only)", m_base)
        print_metrics_summary(f"Frozen Cat2Real (Catalog + {tag}, alpha={args.extra_gallery_alpha})", m_aug)
        save_metrics(m_aug, metrics_dir / f"b1_cat2real_gallery_{tag}.json", extra={
            "tag": tag, "n_aug_images": n_aug_total, "alpha": args.extra_gallery_alpha,
            "delta_overall_r1": round(m_aug["overall"]["R@1"] - m_base["overall"]["R@1"], 2),
            "delta_volume_r1": round(m_aug["volume"]["R@1"] - m_base["volume"]["R@1"], 2),
            "delta_flavor_r1": round(m_aug["flavor"]["R@1"] - m_base["flavor"]["R@1"], 2),
        })
        return

    # 1. B1: Zero-Shot Cat2Real-DINOv3-384 (Resize vs Letterbox check)
    print(f"\nLoading {args.backbone} ...")
    t0 = time.time()
    cat2real = AutoModel.from_pretrained(args.backbone, local_files_only=True).to(device).eval()
    print(f"Loaded in {time.time()-t0:.1f}s")

    g_b1 = encode_images(cat2real, g_paths, device, size=384, mode="resize", batch_size=32, model_kind="hf_dinov3")
    q_b1 = encode_images(cat2real, q_paths, device, size=384, mode="resize", batch_size=32, model_kind="hf_dinov3")
    m_b1 = compute_retrieval_metrics(q_b1 @ g_b1.T, q_ids, g_ids, sku_meta)
    print_metrics_summary("B1: Zero-Shot Cat2Real-DINOv3-384 (Resize)", m_b1)
    save_metrics(m_b1, metrics_dir / "b1_cat2real_dinov3_zeroshot.json", extra={"model": "zhanganyi88/Cat2Real-DINOv3-384", "mode": "resize"})

    # Also test Letterbox input on zero-shot Cat2Real-DINOv3-384 (no training yet!)
    g_b1_lb = encode_images(cat2real, g_paths, device, size=384, mode="letterbox", tight_white=True, batch_size=32, model_kind="hf_dinov3")
    q_b1_lb = encode_images(cat2real, q_paths, device, size=384, mode="letterbox", tight_white=False, batch_size=32, model_kind="hf_dinov3")
    m_b1_lb = compute_retrieval_metrics(q_b1_lb @ g_b1_lb.T, q_ids, g_ids, sku_meta)
    print_metrics_summary("B1-LB: Zero-Shot Cat2Real-DINOv3-384 (Letterbox)", m_b1_lb)
    save_metrics(m_b1_lb, metrics_dir / "b1_cat2real_dinov3_letterbox_zeroshot.json", extra={"model": "zhanganyi88/Cat2Real-DINOv3-384", "mode": "letterbox"})

    # Multi-catalog prototype upper reference (up to 3 white-bg/packshots per SKU)
    g_multi = []
    for s, vec0 in zip(skus, g_b1):
        cats = sorted((data_dir / "catalog" / s["sku_id"]).glob("cat_*.jpg"))
        if len(cats) > 1:
            cv = encode_images(cat2real, [str(p) for p in cats], device, size=384, mode="resize", batch_size=16, model_kind="hf_dinov3")
            pv = cv.mean(axis=0)
            pv /= max(np.linalg.norm(pv), 1e-8)
            g_multi.append(pv)
        else:
            g_multi.append(vec0)
    g_multi = np.stack(g_multi, axis=0)
    m_b1_mc = compute_retrieval_metrics(q_b1 @ g_multi.T, q_ids, g_ids, sku_meta)
    print_metrics_summary("B1-MultiCat: Zero-Shot Cat2Real-DINOv3-384 (All Catalog Views)", m_b1_mc)
    save_metrics(m_b1_mc, metrics_dir / "b1_cat2real_dinov3_multicat.json")

    # Validate automated Mutual k-NN twin-cluster mining on Cat2Real white-bg embeddings
    mining_stats = evaluate_mutual_knn_mining(g_b1, skus, k=3)
    print("\nMutual k-NN auto twin-cluster mining stats (Cat2Real catalog):", json.dumps(mining_stats, indent=2))
    with open(data_dir / "mutual_knn_mining_stats.json", "w") as f:
        json.dump(mining_stats, f, indent=2)

    del cat2real
    torch.cuda.empty_cache()

    # 2. B2: Zero-Shot DINOv2 ViT-S/14 (local weights from tranSynthPOSM!)
    print("\nLoading local DINOv2 ViT-S/14 (dino.pth) via timm ...")
    import timm
    dinov2_path = Path("/datadrive/haoyu/tranSynthPOSM/weights/dino.pth")
    d2 = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=False, num_classes=0, img_size=224)
    sd = torch.load(dinov2_path, map_location="cpu", weights_only=True) if "weights_only" in torch.load.__code__.co_varnames else torch.load(dinov2_path, map_location="cpu")
    # Handle pos_embed size mismatch if local dino.pth is 518x518
    if "pos_embed" in sd and sd["pos_embed"].shape != d2.pos_embed.shape:
        from timm.layers import resample_abs_pos_embed
        sd["pos_embed"] = resample_abs_pos_embed(sd["pos_embed"], new_size=(16, 16), num_prefix_tokens=1)
    d2.load_state_dict(sd, strict=False)
    d2 = d2.to(device).eval()

    g_b2 = encode_images(d2, g_paths, device, size=224, mode="resize", batch_size=64, model_kind="timm")
    q_b2 = encode_images(d2, q_paths, device, size=224, mode="resize", batch_size=64, model_kind="timm")
    m_b2 = compute_retrieval_metrics(q_b2 @ g_b2.T, q_ids, g_ids, sku_meta)
    print_metrics_summary("B2: Zero-Shot DINOv2-ViT-S/14 (Resize 224)", m_b2)
    save_metrics(m_b2, metrics_dir / "b2_dinov2_vits14_zeroshot.json", extra={"model": "dinov2_vits14_local", "size": 224})


if __name__ == "__main__":
    main()
