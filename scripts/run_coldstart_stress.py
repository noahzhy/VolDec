"""Non-Saturated Stress Tests for VolDec MVP:
1. Cold-Start Few-Shot Stress Test (--real-per-sku 0, 1, 2):
   When a new SKU only has 0, 1, or 2 real train crops (+ crisp catalog images),
   measures the true gain of:
     - Single-Vector B3 vs Decoupled VolDec (Letterbox + AR FiLM + Anti-Poisoning + MaxSim)
     - Without Diffusion vs + Shelf Sim vs + POSM+Dec vs + FT Product-Diff (Protocol 1)
2. Unseen Twin-Cluster Generalization Stress Test (--unseen-split):
   Holds out 4 entire Volume clusters + 4 entire Flavor clusters completely from training
   and evaluates strictly on those UNSEEN twin clusters!
"""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_voldec import VolDecDataset, compute_maxsim_np, extract_all_features, set_seed
from voldec.data.sampler import TwinClusterBatchSampler
from voldec.data.transforms import compute_sharpness_score
from voldec.eval.metrics import compute_retrieval_metrics, print_metrics_summary, save_metrics
from voldec.models.voldec_net import (
    VolDecNet,
    decorrelation_loss,
    maxsim_score_matrix,
    patch_detail_infonce,
    supcon_loss,
)
from voldec.rerank.gated_reranker import gated_rerank_scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/datadrive/haoyu/VolDec"))
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--mode", choices=["b3_single", "b3_forced_resize", "voldec"], required=True)
    ap.add_argument("--backbone", default="/datadrive/haoyu/VolDec/models/Cat2Real-DINOv3-384")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--real-per-sku", type=int, default=1, help="0, 1, 2 real train crops per SKU")
    ap.add_argument("--diff-dir", type=Path, default=None)
    ap.add_argument("--diff-max-per-sku", type=int, default=6)
    ap.add_argument("--unseen-split", action="store_true", help="Hold out 4 Volume + 4 Flavor clusters completely from training")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batches-per-epoch", type=int, default=35)
    ap.add_argument("--unfreeze-last-n", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--deadline-epoch", type=float, default=0.0)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data_dir = args.root / "data" / "mvp100"
    metrics_dir = args.root / "results" / "metrics" / "stress"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    with open(data_dir / "skus.csv", encoding="utf-8") as f:
        skus = list(csv.DictReader(f))
    with open(data_dir / "train_crops.csv", encoding="utf-8") as f:
        tr_crops = list(csv.DictReader(f))
    with open(data_dir / "val_crops.csv", encoding="utf-8") as f:
        va_crops = list(csv.DictReader(f))

    sku_meta = {
        s["sku_id"]: {
            "slice": s["slice"],
            "cluster_id": s["cluster_id"],
            "routing_type": s["routing_type"],
            "sku_name": s["sku_name"],
        }
        for s in skus
    }

    # Determine unseen clusters if requested (4 of 8 volume, 4 of 8 flavor)
    vol_cls = sorted({s["cluster_id"] for s in skus if s["slice"] == "volume"})
    flav_cls = sorted({s["cluster_id"] for s in skus if s["slice"] == "flavor"})
    unseen_clusters = set(vol_cls[4:] + flav_cls[4:]) if args.unseen_split else set()

    by_sku_tr = defaultdict(list)
    for r in tr_crops:
        by_sku_tr[r["product_id"]].append(r)

    rng = random.Random(args.seed)
    fit_records = []
    train_sku_ids = []

    for s in skus:
        sid, cid, rt = s["sku_id"], s["cluster_id"], s["routing_type"]
        if args.unseen_split and cid in unseen_clusters:
            # Completely unseen cluster: NO catalog, NO crops, NO diffusion in training!
            continue
        train_sku_ids.append(sid)
        # Catalog image(s)
        cat_imgs = sorted((data_dir / "catalog" / sid).glob("cat_*.jpg"))
        for cp in cat_imgs[:1]:  # Strict 1-shot catalog gallery view!
            fit_records.append({"path": str(cp), "sku_id": sid, "cluster_id": cid, "routing_type": rt, "is_catalog": True})
        # Real crops capped at args.real_per_sku
        crops = list(by_sku_tr[sid])
        rng.shuffle(crops)
        cap = len(crops) if args.unseen_split else args.real_per_sku
        for r in crops[:cap]:
            fit_records.append({"path": r["local_path"], "sku_id": sid, "cluster_id": cid, "routing_type": rt, "is_catalog": False})
        # Optional diffusion aug
        if args.diff_dir is not None:
            dimgs = sorted((args.diff_dir / sid).glob("*.jpg")) + sorted((args.diff_dir / sid).glob("*.png"))
            for dp in dimgs[: args.diff_max_per_sku]:
                fit_records.append({"path": str(dp), "sku_id": sid, "cluster_id": cid, "routing_type": rt, "is_catalog": False})

    # Gallery always contains all 100 SKUs (so unseen SKUs still compete against all 100!)
    gallery_records = [
        {"path": s["primary_catalog_path"], "sku_id": s["sku_id"], "cluster_id": s["cluster_id"], "routing_type": s["routing_type"], "is_catalog": True}
        for s in skus
    ]
    if args.unseen_split:
        eval_va = [r for r in va_crops if sku_meta[r["product_id"]]["cluster_id"] in unseen_clusters]
    else:
        eval_va = va_crops

    val_records = [
        {
            "path": r["local_path"], "sku_id": r["product_id"], "cluster_id": r["cluster_id"],
            "routing_type": sku_meta[r["product_id"]]["routing_type"], "is_catalog": False,
        }
        for r in eval_va
    ]
    val_sharp = np.array([compute_sharpness_score(Image.open(r["path"])) for r in val_records], dtype=np.float32)

    sku_to_idx = {s: i for i, s in enumerate(sorted(set(train_sku_ids)))}
    cluster_to_idx = {c: i for i, c in enumerate(sorted({sku_meta[s]["cluster_id"] for s in train_sku_ids}))}
    route_names = ["easy", "flavor", "type_ar", "type_microtext"]
    route_to_idx = {r: i for i, r in enumerate(route_names)}

    force_resize_vol = args.mode == "b3_forced_resize"
    single_only = args.mode == "b3_single"

    print(f"[{args.run_name}] mode={args.mode} unseen={args.unseen_split} real/sku={args.real_per_sku} "
          f"fit={len(fit_records)} eval={len(val_records)} diff={args.diff_dir}")

    model = VolDecNet(
        backbone_name=args.backbone,
        unfreeze_last_n=args.unfreeze_last_n,
        use_ar_meta=not force_resize_vol,
        single_vector_only=single_only,
    ).to(device)

    train_ds = VolDecDataset(
        fit_records, size=384, patch_size=model.patch_size, is_train=True,
        force_resize_vol=force_resize_vol,
        sku_to_idx=sku_to_idx, cluster_to_idx=cluster_to_idx, route_to_idx=route_to_idx,
    )
    sampler = TwinClusterBatchSampler(
        [r["sku_id"] for r in fit_records],
        [r["cluster_id"] for r in fit_records],
        clusters_per_batch=8, skus_per_cluster=3, views_per_sku=2,
        batches_per_epoch=args.batches_per_epoch, seed=args.seed,
    )
    dl = DataLoader(train_ds, batch_sampler=sampler, num_workers=4, pin_memory=True)

    bb_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.")]
    hd_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
    opt = torch.optim.AdamW([
        {"params": bb_params, "lr": 1.5e-5, "weight_decay": 1e-4},
        {"params": hd_params, "lr": 4e-4, "weight_decay": 1e-4},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * args.batches_per_epoch)
    amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    rt_micro = route_to_idx["type_microtext"]
    rt_flav = route_to_idx["flavor"]

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        if args.deadline_epoch > 0 and time.time() > args.deadline_epoch:
            break
        model.train()
        sampler.set_epoch(ep)
        losses = []
        for batch in dl:
            xs = batch["x_series"].to(device, non_blocking=True)
            xv = batch["x_vol"].to(device, non_blocking=True)
            gm = batch["geo_meta"].to(device, non_blocking=True)
            pm = batch["patch_mask"].to(device, non_blocking=True)
            ys = batch["sku_label"].to(device, non_blocking=True)
            yc = batch["cluster_label"].to(device, non_blocking=True)
            yr = batch["route_label"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp):
                out = model(xs, xv, pm, gm)
                if single_only:
                    loss = supcon_loss(out["z_series"], ys, temperature=0.08)
                else:
                    l_ser = supcon_loss(out["z_series"], yc, temperature=0.10)
                    same_c = yc.unsqueeze(0) == yc.unsqueeze(1)
                    diff_s = ys.unsqueeze(0) != ys.unsqueeze(1)
                    is_p = (yr == rt_micro) | (yr == rt_flav)
                    pmask = same_c & diff_s & (is_p.unsqueeze(0) & is_p.unsqueeze(1))
                    if args.mode == "b3_forced_resize":
                        l_vol = supcon_loss(out["z_vol"], ys, temperature=0.08)
                    else:
                        l_vol = supcon_loss(out["z_vol"], ys, temperature=0.08, ignore_pair_mask=pmask)
                    l_dec = decorrelation_loss(out["z_series"], out["z_vol"])
                    dsim = maxsim_score_matrix(out["z_detail"], out["det_mask"], out["z_detail"], out["det_mask"])
                    l_det = patch_detail_infonce(dsim, ys, temperature=0.07)
                    loss = l_ser + l_vol + 0.15 * l_dec + l_det
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bb_params + hd_params, 2.0)
            opt.step()
            sched.step()
            losses.append(float(loss.item()))
        if ep in (1, args.epochs // 2, args.epochs):
            print(f"[{args.run_name}] Ep {ep:02d}/{args.epochs} ({time.time()-t0:.0f}s) | loss={np.mean(losses):.4f}", flush=True)

    model.eval()
    g_ids = [r["sku_id"] for r in gallery_records]
    q_ids = [r["sku_id"] for r in val_records]
    gf = extract_all_features(model, gallery_records, device, 384, model.patch_size, force_resize_vol)
    vf = extract_all_features(model, val_records, device, 384, model.patch_size, force_resize_vol)
    vs_sim = vf["z_series"] @ gf["z_series"].T

    if single_only:
        m = compute_retrieval_metrics(vs_sim, q_ids, g_ids, sku_meta)
        print_metrics_summary(args.run_name, m)
        save_metrics(m, metrics_dir / f"{args.run_name}.json", extra={"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "sec": round(time.time()-t0, 1)})
    else:
        vv_sim = vf["z_vol"] @ gf["z_vol"].T
        vd_sim = compute_maxsim_np(vf["z_detail"], vf["det_mask"], gf["z_detail"], gf["det_mask"], device)
        # Fixed canonical weights (no tuning on val!)
        fin, etas = gated_rerank_scores(vs_sim, vv_sim, vd_sim, val_sharp, top_k=20, w_vol=0.6, w_detail=0.8, delta=0.25, tau=0.04)
        m_vol = compute_retrieval_metrics(vv_sim, q_ids, g_ids, sku_meta)
        m_det = compute_retrieval_metrics(vd_sim, q_ids, g_ids, sku_meta)
        m_fin = compute_retrieval_metrics(fin, q_ids, g_ids, sku_meta)
        print_metrics_summary(f"{args.run_name} [z_vol only]", m_vol)
        print_metrics_summary(f"{args.run_name} [z_detail only]", m_det)
        print_metrics_summary(f"{args.run_name} [Full Gated]", m_fin)
        save_metrics(m_fin, metrics_dir / f"{args.run_name}.json", extra={
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "sec": round(time.time()-t0, 1),
            "vol_only": m_vol,
            "detail_only": m_det,
        })


if __name__ == "__main__":
    main()
