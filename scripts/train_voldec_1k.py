"""Train & Evaluate VolDec-v2 (LoRA + Color-Dropout Pure-Geometry z_vol + Color z_detail)
and fair ablations at 1,000-SKU scale (500 Easy + 250 Volume + 250 Flavor).

Supports:
  --scenario seen      : Full train_crops (~20/SKU) vs all val_crops (~10/SKU)
  --scenario oneshot   : 1 real train crop/SKU (+ catalog + optional diffusion)
  --scenario unseen40  : Holds out 20 Volume + 20 Flavor clusters completely from training!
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
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voldec.data.sampler import TwinClusterBatchSampler
from voldec.data.transforms import (
    apply_controlled_homography_jitter,
    compute_sharpness_score,
    letterbox_with_meta,
    make_normalize,
    make_series_train_aug,
    make_vol_photometric_aug,
    tight_crop_catalog,
)
from voldec.eval.metrics import compute_retrieval_metrics, print_metrics_summary, save_metrics
from voldec.models.voldec_net import (
    decorrelation_loss,
    maxsim_score_matrix,
    patch_detail_infonce,
    supcon_loss,
)
from voldec.models.voldec_v2 import VolDecNetV2
from voldec.rerank.gated_reranker import ScalePrior, gated_rerank_scores, tune_reranker_params


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class VolDecV2Dataset(Dataset):
    def __init__(
        self,
        records: list,
        size: int = 384,
        patch_size: int = 16,
        is_train: bool = True,
        force_resize_vol: bool = False,
        vol_color_dropout: bool = True,
        vol_homog_jitter: bool = False,
        sku_to_idx: dict | None = None,
        cluster_to_idx: dict | None = None,
        route_to_idx: dict | None = None,
    ):
        self.records = records
        self.size = size
        self.patch_size = patch_size
        self.is_train = is_train
        self.force_resize_vol = force_resize_vol
        self.vol_color_dropout = vol_color_dropout
        self.vol_homog_jitter = vol_homog_jitter
        self.sku_to_idx = sku_to_idx or {}
        self.cluster_to_idx = cluster_to_idx or {}
        self.route_to_idx = route_to_idx or {}

        self.norm = make_normalize()
        self.series_aug = make_series_train_aug(size) if is_train else None
        self.det_photo = make_vol_photometric_aug() if is_train else None
        self.vol_color_drop = (
            transforms.Compose([
                transforms.RandomGrayscale(p=0.55),
                transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.45, hue=0.12),
            ])
            if (is_train and vol_color_dropout)
            else None
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        img = Image.open(r["path"]).convert("RGB")
        is_cat = bool(r.get("is_catalog", False))

        # 1. z_series input (square Resize)
        x_ser = self.series_aug(img) if self.is_train else self.norm(img.resize((self.size, self.size), Image.BICUBIC))

        # 2. z_detail / base geometry input (STRICT Letterbox unless force_resize_vol!)
        img_det = self.det_photo(img) if (self.is_train and self.det_photo is not None) else img
        if self.force_resize_vol:
            im_r = tight_crop_catalog(img_det) if is_cat else img_det
            canvas_det = im_r.resize((self.size, self.size), Image.BICUBIC)
            grid = self.size // self.patch_size
            geo_meta = np.array([0.0, 0.5, 0.5, 1.0], dtype=np.float32)
            patch_mask = np.ones((grid, grid), dtype=np.float32)
        else:
            canvas_det, geo_meta, patch_mask = letterbox_with_meta(
                img_det, size=self.size, patch_size=self.patch_size, tight_white=is_cat
            )
        x_det = self.norm(canvas_det)

        # 3. z_vol input: apply Color/Texture Dropout OR Controlled Homography Jitter during training
        if self.is_train and not self.force_resize_vol and (self.vol_color_drop is not None or self.vol_homog_jitter):
            img_v = img
            if self.vol_homog_jitter and random.random() < 0.75:
                img_v = apply_controlled_homography_jitter(img_v, max_warp=0.075, max_rot_deg=6.0)
            if self.vol_color_drop is not None:
                img_v = self.vol_color_drop(img_v)
            elif self.det_photo is not None:
                img_v = self.det_photo(img_v)
            canvas_vol, _, _ = letterbox_with_meta(
                img_v, size=self.size, patch_size=self.patch_size, tight_white=is_cat
            )
            x_vol = self.norm(canvas_vol)
            has_sep_det = True
        else:
            x_vol = x_det
            has_sep_det = False

        out = {
            "x_series": x_ser,
            "x_vol": x_vol,
            "x_detail": x_det if has_sep_det else x_vol,
            "geo_meta": torch.from_numpy(geo_meta),
            "patch_mask": torch.from_numpy(patch_mask),
        }
        if self.sku_to_idx:
            out["sku_label"] = self.sku_to_idx[r["sku_id"]]
            out["cluster_label"] = self.cluster_to_idx[r["cluster_id"]]
            out["route_label"] = self.route_to_idx[r["routing_type"]]
        return out


@torch.inference_mode()
def extract_features_v2(model: VolDecNetV2, records: list, device, size=384, patch_size=16, force_resize_vol=False, batch_size=32):
    ds = VolDecV2Dataset(records, size=size, patch_size=patch_size, is_train=False, force_resize_vol=force_resize_vol, vol_color_dropout=False)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=6, pin_memory=True)
    zs, zv, zd, dm = [], [], [], []
    amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    for batch in dl:
        xs = batch["x_series"].to(device, non_blocking=True)
        xv = batch["x_vol"].to(device, non_blocking=True)
        gm = batch["geo_meta"].to(device, non_blocking=True)
        pm = batch["patch_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp):
            out = model(xs, xv, pm, gm, x_detail=None)
        zs.append(out["z_series"].float().cpu().numpy())
        if "z_vol" in out:
            zv.append(out["z_vol"].float().cpu().numpy())
            zd.append(out["z_detail"].float().cpu().numpy())
            dm.append(out["det_mask"].float().cpu().numpy())
    res = {"z_series": np.concatenate(zs, axis=0)}
    if zv:
        res["z_vol"] = np.concatenate(zv, axis=0)
        res["z_detail"] = np.concatenate(zd, axis=0)
        res["det_mask"] = np.concatenate(dm, axis=0)
    return res


def compute_maxsim_chunked(q_det, q_mask, g_det, g_mask, device, chunk=64):
    """Chunked GPU MaxSim for 1,000 gallery SKUs (avoids large intermediate tensor VRAM spikes!)."""
    g_d = torch.from_numpy(g_det).to(device, dtype=torch.float16)
    g_m = torch.from_numpy(g_mask).to(device, dtype=torch.float16)
    Ng = g_d.shape[0]
    g_invalid = (g_m <= 0.5).unsqueeze(0).unsqueeze(2)  # (1, Gc, 1, Pg)
    outs = []
    with torch.inference_mode():
        for i in range(0, len(q_det), chunk):
            qd = torch.from_numpy(q_det[i : i + chunk]).to(device, dtype=torch.float16)
            qm = torch.from_numpy(q_mask[i : i + chunk]).to(device, dtype=torch.float16)
            denom = qm.sum(dim=-1, keepdim=True).clamp(min=1.0)
            row_parts = []
            for j in range(0, Ng, 250):
                gc = g_d[j : j + 250]
                gi = g_invalid[:, j : j + 250]
                sim = torch.einsum("qpd,gkd->qgpk", qd, gc)
                sim = sim.masked_fill(gi, -1e4)
                mx = sim.max(dim=-1).values  # (Q, Gc, Pq)
                sc = (mx * qm.unsqueeze(1)).sum(dim=-1) / denom
                row_parts.append(sc.float().cpu().numpy())
            outs.append(np.concatenate(row_parts, axis=1))
    return np.concatenate(outs, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/datadrive/haoyu/VolDec"))
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--mode", choices=["b3_single", "b3_forced_resize", "voldec"], required=True)
    ap.add_argument("--scenario", choices=["seen", "oneshot", "unseen40"], default="seen")
    ap.add_argument("--backbone", default="/datadrive/haoyu/VolDec/models/Cat2Real-DINOv3-384")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--lora-last-n", type=int, default=6)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batches-per-epoch", type=int, default=100)
    ap.add_argument("--clusters-per-batch", type=int, default=12)
    ap.add_argument("--skus-per-cluster", type=int, default=3)
    ap.add_argument("--views-per-sku", type=int, default=2)
    ap.add_argument("--lr-head", type=float, default=4e-4)
    ap.add_argument("--lr-lora", type=float, default=2e-4)
    ap.add_argument("--beta-decorr", type=float, default=0.25)
    ap.add_argument("--diff-dir", type=Path, default=None)
    ap.add_argument("--diff-max-per-sku", type=int, default=4)
    ap.add_argument("--no-color-drop", action="store_true", help="voldec mode: disable grayscale/color dropout on z_vol input (ablation)")
    ap.add_argument("--vol-homog-jitter", action="store_true", help="VolDec-v3: apply controlled homography perspective jitter to z_vol input")
    ap.add_argument("--geo-res-scale", type=float, default=0.65, help="Residual scale for explicit geo_proj(geo_meta) in z_vol")
    ap.add_argument("--save-feats", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--deadline-epoch", type=float, default=0.0)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data_dir = args.root / "data" / "mvp1000"
    out_root = args.root / "results" / "1k"
    ckpt_dir = out_root / "checkpoints" / args.run_name
    metrics_dir = out_root / "metrics" / ("stress" if args.scenario != "seen" else "")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    with open(data_dir / "skus.csv", encoding="utf-8") as f:
        skus = list(csv.DictReader(f))
    with open(data_dir / "train_crops.csv", encoding="utf-8") as f:
        tr_crops = list(csv.DictReader(f))
    with open(data_dir / "val_crops.csv", encoding="utf-8") as f:
        va_crops = list(csv.DictReader(f))
    sku_meta = {
        s["sku_id"]: {
            "slice": s["slice"], "cluster_id": s["cluster_id"],
            "routing_type": s["routing_type"], "sku_name": s["sku_name"],
        }
        for s in skus
    }

    unseen_set = set()
    if args.scenario == "unseen40":
        with open(data_dir / "unseen_40_clusters.json") as f:
            unseen_set = set(json.load(f)["unseen_clusters"])

    by_sku_tr = defaultdict(list)
    for r in tr_crops:
        by_sku_tr[r["product_id"]].append(r)

    rng = random.Random(args.seed)
    fit_records, dev_records = [], []
    scale_sids, scale_diags = [], []
    train_sku_ids = []

    for s in skus:
        sid, cid, rt = s["sku_id"], s["cluster_id"], s["routing_type"]
        if args.scenario == "unseen40" and cid in unseen_set:
            continue
        train_sku_ids.append(sid)
        cats = sorted((data_dir / "catalog" / sid).glob("cat_*.jpg"))
        for cp in cats[: (1 if args.scenario == "oneshot" else 2)]:
            fit_records.append({"path": str(cp), "sku_id": sid, "cluster_id": cid, "routing_type": rt, "is_catalog": True})

        crops = list(by_sku_tr[sid])
        rng.shuffle(crops)
        if args.scenario == "oneshot":
            fit_slice = crops[:1]
            dev_slice = []
        else:
            n_dev = max(1, int(0.15 * len(crops))) if args.scenario == "seen" else 0
            dev_slice = crops[:n_dev]
            fit_slice = crops[n_dev:]

        for r in fit_slice:
            bd = float(r["bbox_diag"]) if r.get("bbox_diag") else 0.0
            fit_records.append({"path": r["local_path"], "sku_id": sid, "cluster_id": cid, "routing_type": rt, "is_catalog": False, "bbox_diag": bd})
            scale_sids.append(sid)
            scale_diags.append(bd)
        for r in dev_slice:
            bd = float(r["bbox_diag"]) if r.get("bbox_diag") else 0.0
            dev_records.append({"path": r["local_path"], "sku_id": sid, "cluster_id": cid, "routing_type": rt, "is_catalog": False, "bbox_diag": bd})

        if args.diff_dir is not None:
            dimgs = sorted((args.diff_dir / sid).glob("*.jpg"))
            for dp in dimgs[: args.diff_max_per_sku]:
                fit_records.append({"path": str(dp), "sku_id": sid, "cluster_id": cid, "routing_type": rt, "is_catalog": False})

    gallery_records = [
        {"path": s["primary_catalog_path"], "sku_id": s["sku_id"], "cluster_id": s["cluster_id"], "routing_type": s["routing_type"], "is_catalog": True}
        for s in skus
    ]
    eval_va = [r for r in va_crops if (args.scenario != "unseen40" or sku_meta[r["product_id"]]["cluster_id"] in unseen_set)]
    val_records = [
        {
            "path": r["local_path"], "sku_id": r["product_id"], "cluster_id": r["cluster_id"],
            "routing_type": sku_meta[r["product_id"]]["routing_type"], "is_catalog": False,
            "bbox_diag": float(r["bbox_diag"]) if r.get("bbox_diag") else 0.0,
        }
        for r in eval_va
    ]

    sku_to_idx = {s: i for i, s in enumerate(sorted(set(train_sku_ids)))}
    cluster_to_idx = {c: i for i, c in enumerate(sorted({sku_meta[s]["cluster_id"] for s in train_sku_ids}))}
    route_names = ["easy", "flavor", "type_ar", "type_microtext"]
    route_to_idx = {r: i for i, r in enumerate(route_names)}

    force_resize = args.mode == "b3_forced_resize"
    single_only = args.mode == "b3_single"
    use_color_drop = args.mode == "voldec" and not args.no_color_drop
    use_homog = args.mode == "voldec" and args.vol_homog_jitter

    print(f"[{args.run_name}] mode={args.mode} scenario={args.scenario} cd={use_color_drop} homog={use_homog} geo_scale={args.geo_res_scale} fit={len(fit_records)} dev={len(dev_records)} val={len(val_records)} device={device}")
    model = VolDecNetV2(
        backbone_name=args.backbone,
        lora_last_n=args.lora_last_n,
        lora_rank=args.lora_rank,
        use_ar_meta=not force_resize,
        geo_res_scale=args.geo_res_scale,
        single_vector_only=single_only,
    ).to(device)
    n_train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{args.run_name}] Trainable LoRA+head params: {n_train_p/1e6:.2f}M")

    ds = VolDecV2Dataset(
        fit_records, size=args.size, patch_size=model.patch_size, is_train=True,
        force_resize_vol=force_resize, vol_color_dropout=use_color_drop, vol_homog_jitter=use_homog,
        sku_to_idx=sku_to_idx, cluster_to_idx=cluster_to_idx, route_to_idx=route_to_idx,
    )
    sampler = TwinClusterBatchSampler(
        [r["sku_id"] for r in fit_records],
        [r["cluster_id"] for r in fit_records],
        clusters_per_batch=args.clusters_per_batch,
        skus_per_cluster=args.skus_per_cluster,
        views_per_sku=args.views_per_sku,
        batches_per_epoch=args.batches_per_epoch,
        seed=args.seed,
    )
    dl = DataLoader(ds, batch_sampler=sampler, num_workers=6, pin_memory=True)

    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.")]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": args.lr_lora, "weight_decay": 1e-4},
        {"params": head_params, "lr": args.lr_head, "weight_decay": 1e-4},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * args.batches_per_epoch)
    amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    rt_micro = route_to_idx["type_microtext"]
    rt_flav = route_to_idx["flavor"]

    t0 = time.time()
    history = []
    for ep in range(1, args.epochs + 1):
        if args.deadline_epoch > 0 and time.time() > args.deadline_epoch:
            print(f"[{args.run_name}] Deadline hit at ep {ep}; stopping cleanly.")
            break
        model.train()
        sampler.set_epoch(ep)
        ep_l = defaultdict(list)
        for batch in dl:
            xs = batch["x_series"].to(device, non_blocking=True)
            xv = batch["x_vol"].to(device, non_blocking=True)
            xd = batch["x_detail"].to(device, non_blocking=True) if ((use_color_drop or use_homog) and not single_only) else None
            gm = batch["geo_meta"].to(device, non_blocking=True)
            pm = batch["patch_mask"].to(device, non_blocking=True)
            ys = batch["sku_label"].to(device, non_blocking=True)
            yc = batch["cluster_label"].to(device, non_blocking=True)
            yr = batch["route_label"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp):
                out = model(xs, xv, pm, gm, x_detail=xd)
                if single_only:
                    loss = supcon_loss(out["z_series"], ys, temperature=0.08)
                    ep_l["total"].append(float(loss.item()))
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
                    loss = l_ser + l_vol + args.beta_decorr * l_dec + l_det
                    ep_l["ser"].append(float(l_ser.item()))
                    ep_l["vol"].append(float(l_vol.item()))
                    ep_l["dec"].append(float(l_dec.item()))
                    ep_l["det"].append(float(l_det.item()))
                    ep_l["total"].append(float(loss.item()))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params + head_params, 2.0)
            opt.step()
            sched.step()

        if ep in (1, 4, 8, 12, args.epochs) or ep == args.epochs:
            extra_s = "" if single_only else f" (ser={np.mean(ep_l['ser']):.3f}, vol={np.mean(ep_l['vol']):.3f}, dec={np.mean(ep_l['dec']):.3f}, det={np.mean(ep_l['det']):.3f})"
            print(f"[{args.run_name}] Ep {ep:02d}/{args.epochs} ({time.time()-t0:.0f}s) | loss={np.mean(ep_l['total']):.4f}{extra_s}", flush=True)
        history.append({"epoch": ep, **{k: round(float(np.mean(v)), 5) for k, v in ep_l.items()}})

    # Save lightweight trainable-only checkpoint (~15-35 MB!)
    torch.save({
        "trainable": model.trainable_state_dict(),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "history": history,
    }, ckpt_dir / "best.pt")

    # Evaluation
    model.eval()
    print(f"[{args.run_name}] Extracting features for {len(gallery_records)} gallery + {len(val_records)} val...")
    g_ids = [r["sku_id"] for r in gallery_records]
    q_ids = [r["sku_id"] for r in val_records]
    gf = extract_features_v2(model, gallery_records, device, args.size, model.patch_size, force_resize)
    vf = extract_features_v2(model, val_records, device, args.size, model.patch_size, force_resize)
    vs_sim = vf["z_series"] @ gf["z_series"].T

    if single_only:
        m = compute_retrieval_metrics(vs_sim, q_ids, g_ids, sku_meta)
        print_metrics_summary(args.run_name, m)
        save_metrics(m, metrics_dir / f"{args.run_name}.json", extra={
            "train_sec": round(time.time() - t0, 1), "history": history, "trainable_M": round(n_train_p / 1e6, 2)
        })
        if args.save_feats:
            np.savez_compressed(ckpt_dir / "val_preds.npz", g_ids=np.array(g_ids), q_ids=np.array(q_ids), pred=np.array(g_ids)[np.argmax(vs_sim, axis=1)])
        return

    val_sharp = np.array([compute_sharpness_score(Image.open(r["path"])) for r in val_records], dtype=np.float32)
    vv_sim = vf["z_vol"] @ gf["z_vol"].T
    vd_sim = compute_maxsim_chunked(vf["z_detail"], vf["det_mask"], gf["z_detail"], gf["det_mask"], device)

    m_s1 = compute_retrieval_metrics(vs_sim, q_ids, g_ids, sku_meta)
    m_vol = compute_retrieval_metrics(vv_sim, q_ids, g_ids, sku_meta)
    m_det = compute_retrieval_metrics(vd_sim, q_ids, g_ids, sku_meta)
    print_metrics_summary(f"{args.run_name} [Stage 1 z_series]", m_s1)
    print_metrics_summary(f"{args.run_name} [z_vol only]", m_vol)
    print_metrics_summary(f"{args.run_name} [z_detail MaxSim only]", m_det)

    # Tune reranker ONLY on train-dev (seen scenario); fixed canonical weights otherwise (never touch val_crops!)
    if args.scenario == "seen" and len(dev_records) > 0:
        dev_sharp = np.array([compute_sharpness_score(Image.open(r["path"])) for r in dev_records], dtype=np.float32)
        df_ = extract_features_v2(model, dev_records, device, args.size, model.patch_size, force_resize)
        ds_sim = df_["z_series"] @ gf["z_series"].T
        dv_sim = df_["z_vol"] @ gf["z_vol"].T
        dd_sim = compute_maxsim_chunked(df_["z_detail"], df_["det_mask"], gf["z_detail"], gf["det_mask"], device)
        d_ids = [r["sku_id"] for r in dev_records]
        cfg = tune_reranker_params(ds_sim, dv_sim, dd_sim, dev_sharp, d_ids, g_ids, top_k=30, use_scale=False)
    else:
        cfg = {"w_vol": 0.5, "w_detail": 0.9, "delta": 0.25, "tau": 0.04, "lam_scale": 0.0}

    fin_pure, etas = gated_rerank_scores(
        vs_sim, vv_sim, vd_sim, val_sharp, top_k=30,
        w_vol=cfg["w_vol"], w_detail=cfg["w_detail"], delta=cfg["delta"], tau=cfg["tau"],
    )
    m_pure = compute_retrieval_metrics(fin_pure, q_ids, g_ids, sku_meta)
    print_metrics_summary(f"{args.run_name} [Full Gated Pure Visual]", m_pure)
    print(f"  reranker cfg={cfg} | mean_eta={float(etas.mean()):.3f}")

    extra = {
        "train_sec": round(time.time() - t0, 1),
        "trainable_M": round(n_train_p / 1e6, 2),
        "stage1_only": m_s1,
        "vol_only": m_vol,
        "detail_only": m_det,
        "reranker_cfg": cfg,
        "mean_eta": round(float(etas.mean()), 4),
        "history": history,
    }

    if args.scenario == "seen" and len(dev_records) > 0:
        sp = ScalePrior().fit(scale_sids, scale_diags)
        d_sc = sp.score_matrix([r["bbox_diag"] for r in dev_records], g_ids)
        v_sc = sp.score_matrix([r["bbox_diag"] for r in val_records], g_ids)
        cfg_sc = tune_reranker_params(ds_sim, dv_sim, dd_sim, dev_sharp, d_ids, g_ids, s_scale=d_sc, top_k=30, use_scale=True)
        fin_sc, _ = gated_rerank_scores(
            vs_sim, vv_sim, vd_sim, val_sharp, s_scale=v_sc, top_k=30,
            w_vol=cfg_sc["w_vol"], w_detail=cfg_sc["w_detail"], delta=cfg_sc["delta"], tau=cfg_sc["tau"], lam_scale=cfg_sc["lam_scale"],
        )
        m_sc = compute_retrieval_metrics(fin_sc, q_ids, g_ids, sku_meta)
        print_metrics_summary(f"{args.run_name} [Full Gated + Scale Prior]", m_sc)
        extra["with_scale_prior"] = m_sc
        extra["reranker_scale_cfg"] = cfg_sc
        save_metrics(m_sc, metrics_dir / f"{args.run_name}_plus_scale.json", extra={"reranker_scale_cfg": cfg_sc})

    save_metrics(m_pure, metrics_dir / f"{args.run_name}.json", extra=extra)
    if args.save_feats:
        np.savez_compressed(
            ckpt_dir / "val_preds.npz",
            g_ids=np.array(g_ids), q_ids=np.array(q_ids),
            pred=np.array(g_ids)[np.argmax(fin_pure, axis=1)],
        )


if __name__ == "__main__":
    main()
