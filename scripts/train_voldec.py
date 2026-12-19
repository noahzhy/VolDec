"""Train VolDec (and controlled ablations) with C x M x K Twin-Cluster sampling.

Modes (--mode):
  b3_single        : Fair fine-tuned single-vector Resize baseline (B0)
  b3_forced_resize : VolDec 3-branch architecture, but z_vol uses anisotropic Resize (B3')
  voldec           : Full physically decoupled VolDec (Letterbox + AR FiLM + Strip Pool + L_decorr + Anti-Poisoning + Detail MaxSim)

Optional Diffusion Protocol 1 (--diff-dir):
  Mixes fine-tuned product diffusion synthetic views into each SKU's training pool
  and optionally into gallery prototype evaluation (--diff-gallery-alpha).

Optional Diffusion Protocol 2 (--use-distill):
  Freezes BK-SDM Tiny UNet (from third_party/train-product-diffusion/assets/weights)
  and distills 1-step denoised mid-block spatial features into z_vol's representation!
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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voldec.data.sampler import TwinClusterBatchSampler
from voldec.data.transforms import (
    compute_sharpness_score,
    letterbox_with_meta,
    make_normalize,
    make_series_train_aug,
    make_vol_photometric_aug,
    tight_crop_catalog,
)
from voldec.eval.metrics import compute_retrieval_metrics, print_metrics_summary, save_metrics
from voldec.models.voldec_net import (
    VolDecNet,
    decorrelation_loss,
    maxsim_score_matrix,
    patch_detail_infonce,
    supcon_loss,
)
from voldec.rerank.gated_reranker import ScalePrior, gated_rerank_scores, tune_reranker_params


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class VolDecDataset(Dataset):
    def __init__(
        self,
        records: list,
        size: int = 384,
        patch_size: int = 16,
        is_train: bool = True,
        force_resize_vol: bool = False,
        sku_to_idx: dict | None = None,
        cluster_to_idx: dict | None = None,
        route_to_idx: dict | None = None,
    ):
        self.records = records
        self.size = size
        self.patch_size = patch_size
        self.is_train = is_train
        self.force_resize_vol = force_resize_vol
        self.sku_to_idx = sku_to_idx or {}
        self.cluster_to_idx = cluster_to_idx or {}
        self.route_to_idx = route_to_idx or {}

        self.norm = make_normalize()
        self.series_aug = make_series_train_aug(size) if is_train else None
        self.vol_photo = make_vol_photometric_aug() if is_train else None

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        img = Image.open(r["path"]).convert("RGB")
        is_cat = bool(r.get("is_catalog", False))

        # 1. z_series input (square Resize; RandomResizedCrop during train)
        if self.is_train:
            x_ser = self.series_aug(img)
        else:
            x_ser = self.norm(img.resize((self.size, self.size), Image.BICUBIC))

        # 2. z_vol & z_detail input (STRICT Letterbox unless force_resize_vol ablation!)
        img_v = self.vol_photo(img) if (self.is_train and self.vol_photo is not None) else img
        if self.force_resize_vol:
            # Forced anisotropic Resize ablation (destroys aspect ratio!)
            if is_cat:
                img_v = tight_crop_catalog(img_v)
            canvas = img_v.resize((self.size, self.size), Image.BICUBIC)
            grid = self.size // self.patch_size
            geo_meta = np.array([0.0, 0.5, 0.5, 1.0], dtype=np.float32)
            patch_mask = np.ones((grid, grid), dtype=np.float32)
        else:
            canvas, geo_meta, patch_mask = letterbox_with_meta(
                img_v, size=self.size, patch_size=self.patch_size, tight_white=is_cat
            )
        x_vol = self.norm(canvas)

        out = {
            "x_series": x_ser,
            "x_vol": x_vol,
            "geo_meta": torch.from_numpy(geo_meta),
            "patch_mask": torch.from_numpy(patch_mask),
            "idx": idx,
        }
        if self.sku_to_idx:
            out["sku_label"] = self.sku_to_idx[r["sku_id"]]
            out["cluster_label"] = self.cluster_to_idx[r["cluster_id"]]
            out["route_label"] = self.route_to_idx[r["routing_type"]]
        return out


@torch.inference_mode()
def extract_all_features(model: VolDecNet, records: list, device, size=384, patch_size=16, force_resize_vol=False, batch_size=24):
    ds = VolDecDataset(records, size=size, patch_size=patch_size, is_train=False, force_resize_vol=force_resize_vol)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    zs, zv, zd, dm = [], [], [], []
    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    for batch in dl:
        xs = batch["x_series"].to(device, non_blocking=True)
        xv = batch["x_vol"].to(device, non_blocking=True)
        gm = batch["geo_meta"].to(device, non_blocking=True)
        pm = batch["patch_mask"].to(device, non_blocking=True)
        with torch.cuda.amp.autocast(dtype=amp_dtype):
            out = model(xs, xv, pm, gm)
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


def compute_maxsim_np(q_det, q_mask, g_det, g_mask, device, chunk=64):
    g_d = torch.from_numpy(g_det).to(device)
    g_m = torch.from_numpy(g_mask).to(device)
    outs = []
    with torch.inference_mode():
        for i in range(0, len(q_det), chunk):
            q_d = torch.from_numpy(q_det[i : i + chunk]).to(device)
            q_m = torch.from_numpy(q_mask[i : i + chunk]).to(device)
            s = maxsim_score_matrix(q_d, q_m, g_d, g_m)
            outs.append(s.cpu().numpy())
    return np.concatenate(outs, axis=0)


class FrozenUNetDistiller(nn.Module):
    """Protocol 2: Frozen BK-SDM Tiny UNet 1-step denoised mid-block feature distiller."""

    def __init__(self, weights_dir: Path, student_dim: int, device):
        super().__init__()
        from diffusers import AutoencoderTiny, DDIMScheduler, UNet2DConditionModel
        self.ae = AutoencoderTiny.from_pretrained(weights_dir / "taesd", local_files_only=True).to(device).eval().requires_grad_(False)
        self.unet = UNet2DConditionModel.from_pretrained(
            weights_dir / "unet", variant="fp16", local_files_only=True, torch_dtype=torch.float16
        ).to(device).eval().requires_grad_(False)
        sched = DDIMScheduler.from_pretrained(weights_dir / "scheduler", local_files_only=True)
        self.alpha_t = sched.alphas_cumprod[150].to(device)
        # Empty prompt context cache
        self.ctx = torch.zeros((1, 77, self.unet.config.cross_attention_dim), device=device, dtype=torch.float16)
        self._mid_feat = None
        hook_mod = self.unet.mid_block if self.unet.mid_block is not None else self.unet.down_blocks[-1]
        self._hook_handle = hook_mod.register_forward_hook(self._hook)
        self.proj = nn.Linear(student_dim, self.unet.config.block_out_channels[-1]).to(device)

    def _hook(self, module, inp, out):
        self._mid_feat = out[0] if isinstance(out, tuple) else out

    @torch.no_grad()
    def extract_teacher_vec(self, x_norm: torch.Tensor) -> torch.Tensor:
        # Denormalize ImageNet norm -> [-1, 1] at 192x192 for fast teacher forward
        mean = torch.tensor([0.485, 0.456, 0.406], device=x_norm.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x_norm.device).view(1, 3, 1, 1)
        rgb = (x_norm * std + mean).clamp(0, 1) * 2.0 - 1.0
        rgb = F.interpolate(rgb, size=(192, 192), mode="bilinear", align_corners=False)
        lat = self.ae.encode(rgb).latents.half()
        noise = torch.randn_like(lat)
        zt = self.alpha_t.sqrt().half() * lat + (1.0 - self.alpha_t).sqrt().half() * noise
        ts = torch.full((len(lat),), 150, device=lat.device, dtype=torch.long)
        ctx = self.ctx.expand(len(lat), -1, -1)
        _ = self.unet(zt, ts, encoder_hidden_states=ctx)
        # Pool spatial mid-block feature map to vector
        t_vec = self._mid_feat.float().mean(dim=(2, 3))
        return F.normalize(t_vec, dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/datadrive/haoyu/VolDec"))
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--mode", choices=["b3_single", "b3_forced_resize", "voldec"], required=True)
    ap.add_argument("--backbone", default="/datadrive/haoyu/VolDec/models/Cat2Real-DINOv3-384")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--unfreeze-last-n", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batches-per-epoch", type=int, default=45)
    ap.add_argument("--clusters-per-batch", type=int, default=8)
    ap.add_argument("--skus-per-cluster", type=int, default=3)
    ap.add_argument("--views-per-sku", type=int, default=2)
    ap.add_argument("--lr-head", type=float, default=4e-4)
    ap.add_argument("--lr-backbone", type=float, default=2e-5)
    ap.add_argument("--beta-decorr", type=float, default=0.15)
    ap.add_argument("--w-vol", type=float, default=1.0)
    ap.add_argument("--w-detail", type=float, default=1.0)
    ap.add_argument("--diff-dir", type=Path, default=None, help="Optional diffusion generated dir {sku_id}/*.jpg for Protocol 1 train aug")
    ap.add_argument("--diff-max-per-sku", type=int, default=6)
    ap.add_argument("--diff-gallery-alpha", type=float, default=0.0, help="Blend diff views into gallery prototype")
    ap.add_argument("--use-distill", action="store_true", help="Enable Protocol 2 frozen BK-SDM UNet feature distillation into z_vol")
    ap.add_argument("--w-distill", type=float, default=0.25)
    ap.add_argument("--save-feats", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--deadline-epoch", type=float, default=0.0)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data_dir = args.root / "data" / "mvp100"
    ckpt_dir = args.root / "results" / "checkpoints" / args.run_name
    metrics_dir = args.root / "results" / "metrics"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # Load manifests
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
    sku_ids_sorted = sorted(sku_meta.keys())
    cluster_ids_sorted = sorted({m["cluster_id"] for m in sku_meta.values()})
    route_names = ["easy", "flavor", "type_ar", "type_microtext"]
    sku_to_idx = {s: i for i, s in enumerate(sku_ids_sorted)}
    cluster_to_idx = {c: i for i, c in enumerate(cluster_ids_sorted)}
    route_to_idx = {r: i for i, r in enumerate(route_names)}

    # Split train_crops into 80% fit / 20% train-dev (for reranker weight tuning — NEVER tune on val_crops!)
    by_sku_tr = defaultdict(list)
    for r in tr_crops:
        by_sku_tr[r["product_id"]].append(r)

    rng = random.Random(args.seed)
    fit_records = []
    dev_records = []
    scale_train_sids, scale_train_diags = [], []

    for s in skus:
        sid = s["sku_id"]
        cid = s["cluster_id"]
        rt = s["routing_type"]
        # Always include catalog images in training fit pool (Catalog-to-Real bridge!)
        cat_imgs = sorted((data_dir / "catalog" / sid).glob("cat_*.jpg"))
        for cp in cat_imgs[:2]:
            fit_records.append({"path": str(cp), "sku_id": sid, "cluster_id": cid, "routing_type": rt, "is_catalog": True})

        crops = list(by_sku_tr[sid])
        rng.shuffle(crops)
        n_dev = max(2, int(0.2 * len(crops)))
        dev_slice = crops[:n_dev]
        fit_slice = crops[n_dev:]
        for r in fit_slice:
            fit_records.append({
                "path": r["local_path"], "sku_id": sid, "cluster_id": cid, "routing_type": rt,
                "is_catalog": False, "bbox_diag": float(r["bbox_diag"]) if r.get("bbox_diag") else 0.0,
            })
            scale_train_sids.append(sid)
            scale_train_diags.append(float(r["bbox_diag"]) if r.get("bbox_diag") else 0.0)
        for r in dev_slice:
            dev_records.append({
                "path": r["local_path"], "sku_id": sid, "cluster_id": cid, "routing_type": rt,
                "is_catalog": False, "bbox_diag": float(r["bbox_diag"]) if r.get("bbox_diag") else 0.0,
            })

        # Optional Protocol 1 Diffusion augmented training views
        if args.diff_dir is not None:
            dimgs = sorted((args.diff_dir / sid).glob("*.jpg")) + sorted((args.diff_dir / sid).glob("*.png"))
            for dp in dimgs[: args.diff_max_per_sku]:
                fit_records.append({"path": str(dp), "sku_id": sid, "cluster_id": cid, "routing_type": rt, "is_catalog": False, "is_diff": True})

    gallery_records = [
        {"path": s["primary_catalog_path"], "sku_id": s["sku_id"], "cluster_id": s["cluster_id"], "routing_type": s["routing_type"], "is_catalog": True}
        for s in skus
    ]
    val_records = [
        {
            "path": r["local_path"], "sku_id": r["product_id"], "cluster_id": r["cluster_id"],
            "routing_type": sku_meta[r["product_id"]]["routing_type"], "is_catalog": False,
            "bbox_diag": float(r["bbox_diag"]) if r.get("bbox_diag") else 0.0,
        }
        for r in va_crops
    ]

    # Precompute sharpness u(q) for dev & val crops
    print(f"[{args.run_name}] Computing sharpness u(q) for {len(dev_records)} dev + {len(val_records)} val crops...")
    dev_sharp = np.array([compute_sharpness_score(Image.open(r["path"])) for r in dev_records], dtype=np.float32)
    val_sharp = np.array([compute_sharpness_score(Image.open(r["path"])) for r in val_records], dtype=np.float32)

    force_resize_vol = args.mode == "b3_forced_resize"
    single_only = args.mode == "b3_single"

    print(f"[{args.run_name}] Mode={args.mode} | fit={len(fit_records)} | dev={len(dev_records)} | val={len(val_records)} | device={device}")
    model = VolDecNet(
        backbone_name=args.backbone,
        unfreeze_last_n=args.unfreeze_last_n,
        use_ar_meta=not force_resize_vol,
        single_vector_only=single_only,
    ).to(device)
    patch_size = model.patch_size

    distiller = None
    if args.use_distill and not single_only:
        w_dir = args.root / "third_party" / "train-product-diffusion" / "assets" / "weights"
        print(f"[{args.run_name}] Enabling Protocol 2 Frozen BK-SDM UNet distiller from {w_dir}")
        distiller = FrozenUNetDistiller(w_dir, 256, device)

    train_ds = VolDecDataset(
        fit_records, size=args.size, patch_size=patch_size, is_train=True,
        force_resize_vol=force_resize_vol,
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
    train_dl = DataLoader(train_ds, batch_sampler=sampler, num_workers=4, pin_memory=True)

    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.")]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
    if distiller is not None:
        head_params += list(distiller.proj.parameters())

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr_backbone, "weight_decay": 1e-4},
            {"params": head_params, "lr": args.lr_head, "weight_decay": 1e-4},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * args.batches_per_epoch)

    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=(amp_dtype == torch.float16))

    rt_micro = route_to_idx["type_microtext"]
    rt_flavor = route_to_idx["flavor"]

    t_start = time.time()
    best_dev = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        if args.deadline_epoch > 0 and time.time() > args.deadline_epoch:
            print(f"[{args.run_name}] Deadline reached before epoch {epoch}; stopping training cleanly.")
            break
        model.train()
        sampler.set_epoch(epoch)
        ep_losses = defaultdict(list)

        for batch in train_dl:
            xs = batch["x_series"].to(device, non_blocking=True)
            xv = batch["x_vol"].to(device, non_blocking=True)
            gm = batch["geo_meta"].to(device, non_blocking=True)
            pm = batch["patch_mask"].to(device, non_blocking=True)
            y_sku = batch["sku_label"].to(device, non_blocking=True)
            y_cl = batch["cluster_label"].to(device, non_blocking=True)
            y_rt = batch["route_label"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(dtype=amp_dtype):
                out = model(xs, xv, pm, gm)
                z_s = out["z_series"]
                if single_only:
                    # Standard single-vector SKU-level contrastive loss
                    loss = supcon_loss(z_s, y_sku, temperature=0.08)
                    ep_losses["total"].append(float(loss.item()))
                else:
                    # 1. z_series: Super-Class (cluster-level) loss for high Stage-1 recall
                    l_ser = supcon_loss(z_s, y_cl, temperature=0.10)

                    # 2. z_vol: SKU-level loss with ANTI-POISONING ROUTING!
                    # Mask out same-cluster pairs whose routing_type is type_microtext or flavor
                    same_cluster = y_cl.unsqueeze(0) == y_cl.unsqueeze(1)
                    diff_sku = y_sku.unsqueeze(0) != y_sku.unsqueeze(1)
                    is_poison_type = (y_rt == rt_micro) | (y_rt == rt_flavor)
                    poison_mask = same_cluster & diff_sku & (is_poison_type.unsqueeze(0) & is_poison_type.unsqueeze(1))
                    if args.mode == "b3_forced_resize":
                        # Forced-resize ablation intentionally drops anti-poisoning routing & AR letterbox
                        l_vol = supcon_loss(out["z_vol"], y_sku, temperature=0.08)
                    else:
                        l_vol = supcon_loss(out["z_vol"], y_sku, temperature=0.08, ignore_pair_mask=poison_mask)

                    # 3. Decorrelation loss ||Cov(z_series, z_vol)||_F^2
                    l_dec = decorrelation_loss(z_s, out["z_vol"])

                    # 4. Detail MaxSim InfoNCE across ALL fine-grained SKUs (handles MicroText + Flavor + AR!)
                    det_sim = maxsim_score_matrix(out["z_detail"], out["det_mask"], out["z_detail"], out["det_mask"])
                    l_det = patch_detail_infonce(det_sim, y_sku, temperature=0.07)

                    loss = l_ser + args.w_vol * l_vol + args.beta_decorr * l_dec + args.w_detail * l_det

                    if distiller is not None:
                        t_vec = distiller.extract_teacher_vec(xv)
                        s_proj = F.normalize(distiller.proj(out["z_vol"].float()), dim=-1)
                        l_dist = (1.0 - (s_proj * t_vec).sum(dim=-1)).mean()
                        loss = loss + args.w_distill * l_dist
                        ep_losses["distill"].append(float(l_dist.item()))

                    ep_losses["ser"].append(float(l_ser.item()))
                    ep_losses["vol"].append(float(l_vol.item()))
                    ep_losses["dec"].append(float(l_dec.item()))
                    ep_losses["det"].append(float(l_det.item()))
                    ep_losses["total"].append(float(loss.item()))

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(backbone_params + head_params, 2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(backbone_params + head_params, 2.0)
                optimizer.step()
            scheduler.step()

        msg = f"[{args.run_name}] Ep {epoch:02d}/{args.epochs} ({time.time()-t_start:.0f}s) | loss={np.mean(ep_losses['total']):.4f}"
        if not single_only:
            msg += (
                f" (ser={np.mean(ep_losses['ser']):.3f}, vol={np.mean(ep_losses['vol']):.3f}, "
                f"dec={np.mean(ep_losses['dec']):.3f}, det={np.mean(ep_losses['det']):.3f})"
            )
            if distiller is not None:
                msg += f" dist={np.mean(ep_losses['distill']):.3f}"
        print(msg, flush=True)
        history.append({"epoch": epoch, **{k: round(float(np.mean(v)), 5) for k, v in ep_losses.items()}})

        # Periodic dev evaluation
        if epoch in (args.epochs // 2, args.epochs) or epoch == args.epochs:
            model.eval()
            gf = extract_all_features(model, gallery_records, device, args.size, patch_size, force_resize_vol)
            df_ = extract_all_features(model, dev_records, device, args.size, patch_size, force_resize_vol)
            ds_sim = df_["z_series"] @ gf["z_series"].T
            if single_only:
                dev_acc = float(np.mean(np.array([g["sku_id"] for g in gallery_records])[np.argmax(ds_sim, axis=1)] == np.array([d["sku_id"] for d in dev_records]))) * 100.0
            else:
                dv_sim = df_["z_vol"] @ gf["z_vol"].T
                dd_sim = compute_maxsim_np(df_["z_detail"], df_["det_mask"], gf["z_detail"], gf["det_mask"], device)
                comb, _ = gated_rerank_scores(ds_sim, dv_sim, dd_sim, dev_sharp, top_k=20, w_vol=0.7, w_detail=0.7, delta=0.25, tau=0.05)
                dev_acc = float(np.mean(np.array([g["sku_id"] for g in gallery_records])[np.argmax(comb, axis=1)] == np.array([d["sku_id"] for d in dev_records]))) * 100.0
            print(f"  -> train-dev R@1 = {dev_acc:.2f}%", flush=True)
            if dev_acc >= best_dev:
                best_dev = dev_acc
                torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items() if not k.startswith("backbone.") or ".layer." in k or ".blocks." in k or "layernorm" in k or "norm" in k},
                            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                            "epoch": epoch, "dev_r1": dev_acc}, ckpt_dir / "best.pt")

    # Reload best weights (partial state dict onto existing model)
    ckpt = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()

    # Final Evaluation on val_crops.csv!
    print(f"\n[{args.run_name}] Final evaluation (best epoch={ckpt['epoch']}, dev_r1={ckpt['dev_r1']:.2f}%)...")
    g_ids = [r["sku_id"] for r in gallery_records]
    q_ids = [r["sku_id"] for r in val_records]
    d_ids = [r["sku_id"] for r in dev_records]

    gf = extract_all_features(model, gallery_records, device, args.size, patch_size, force_resize_vol)
    df_ = extract_all_features(model, dev_records, device, args.size, patch_size, force_resize_vol)
    vf = extract_all_features(model, val_records, device, args.size, patch_size, force_resize_vol)

    # Optional gallery prototype expansion with diffusion views
    if args.diff_dir is not None and args.diff_gallery_alpha > 0.0:
        a = args.diff_gallery_alpha
        for i, s in enumerate(skus):
            sid = s["sku_id"]
            dimgs = sorted((args.diff_dir / sid).glob("*.jpg")) + sorted((args.diff_dir / sid).glob("*.png"))
            if not dimgs:
                continue
            drec = [{"path": str(p), "sku_id": sid, "cluster_id": s["cluster_id"], "routing_type": s["routing_type"], "is_catalog": False} for p in dimgs]
            ef = extract_all_features(model, drec, device, args.size, patch_size, force_resize_vol)
            ps = ef["z_series"].mean(axis=0); ps /= max(np.linalg.norm(ps), 1e-8)
            gf["z_series"][i] = (1 - a) * gf["z_series"][i] + a * ps
            gf["z_series"][i] /= max(np.linalg.norm(gf["z_series"][i]), 1e-8)
            if "z_vol" in gf:
                pv = ef["z_vol"].mean(axis=0); pv /= max(np.linalg.norm(pv), 1e-8)
                gf["z_vol"][i] = (1 - a) * gf["z_vol"][i] + a * pv
                gf["z_vol"][i] /= max(np.linalg.norm(gf["z_vol"][i]), 1e-8)

    vs_sim = vf["z_series"] @ gf["z_series"].T
    if single_only:
        m = compute_retrieval_metrics(vs_sim, q_ids, g_ids, sku_meta)
        print_metrics_summary(args.run_name, m)
        save_metrics(m, metrics_dir / f"{args.run_name}.json", extra={"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "history": history, "train_sec": round(time.time() - t_start, 1)})
    else:
        ds_sim = df_["z_series"] @ gf["z_series"].T
        dv_sim = df_["z_vol"] @ gf["z_vol"].T
        dd_sim = compute_maxsim_np(df_["z_detail"], df_["det_mask"], gf["z_detail"], gf["det_mask"], device)

        vv_sim = vf["z_vol"] @ gf["z_vol"].T
        vd_sim = compute_maxsim_np(vf["z_detail"], vf["det_mask"], gf["z_detail"], gf["det_mask"], device)

        # Report Stage-1 only (z_series)
        m_s1 = compute_retrieval_metrics(vs_sim, q_ids, g_ids, sku_meta)
        print_metrics_summary(f"{args.run_name} [Stage 1 z_series only]", m_s1)

        # Report standalone z_vol & z_detail for interpretability
        m_vol = compute_retrieval_metrics(vv_sim, q_ids, g_ids, sku_meta)
        print_metrics_summary(f"{args.run_name} [z_vol only]", m_vol)
        m_det = compute_retrieval_metrics(vd_sim, q_ids, g_ids, sku_meta)
        print_metrics_summary(f"{args.run_name} [z_detail MaxSim only]", m_det)

        # Tune reranker ONLY on train-dev split!
        cfg_pure = tune_reranker_params(ds_sim, dv_sim, dd_sim, dev_sharp, d_ids, g_ids, top_k=20, use_scale=False)
        fin_pure, etas = gated_rerank_scores(
            vs_sim, vv_sim, vd_sim, val_sharp, top_k=20,
            w_vol=cfg_pure["w_vol"], w_detail=cfg_pure["w_detail"], delta=cfg_pure["delta"], tau=cfg_pure["tau"],
        )
        m_pure = compute_retrieval_metrics(fin_pure, q_ids, g_ids, sku_meta)
        print_metrics_summary(f"{args.run_name} [Full Gated Pure Visual]", m_pure)
        print(f"  Tuned pure visual reranker (on train-dev): {cfg_pure} | mean_eta={float(etas.mean()):.3f}")

        # With Scale Prior s_scale
        sp = ScalePrior().fit(scale_train_sids, scale_train_diags)
        d_scale = sp.score_matrix([r["bbox_diag"] for r in dev_records], g_ids)
        v_scale = sp.score_matrix([r["bbox_diag"] for r in val_records], g_ids)
        cfg_sc = tune_reranker_params(ds_sim, dv_sim, dd_sim, dev_sharp, d_ids, g_ids, s_scale=d_scale, top_k=20, use_scale=True)
        fin_sc, etas_sc = gated_rerank_scores(
            vs_sim, vv_sim, vd_sim, val_sharp, s_scale=v_scale, top_k=20,
            w_vol=cfg_sc["w_vol"], w_detail=cfg_sc["w_detail"], delta=cfg_sc["delta"], tau=cfg_sc["tau"], lam_scale=cfg_sc["lam_scale"],
        )
        m_sc = compute_retrieval_metrics(fin_sc, q_ids, g_ids, sku_meta)
        print_metrics_summary(f"{args.run_name} [Full Gated + Scale Prior]", m_sc)
        print(f"  Tuned +scale reranker (on train-dev): {cfg_sc}")

        extra = {
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "history": history,
            "train_sec": round(time.time() - t_start, 1),
            "stage1_only": m_s1,
            "vol_only": m_vol,
            "detail_only": m_det,
            "with_scale_prior": m_sc,
            "reranker_pure_cfg": cfg_pure,
            "reranker_scale_cfg": cfg_sc,
            "mean_eta_val": round(float(etas.mean()), 4),
            "eta_easy": round(float(etas[[i for i, q in enumerate(q_ids) if sku_meta[q]["slice"] == "easy"]].mean()), 4),
            "eta_volume": round(float(etas[[i for i, q in enumerate(q_ids) if sku_meta[q]["slice"] == "volume"]].mean()), 4),
            "eta_flavor": round(float(etas[[i for i, q in enumerate(q_ids) if sku_meta[q]["slice"] == "flavor"]].mean()), 4),
        }
        save_metrics(m_pure, metrics_dir / f"{args.run_name}.json", extra=extra)
        save_metrics(m_sc, metrics_dir / f"{args.run_name}_plus_scale.json", extra={"reranker_scale_cfg": cfg_sc, "train_sec": extra["train_sec"]})

    if args.save_feats:
        np.savez_compressed(
            ckpt_dir / "val_eval_arrays.npz",
            g_ids=np.array(g_ids), q_ids=np.array(q_ids),
            g_series=gf["z_series"], q_series=vf["z_series"],
            **(
                {"g_vol": gf["z_vol"], "q_vol": vf["z_vol"], "s_detail": vd_sim, "sharpness": val_sharp}
                if not single_only else {}
            ),
        )


if __name__ == "__main__":
    main()
