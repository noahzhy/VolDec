"""Train & Evaluate VolDec-V4 (2D AR-RoPE + Fourier-AR + SigLIP2 Text Aux + Latent JEPA).

Deployment guarantee:
  SigLIP 2 text encoder & JEPA predictor are mounted ONLY during training and are
  100% excluded from saved best.pt checkpoints -> ZERO text/JEPA latency at inference.

Supports:
  --scenario seen      : Full train_crops (~20/SKU) vs all val_crops (8,559 queries)
  --scenario oneshot   : 1 real train crop/SKU (+ 1 catalog + optional capped Diffusion)
  --scenario unseen40  : Holds out 20 Volume + 20 Flavor clusters completely from training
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voldec.data.sampler import TwinClusterBatchSampler
from voldec.data.transforms import (
    apply_controlled_homography_jitter,
    apply_vol_texture_dropout,
    boxes_to_letterbox_patch_mask,
    compute_vol_geo_map,
    erase_norm_boxes,
    extract_foreground_bbox,
    letterbox_with_meta,
    make_normalize,
    make_series_train_aug,
    make_series_train_aug_flavor_safe,
    make_vol_photometric_aug,
    make_vol_photometric_aug_flavor_safe,
)
from voldec.eval.metrics import compute_retrieval_metrics, print_metrics_summary, save_metrics
from voldec.models.diffusion_jepa_aux import DiffusionJEPADistillAux, FrozenDiffusionLatentTeacher
from voldec.models.dual_decoder_aux import (
    AppearanceDomainDecoder,
    FrozenMultiStepShelfTeacher,
    LatentShelfDomainDecoder,
    LocCaDetailDecoder,
)
from voldec.models.jepa_aux import LatentJEPAPredictor, sample_jepa_block_mask
from voldec.models.siglip2_aux import (
    DualGranularitySigLIP2Aux,
    SigLIP2TextAuxiliary,
    build_dual_granularity_prompts,
    build_sku_text_prompt,
)
from voldec.models.voldec_net import decorrelation_loss, linear_cka, maxsim_score_matrix, patch_detail_infonce, supcon_loss
from voldec.models.voldec_v4 import VolDecNetV4
from voldec.models.voldec_v4_siglip2 import VolDecNetV4SigLIP2
from voldec.rerank.gated_reranker import ScalePrior, gated_rerank_v4, tune_reranker_params_v4


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class VolDecV4Dataset(Dataset):
    def __init__(
        self,
        records: list,
        size: int = 384,
        patch_size: int = 16,
        is_train: bool = True,
        letterbox_fill: tuple = (128, 128, 128),
        homog_max_warp: float = 0.12,
        homog_max_rot: float = 6.0,
        homog_prob: float = 0.75,
        geo_meta_jitter: float = 0.025,
        sku_to_idx: dict | None = None,
        cluster_to_idx: dict | None = None,
        route_to_idx: dict | None = None,
        norm_mean: tuple = (0.485, 0.456, 0.406),
        norm_std: tuple = (0.229, 0.224, 0.225),
        vol_pure_geo: bool = False,
        flavor_hue_protect: bool = False,
        causal_boxes: dict | None = None,
        cf_prob: float = 0.0,
        cf_spec_only: bool = False,
        cf_need_ser: bool = True,
    ):
        self.records = records
        self.size = size
        self.patch_size = patch_size
        self.is_train = is_train
        self.letterbox_fill = letterbox_fill
        self.homog_max_warp = homog_max_warp
        self.homog_max_rot = homog_max_rot
        self.homog_prob = homog_prob
        self.geo_meta_jitter = geo_meta_jitter
        self.sku_to_idx = sku_to_idx or {}
        self.cluster_to_idx = cluster_to_idx or {}
        self.route_to_idx = route_to_idx or {}
        self.vol_pure_geo = bool(vol_pure_geo)
        self.flavor_hue_protect = bool(flavor_hue_protect)
        self.causal_boxes = causal_boxes or {}
        self.cf_prob = float(cf_prob)
        self.cf_spec_only = bool(cf_spec_only)
        self.cf_need_ser = bool(cf_need_ser)

        self.norm = make_normalize(mean=norm_mean, std=norm_std)
        self.series_aug = make_series_train_aug(size, mean=norm_mean, std=norm_std) if is_train else None
        self.series_aug_flavor = make_series_train_aug_flavor_safe(size, mean=norm_mean, std=norm_std) if is_train else None
        self.photo_aug = make_vol_photometric_aug() if is_train else None
        self.photo_aug_flavor = make_vol_photometric_aug_flavor_safe() if is_train else None

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        img = Image.open(r["path"]).convert("RGB")
        is_cat = bool(r.get("is_catalog", False))
        is_flavor = (r.get("routing_type") == "flavor")
        use_hue_safe = self.is_train and self.flavor_hue_protect and is_flavor
        ser_aug = self.series_aug_flavor if use_hue_safe else self.series_aug
        ph_aug = self.photo_aug_flavor if use_hue_safe else self.photo_aug

        # 1. z_series input (square Resize) — record torch RNG state only if computing x_series_cf
        need_cf_rng = self.is_train and bool(self.causal_boxes) and self.cf_prob > 0.0
        if need_cf_rng and self.cf_need_ser:
            ser_torch_state = torch.get_rng_state()
        else:
            ser_torch_state = None
        x_ser = ser_aug(img) if self.is_train else self.norm(img.resize((self.size, self.size), Image.BICUBIC))

        # 2. z_detail input (strict crisp full-color Letterbox with neutral gray fill)
        img_det = ph_aug(img) if (self.is_train and ph_aug is not None) else img
        canvas_det, geo_meta, patch_mask, px_mask_det = letterbox_with_meta(
            img_det, size=self.size, fill=self.letterbox_fill, patch_size=self.patch_size,
            tight_white=is_cat, return_pixel_mask=True,
        )
        x_det = self.norm(canvas_det)

        # 3. z_vol input: Homography Jitter (+ optional Pure-Geo contour stem & z_vol-ONLY texture dropout)
        # Apply ph_aug BEFORE homography so CF erasure on img_det guarantees 0.0000 pixel diff outside spec_boxes!
        do_homog = self.is_train and self.homog_max_warp > 0.0 and random.random() < self.homog_prob
        h_seed = random.randint(0, 2**31 - 1) if do_homog else 0
        if self.vol_pure_geo:
            if do_homog:
                img_v = apply_controlled_homography_jitter(
                    img_det, max_warp=self.homog_max_warp, max_rot_deg=self.homog_max_rot,
                    rng=np.random.default_rng(h_seed),
                )
                canvas_vol, _, _, px_mask_v = letterbox_with_meta(
                    img_v, size=self.size, fill=self.letterbox_fill, patch_size=self.patch_size,
                    tight_white=is_cat, return_pixel_mask=True,
                )
            else:
                canvas_vol = canvas_det
                px_mask_v = px_mask_det
            # Compute 2-ch silhouette+Sobel contour map & clean teacher input BEFORE texture dropout!
            vol_geo_map = compute_vol_geo_map(canvas_vol, px_mask_v)
            x_vol_clean = self.norm(canvas_vol)
            if self.is_train:
                canvas_vol_drop = apply_vol_texture_dropout(canvas_vol, px_mask_v, gray_prob=0.75, drop_prob=0.70)
                x_vol = self.norm(canvas_vol_drop)
                has_sep = True  # NEVER leak grayscale/dropout into x_detail!
            else:
                x_vol = x_vol_clean
                has_sep = False
        else:
            vol_geo_map = np.zeros((1,), dtype=np.float32)
            if do_homog:
                img_v = apply_controlled_homography_jitter(
                    img_det, max_warp=self.homog_max_warp, max_rot_deg=self.homog_max_rot,
                    rng=np.random.default_rng(h_seed),
                )
                canvas_vol, _, _ = letterbox_with_meta(
                    img_v, size=self.size, fill=self.letterbox_fill, patch_size=self.patch_size, tight_white=is_cat
                )
                x_vol = self.norm(canvas_vol)
                has_sep = True
            else:
                x_vol = x_det
                has_sep = False
            x_vol_clean = x_vol

        # 4. Counterfactual erased pair (x_ser_cf, x_vol_cf) & causal_patch_mask (train-only!)
        grid = self.size // self.patch_size
        causal_pm = np.zeros((grid, grid), dtype=bool)
        has_cf = 0
        x_ser_cf = x_ser
        x_vol_cf = x_vol
        if self.is_train and self.causal_boxes:
            entry = self.causal_boxes.get(r["sku_id"], {})
            if is_cat:
                cat_name = Path(r["path"]).name
                sb = entry.get("per_cat_spec_boxes", {}).get(cat_name, entry.get("spec_boxes", []))
            else:
                sb = entry.get("spec_boxes", [])
            fb = entry.get("flavor_boxes", [])
            jepa_boxes = list(sb) + list(fb)
            cf_boxes = list(sb) if self.cf_spec_only else jepa_boxes
            fg_bb = extract_foreground_bbox(img) if (is_cat and (jepa_boxes or cf_boxes)) else None
            if jepa_boxes:
                causal_pm = boxes_to_letterbox_patch_mask(
                    img.size, jepa_boxes, is_catalog=is_cat, fg_bbox=fg_bb, size=self.size, patch_size=self.patch_size
                )
            if cf_boxes and self.cf_prob > 0.0 and random.random() < self.cf_prob:
                if self.cf_need_ser and ser_torch_state is not None:
                    img_cf_raw = erase_norm_boxes(img, cf_boxes, is_catalog=is_cat, fg_bbox=fg_bb, ring_pad=4)
                    with torch.random.fork_rng(devices=[]):
                        torch.set_rng_state(ser_torch_state)
                        x_ser_cf = ser_aug(img_cf_raw)
                # Erase AFTER ph_aug so contrast/brightness mean never shifts outside cf_boxes!
                img_v_base_cf = erase_norm_boxes(img_det, cf_boxes, is_catalog=is_cat, fg_bbox=fg_bb, ring_pad=4)
                img_v_cf = apply_controlled_homography_jitter(
                    img_v_base_cf, max_warp=self.homog_max_warp, max_rot_deg=self.homog_max_rot,
                    rng=np.random.default_rng(h_seed),
                ) if do_homog else img_v_base_cf
                canvas_v_cf, _, _ = letterbox_with_meta(
                    img_v_cf, size=self.size, fill=self.letterbox_fill, patch_size=self.patch_size, tight_white=is_cat
                )
                x_vol_cf = self.norm(canvas_v_cf)
                has_cf = 1

        # Mild synthetic jitter on training geo_meta[0] so the 224-d AR-RoPE visual trunk stays sharp
        if self.is_train and self.geo_meta_jitter > 0.0:
            gm = geo_meta.copy()
            gm[0] = float(np.clip(gm[0] + random.uniform(-self.geo_meta_jitter, self.geo_meta_jitter), -2.5, 2.5))
        else:
            gm = geo_meta

        out = {
            "x_series": x_ser,
            "x_vol": x_vol,
            "x_vol_clean": x_vol_clean,
            "x_detail": x_det if has_sep else x_vol,
            "vol_geo_map": torch.from_numpy(vol_geo_map),
            "causal_patch_mask": torch.from_numpy(causal_pm),
            "x_series_cf": x_ser_cf,
            "x_vol_cf": x_vol_cf,
            "has_cf": has_cf,
            "geo_meta": torch.from_numpy(gm),
            "patch_mask": torch.from_numpy(patch_mask),
            "is_catalog": int(is_cat),
        }
        if self.sku_to_idx:
            out["sku_label"] = self.sku_to_idx[r["sku_id"]]
            out["cluster_label"] = self.cluster_to_idx[r["cluster_id"]]
            out["route_label"] = self.route_to_idx[r["routing_type"]]
        return out


@torch.inference_mode()
def extract_features_v4(
    model,
    records: list,
    device,
    size: int = 384,
    patch_size: int = 16,
    letterbox_fill: tuple = (128, 128, 128),
    batch_size: int = 32,
    norm_mean: tuple = (0.485, 0.456, 0.406),
    norm_std: tuple = (0.229, 0.224, 0.225),
):
    use_vgm = bool(getattr(model, "use_contour_stem", False))
    ds = VolDecV4Dataset(
        records, size=size, patch_size=patch_size, is_train=False,
        letterbox_fill=letterbox_fill, norm_mean=norm_mean, norm_std=norm_std,
        vol_pure_geo=use_vgm,
    )
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=6, pin_memory=True)
    zs, zv, zd, dm = [], [], [], []
    amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    for batch in dl:
        xs = batch["x_series"].to(device, non_blocking=True)
        xv = batch["x_vol"].to(device, non_blocking=True)
        gm = batch["geo_meta"].to(device, non_blocking=True)
        pm = batch["patch_mask"].to(device, non_blocking=True)
        vgm = batch["vol_geo_map"].to(device, non_blocking=True) if use_vgm else None
        with torch.amp.autocast("cuda", dtype=amp):
            out = model(xs, xv, pm, gm, x_detail=None, vol_geo_map=vgm)
        zs.append(out["z_series"].float().cpu().numpy())
        zv.append(out["z_vol"].float().cpu().numpy())
        zd.append(out["z_detail"].float().cpu().numpy())
        dm.append(out["det_mask"].float().cpu().numpy())
    return {
        "z_series": np.concatenate(zs, axis=0),
        "z_vol": np.concatenate(zv, axis=0),
        "z_detail": np.concatenate(zd, axis=0),
        "det_mask": np.concatenate(dm, axis=0),
    }


def compute_maxsim_chunked(q_det, q_mask, g_det, g_mask, device, chunk=128):
    g_d = torch.from_numpy(g_det).to(device, dtype=torch.float16)
    g_m = torch.from_numpy(g_mask).to(device, dtype=torch.float16)
    Ng = g_d.shape[0]
    g_invalid = (g_m <= 0.5).unsqueeze(0).unsqueeze(2)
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
                mx = sim.max(dim=-1).values
                sc = (mx * qm.unsqueeze(1)).sum(dim=-1) / denom
                row_parts.append(sc.float().cpu().numpy())
            outs.append(np.concatenate(row_parts, axis=1))
    return np.concatenate(outs, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/datadrive/haoyu/VolDec"))
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--scenario", choices=["seen", "oneshot", "unseen40", "unseen_subset", "zeroshot200", "oneshot200", "zeroshot_unseen40", "oneshot_unseen40"], default="seen")
    ap.add_argument("--backbone-type", choices=["dinov3", "siglip2"], default="dinov3")
    ap.add_argument("--backbone", default="/datadrive/haoyu/VolDec/models/Cat2Real-DINOv3-384")
    ap.add_argument("--siglip-dir", default="/datadrive/haoyu/VolDec/models/siglip2-base-patch16-224")
    ap.add_argument("--init-from", type=Path, default=None, help="Optional warm-start inference checkpoint (best.pt)")
    ap.add_argument("--subset-json", type=Path, default=None, help="Optional JSON containing sku_ids list for cold-start subsets")
    ap.add_argument("--metrics-subdir", default="v4")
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
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--lambda-siglip", type=float, default=0.4)
    ap.add_argument("--lambda-jepa", type=float, default=0.5)
    ap.add_argument("--lambda-diff-jepa", type=float, default=0.0, help="Weight for frozen Diffusion U-Net latent D-JEPA distillation")
    ap.add_argument("--diff-ckpt", type=Path, default=Path("/datadrive/haoyu/VolDec/results/1k/diffusion_full1k_384/fit/refiner_384.pt"))
    ap.add_argument("--diff-weights", type=Path, default=Path("/datadrive/haoyu/VolDec/third_party/train-product-diffusion/assets/weights"))
    ap.add_argument("--diff-input-size", type=int, default=384, help="Input resolution for frozen Diffusion U-Net teacher (192 or 384)")
    ap.add_argument("--lambda-dec1", type=float, default=0.0, help="Weight for Dual-Decoder 1 (multi-step latent shelf domain-shift decoder on z_vol)")
    ap.add_argument("--lambda-app", type=float, default=0.0, help="Weight for AppearanceDomainDecoder (4-step/2-step shelf global+style stats on z_series)")
    ap.add_argument("--lambda-dec2", type=float, default=0.0, help="Weight for Dual-Decoder 2 (LocCa micro-text & flavor localization decoder on z_detail)")
    ap.add_argument("--dec2-no-ce", action="store_true", help="Disable closed-vocab CE in LocCaDetailDecoder (open-set Sigmoid alignment only)")
    ap.add_argument("--unlock-shallow-ln-bias", action="store_true", help="Unlocked-V2: unfreeze shallow ViT LayerNorm & Linear bias params")
    ap.add_argument("--shallow-layers", type=int, default=12, help="Number of shallow ViT blocks to unlock LN/Bias")
    ap.add_argument("--lr-shallow", type=float, default=0.0, help="LR for unlocked shallow LN/Bias (0 -> 0.5 * lr_lora)")
    ap.add_argument("--vol-pure-geo", action="store_true", help="Exp_Vol_PureGeo: 2-ch silhouette+Sobel stem + z_vol-ONLY grayscale & interior texture dropout")
    ap.add_argument("--lambda-replay", type=float, default=0.0, help="Exp_Flavor_Replay: weight for Zero-Shot Feature Replay cosine loss on z_series (0 VRAM via bypass)")
    ap.add_argument("--flavor-hue-protect", action="store_true", help="Exp_Flavor_Replay: zero hue/saturation jitter on flavor SKUs")
    ap.add_argument("--lora-weight-decay", type=float, default=-1.0, help="Optional explicit weight decay override for LoRA params (-1 -> use --weight-decay)")
    ap.add_argument("--eval-scale-prior", action="store_true", help="Evaluate ScalePrior s_scale(q,g) fitted strictly on fit_slice real crops")
    ap.add_argument("--causal-boxes-json", type=Path, default=None, help="Offline catalog causal boxes JSON (spec_boxes + flavor_boxes)")
    ap.add_argument("--cf-prob", type=float, default=0.5, help="Probability of generating counterfactual erased pair per sample")
    ap.add_argument("--cf-spec-only", action="store_true", help="Exp_Causal_CF_Lite: erase ONLY spec_boxes for x_cf (keep flavor_boxes for causal_jepa only)")
    ap.add_argument("--lambda-cf-vol", type=float, default=0.0, help="Weight for counterfactual invariance loss 1-cos(z_vol(x), z_vol(x_cf))")
    ap.add_argument("--lambda-cf-ser", type=float, default=0.0, help="Weight for counterfactual invariance loss 1-cos(z_series(x), z_series(x_cf))")
    ap.add_argument("--causal-jepa", action="store_true", help="Prioritize causal spec/flavor boxes as JEPA target masks")
    ap.add_argument("--dual-gran-siglip", action="store_true", help="Use DualGranularitySigLIP2Aux (macro z_series + diff z_detail, ZERO grad to z_vol)")
    ap.add_argument("--branch-lora", action="store_true", help="Split last-N LoRA into independent series/vol/detail adapters")
    ap.add_argument("--branch-lora-rank", type=int, default=8, help="Rank per branch adapter when --branch-lora is enabled")
    ap.add_argument("--lambda-vol", type=float, default=1.0)
    ap.add_argument("--lambda-detail", type=float, default=1.0)
    ap.add_argument("--beta-decorr", type=float, default=0.25)
    ap.add_argument("--ar-alpha", type=float, default=0.08)
    ap.add_argument("--homog-max-warp", type=float, default=0.12)
    ap.add_argument("--letterbox-fill", type=int, default=128)
    ap.add_argument("--diff-dir", type=Path, default=None)
    ap.add_argument("--diff-max-per-sku", type=int, default=2)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--default-w1", type=float, default=0.25)
    ap.add_argument("--default-w2", type=float, default=0.75)
    ap.add_argument("--default-tau", type=float, default=0.06)
    ap.add_argument("--default-beta", type=float, default=0.06)
    ap.add_argument("--unseen-dev", action="store_true", help="Carve 15% train-dev strictly from SEEN clusters in unseen40 scenario")
    ap.add_argument("--save-feats", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    # OmniSKU-120K DDP Stage 2 extensions (backward-compatible; unused on mvp1000)
    ap.add_argument("--omnisku-dir", type=Path, default=None, help="Enable OmniSKU-120K Stage 2 DDP pipeline")
    ap.add_argument("--stage1-ckpt", type=Path, default=None, help="Stage 1 unfrozen backbone checkpoint (stage1_best.pt)")
    ap.add_argument("--text-embeds-pt", type=Path, default=None, help="Precomputed offline bilingual text embeds cache")
    ap.add_argument("--omnisku-out-dir", type=Path, default=Path("/datadrive/haoyu/VolDec/results/omnisku120k/checkpoints"))
    ap.add_argument("--omnisku-metrics-dir", type=Path, default=Path("/datadrive/haoyu/VolDec/results/omnisku120k/metrics"))
    ap.add_argument("--twin-skus-per-gpu", type=int, default=9)
    ap.add_argument("--easy-skus-per-gpu", type=int, default=3)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--monitor-queries", type=int, default=8000)
    ap.add_argument("--monitor-gallery-min", type=int, default=12000)
    ap.add_argument("--tight-crop-pad-frac", type=float, default=0.03)
    ap.add_argument("--rot90-prob", type=float, default=0.0, help="Low-prob ±90 deg aug STRICTLY on z_series real crops")
    ap.add_argument("--wide-crop-prob", type=float, default=0.0, help="Low-prob wide crop aug STRICTLY on z_series real crops")
    ap.add_argument("--blur-scores-json", type=Path, default=None, help="Offline Stage 2 training real-crop blur scores JSON")
    ap.add_argument("--blur-filter-pct", type=float, default=0.0, help="Drop bottom-P fraction of blurriest Stage 2 train real crops (e.g. 0.12)")
    ap.add_argument("--blur-filter-vol-pct", type=float, default=-1.0, help="Override blur drop fraction for Volume/type_microtext slices (-1 -> use --blur-filter-pct)")
    ap.add_argument("--smoke-subset", action="store_true")
    args = ap.parse_args()

    if args.omnisku_dir is not None:
        from voldec.train_stage2_omnisku import run_omnisku_stage2_ddp
        run_omnisku_stage2_ddp(args)
        return

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    fill_rgb = (args.letterbox_fill, args.letterbox_fill, args.letterbox_fill)
    data_dir = args.root / "data" / "mvp1000"
    out_root = args.root / "results" / "1k"
    ckpt_dir = out_root / "checkpoints" / args.run_name
    metrics_dir = out_root / "metrics" / args.metrics_subdir / ("stress" if args.scenario != "seen" else "")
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
    if args.scenario in ("unseen40", "zeroshot_unseen40", "oneshot_unseen40"):
        with open(data_dir / "unseen_40_clusters.json") as f:
            unseen_set = set(json.load(f)["unseen_clusters"])

    subset_ids = None
    if args.scenario in ("zeroshot200", "oneshot200", "unseen_subset"):
        sj = args.subset_json if args.subset_json is not None else (data_dir / "coldstart_200_skus.json")
        with open(sj, encoding="utf-8") as f:
            subset_ids = set(json.load(f)["sku_ids"])
    elif args.subset_json is not None:
        with open(args.subset_json, encoding="utf-8") as f:
            subset_ids = set(json.load(f)["sku_ids"])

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
        if args.scenario in ("zeroshot_unseen40", "oneshot_unseen40") and cid not in unseen_set:
            continue
        if args.scenario == "unseen_subset" and sid in subset_ids:
            continue
        if args.scenario != "unseen_subset" and subset_ids is not None and sid not in subset_ids:
            continue
        train_sku_ids.append(sid)
        cats = sorted((data_dir / "catalog" / sid).glob("cat_*.jpg"))
        n_cats = 1 if args.scenario in ("oneshot", "zeroshot200", "oneshot200", "zeroshot_unseen40", "oneshot_unseen40") else 2
        for cp in cats[:n_cats]:
            fit_records.append({"path": str(cp), "sku_id": sid, "cluster_id": cid, "routing_type": rt, "is_catalog": True})

        crops = list(by_sku_tr[sid])
        rng.shuffle(crops)
        if args.scenario in ("zeroshot200", "zeroshot_unseen40"):
            fit_slice = []
            dev_slice = []
        elif args.scenario in ("oneshot", "oneshot200", "oneshot_unseen40"):
            fit_slice = crops[:1]
            dev_slice = []
        else:
            use_dev = (args.scenario == "seen") or (args.scenario in ("unseen40", "unseen_subset") and args.unseen_dev)
            n_dev = max(1, int(0.15 * len(crops))) if use_dev else 0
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

        if args.diff_dir is not None and args.diff_max_per_sku > 0:
            dimgs = sorted((args.diff_dir / sid).glob("*.jpg"))
            for dp in dimgs[: args.diff_max_per_sku]:
                fit_records.append({"path": str(dp), "sku_id": sid, "cluster_id": cid, "routing_type": rt, "is_catalog": False, "is_synth": True})

    gallery_records = [
        {"path": s["primary_catalog_path"], "sku_id": s["sku_id"], "cluster_id": s["cluster_id"], "routing_type": s["routing_type"], "is_catalog": True}
        for s in skus
    ]
    if args.scenario in ("unseen40", "zeroshot_unseen40", "oneshot_unseen40"):
        eval_va = [r for r in va_crops if sku_meta[r["product_id"]]["cluster_id"] in unseen_set]
    elif subset_ids is not None:
        eval_va = [r for r in va_crops if r["product_id"] in subset_ids]
    else:
        eval_va = list(va_crops)
    val_records = [
        {
            "path": r["local_path"], "sku_id": r["product_id"], "cluster_id": r["cluster_id"],
            "routing_type": sku_meta[r["product_id"]]["routing_type"], "is_catalog": False,
            "bbox_diag": float(r["bbox_diag"]) if r.get("bbox_diag") else 0.0,
        }
        for r in eval_va
    ]

    # Hard purity guard: NEVER allow synthetic diffusion images into gallery or validation sets!
    assert all("diffusion" not in r["path"].lower() for r in gallery_records), "Synthetic image leaked into gallery!"
    assert all("diffusion" not in r["path"].lower() for r in val_records), "Synthetic image leaked into val!"

    sorted_train_skus = sorted(set(train_sku_ids))
    if args.scenario == "unseen_subset":
        assert subset_ids is not None and set(sorted_train_skus).isdisjoint(subset_ids), "unseen_subset leaked target SKUs into training!"
    sku_to_idx = {s: i for i, s in enumerate(sorted_train_skus)}
    cluster_to_idx = {c: i for i, c in enumerate(sorted({sku_meta[s]["cluster_id"] for s in sorted_train_skus}))}
    route_names = ["easy", "flavor", "type_ar", "type_microtext"]
    route_to_idx = {r: i for i, r in enumerate(route_names)}

    is_siglip_bb = (args.backbone_type == "siglip2")
    norm_mean = (0.5, 0.5, 0.5) if is_siglip_bb else (0.485, 0.456, 0.406)
    norm_std = (0.5, 0.5, 0.5) if is_siglip_bb else (0.229, 0.224, 0.225)
    print(
        f"[{args.run_name}] V4({args.backbone_type}) scenario={args.scenario} λ_siglip={args.lambda_siglip}(dg={args.dual_gran_siglip}) λ_jepa={args.lambda_jepa}(causal={args.causal_jepa}) "
        f"λ_diff_jepa={args.lambda_diff_jepa}(sz={args.diff_input_size}) λ_dec1={args.lambda_dec1} λ_app={args.lambda_app} λ_dec2={args.lambda_dec2}(ce={not args.dec2_no_ce}) "
        f"cf_v={args.lambda_cf_vol} cf_s={args.lambda_cf_ser} cf_spec={args.cf_spec_only} blora={args.branch_lora}(r={args.branch_lora_rank}) cov={args.beta_decorr} "
        f"pure_geo={args.vol_pure_geo} λ_replay={args.lambda_replay} hue_safe={args.flavor_hue_protect} lora_wd={args.lora_weight_decay} "
        f"shallow={args.unlock_shallow_ln_bias}({args.shallow_layers}) ar_alpha={args.ar_alpha} homog={args.homog_max_warp} fill={args.letterbox_fill} "
        f"diff={args.diff_dir.name if args.diff_dir else 'None'}(max={args.diff_max_per_sku}) "
        f"init={args.init_from.parent.name if args.init_from else 'None'} "
        f"skus={len(sorted_train_skus)} fit={len(fit_records)} dev={len(dev_records)} val={len(val_records)} device={device}",
        flush=True,
    )

    if is_siglip_bb:
        model = VolDecNetV4SigLIP2(
            backbone_name=args.backbone,
            lora_last_n=args.lora_last_n,
            lora_rank=args.lora_rank,
            ar_alpha=args.ar_alpha,
            use_ar_meta=True,
            unlock_shallow_ln_bias=args.unlock_shallow_ln_bias,
            shallow_layers=args.shallow_layers,
            use_contour_stem=args.vol_pure_geo,
            branch_lora=args.branch_lora,
            branch_lora_rank=args.branch_lora_rank,
        ).to(device)
        arch_tag = "voldec_v4_siglip2"
    else:
        model = VolDecNetV4(
            backbone_name=args.backbone,
            lora_last_n=args.lora_last_n,
            lora_rank=args.lora_rank,
            ar_alpha=args.ar_alpha,
            use_ar_meta=True,
        ).to(device)
        arch_tag = "voldec_v4"

    if args.init_from is not None:
        ck_init = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(ck_init["trainable"])
        print(f"[{args.run_name}] Warm-started trainable inference weights from {args.init_from}", flush=True)

    n_train_enc = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{args.run_name}] Inference encoder trainable params: {n_train_enc/1e6:.3f}M (0 text / 0 JEPA / 0 diff params)", flush=True)

    # Training-only auxiliary modules (NEVER saved into inference best.pt!)
    siglip_aux = None
    if args.lambda_siglip > 0.0:
        if args.dual_gran_siglip:
            m_prompts, d_prompts = build_dual_granularity_prompts(sorted_train_skus, sku_meta)
            print(f"[{args.run_name}] Mounting DualGranularitySigLIP2Aux on {len(sorted_train_skus)} SKUs (ZERO grad to z_vol! sample diff='{d_prompts[0][:60]}')...", flush=True)
            siglip_aux = DualGranularitySigLIP2Aux(
                model_dir=args.siglip_dir,
                macro_prompts=m_prompts,
                diff_prompts=d_prompts,
                device=device,
                series_dim=model.series_dim,
                detail_dim=model.detail_dim,
                twin_weight=4.0,
            ).to(device)
        else:
            sku_prompts = [build_sku_text_prompt(sku_meta[s]["sku_name"]) for s in sorted_train_skus]
            print(f"[{args.run_name}] Encoding {len(sku_prompts)} SKU prompts via SigLIP 2 (direct_series={is_siglip_bb}, sample: '{sku_prompts[0][:80]}')...", flush=True)
            siglip_aux = SigLIP2TextAuxiliary(
                model_dir=args.siglip_dir,
                sku_prompts=sku_prompts,
                device=device,
                series_dim=model.series_dim,
                vol_dim=model.vol_dim,
                detail_dim=model.detail_dim,
                twin_weight=3.0,
                direct_series_align=is_siglip_bb,
            ).to(device)

    jepa_aux = None
    if args.lambda_jepa > 0.0:
        jepa_aux = LatentJEPAPredictor(
            in_dim=model.hidden_dim,
            pred_dim=384,
            depth=2,
            heads=6,
            grid=args.size // model.patch_size,
            ema_decay=0.996,
        ).to(device)

    diff_teacher = None
    diff_aux = None
    shelf_teacher = None
    dec1_aux = None
    app_dec = None

    need_multi_teacher = (args.lambda_dec1 > 0.0) or (args.lambda_app > 0.0)
    if need_multi_teacher:
        print(f"[{args.run_name}] Mounting shared FrozenMultiStepShelfTeacher(sz={args.diff_input_size}, ckpt={args.diff_ckpt.name}, 4-step cat / 2-step real, NO RGB!)", flush=True)
        shelf_teacher = FrozenMultiStepShelfTeacher(
            checkpoint_path=args.diff_ckpt,
            weights_dir=args.diff_weights,
            grid=args.size // model.patch_size,
            input_size=args.diff_input_size,
            micro_batch=12,
        ).to(device).eval()

    if args.lambda_diff_jepa > 0.0:
        if shelf_teacher is None:
            print(f"[{args.run_name}] Mounting FrozenDiffusionLatentTeacher(sz={args.diff_input_size}) from {args.diff_ckpt} (NO synthetic RGB gen!)", flush=True)
            diff_teacher = FrozenDiffusionLatentTeacher(
                checkpoint_path=args.diff_ckpt,
                weights_dir=args.diff_weights,
                grid=args.size // model.patch_size,
                timesteps=(150, 230, 300),
                input_size=args.diff_input_size,
                micro_batch=16,
            ).to(device).eval()
            td_dim = diff_teacher.teacher_dim
        else:
            print(f"[{args.run_name}] Reusing shared FrozenMultiStepShelfTeacher for 1-step z_vol D-JEPA (zero duplicate VRAM!)", flush=True)
            td_dim = shelf_teacher.teacher_dim
        diff_aux = DiffusionJEPADistillAux(
            route_to_idx=route_to_idx,
            vol_grid_dim=256,
            jepa_pred_dim=384,
            teacher_dim=td_dim,
            jepa_weight=0.5 if jepa_aux is not None else 0.0,
        ).to(device)

    if args.lambda_dec1 > 0.0:
        dec1_aux = LatentShelfDomainDecoder(
            route_to_idx=route_to_idx,
            in_dim=256,
            teacher_dim=shelf_teacher.teacher_dim,
            grid=args.size // model.patch_size,
            num_contexts=shelf_teacher.num_contexts,
            mask_ratio=0.25,
        ).to(device)

    if args.lambda_app > 0.0:
        print(f"[{args.run_name}] Mounting AppearanceDomainDecoder on z_series (4-step cat / 2-step real global+style stats, flavor=1.2/easy=1.0)", flush=True)
        app_dec = AppearanceDomainDecoder(
            route_to_idx=route_to_idx,
            series_dim=model.series_dim,
            teacher_dim=shelf_teacher.teacher_dim,
            num_contexts=shelf_teacher.num_contexts,
        ).to(device)

    dec2_aux = None
    if args.lambda_dec2 > 0.0:
        print(f"[{args.run_name}] Mounting Dual-Decoder 2: LocCaDetailDecoder(use_ce={not args.dec2_no_ce}) on {len(sorted_train_skus)} SKUs (train-only!)", flush=True)
        dec2_aux = LocCaDetailDecoder(
            model_dir=args.siglip_dir,
            sorted_train_skus=sorted_train_skus,
            sku_meta=sku_meta,
            route_to_idx=route_to_idx,
            device=device,
            raw_dim=model.hidden_dim,
            detail_dim=model.detail_dim,
            use_ce=(not args.dec2_no_ce),
        ).to(device)
        print(f"[{args.run_name}]   LocCa vocab_size={dec2_aux.vocab_size}, text_dim={dec2_aux.text_dim}", flush=True)

    # Strict train-only anti-leakage filter for offline catalog causal boxes
    train_causal_boxes = None
    if args.causal_boxes_json is not None and (args.causal_jepa or args.lambda_cf_vol > 0.0 or args.lambda_cf_ser > 0.0):
        all_cb = json.loads(args.causal_boxes_json.read_text(encoding="utf-8"))["boxes"]
        allowed_set = set(sorted_train_skus)
        train_causal_boxes = {sid: all_cb[sid] for sid in sorted_train_skus if sid in all_cb}
        assert set(train_causal_boxes.keys()).issubset(allowed_set), "Causal boxes leaked non-train SKU!"
        print(f"[{args.run_name}] Loaded causal boxes strictly for {len(train_causal_boxes)}/{len(sorted_train_skus)} train SKUs (cf_prob={args.cf_prob}, cf_spec_only={args.cf_spec_only}, causal_jepa={args.causal_jepa})", flush=True)

    ds = VolDecV4Dataset(
        fit_records, size=args.size, patch_size=model.patch_size, is_train=True,
        letterbox_fill=fill_rgb, homog_max_warp=args.homog_max_warp,
        sku_to_idx=sku_to_idx, cluster_to_idx=cluster_to_idx, route_to_idx=route_to_idx,
        norm_mean=norm_mean, norm_std=norm_std,
        vol_pure_geo=args.vol_pure_geo,
        flavor_hue_protect=args.flavor_hue_protect,
        causal_boxes=train_causal_boxes,
        cf_prob=args.cf_prob if (args.lambda_cf_vol > 0.0 or args.lambda_cf_ser > 0.0) else 0.0,
        cf_spec_only=args.cf_spec_only,
        cf_need_ser=(args.lambda_cf_ser > 0.0),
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

    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.") and "lora_" in n]
    shallow_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.") and "lora_" not in n]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
    aux_params = []
    for aux_mod in (siglip_aux, jepa_aux, diff_aux, dec1_aux, app_dec, dec2_aux):
        if aux_mod is not None:
            aux_params.extend([p for p in aux_mod.parameters() if p.requires_grad])

    lora_wd = args.lora_weight_decay if args.lora_weight_decay >= 0.0 else args.weight_decay
    param_groups = [
        {"params": lora_params, "lr": args.lr_lora, "weight_decay": lora_wd},
        {"params": head_params, "lr": args.lr_head, "weight_decay": args.weight_decay},
    ]
    if shallow_params:
        lr_sh = args.lr_shallow if args.lr_shallow > 0.0 else (0.5 * args.lr_lora)
        print(f"[{args.run_name}] Unlocked shallow LN/Bias params: {sum(p.numel() for p in shallow_params)/1e3:.1f}K (lr={lr_sh:.2e}, wd=0.0)", flush=True)
        param_groups.append({"params": shallow_params, "lr": lr_sh, "weight_decay": 0.0})
    if aux_params:
        param_groups.append({"params": aux_params, "lr": args.lr_head, "weight_decay": args.weight_decay})

    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * args.batches_per_epoch)
    amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    rt_micro = route_to_idx["type_microtext"]
    rt_flav = route_to_idx["flavor"]
    all_grad_params = lora_params + shallow_params + head_params + aux_params

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    history = []
    for ep in range(1, args.epochs + 1):
        model.train()
        if siglip_aux is not None:
            siglip_aux.train()
        if jepa_aux is not None:
            jepa_aux.train()
        if diff_aux is not None:
            diff_aux.train()
        if diff_teacher is not None:
            diff_teacher.eval()
        if dec1_aux is not None:
            dec1_aux.train()
        if app_dec is not None:
            app_dec.train()
        if shelf_teacher is not None:
            shelf_teacher.eval()
        if dec2_aux is not None:
            dec2_aux.train()
        sampler.set_epoch(ep)
        ep_l = defaultdict(list)

        for batch in dl:
            xs = batch["x_series"].to(device, non_blocking=True)
            xv = batch["x_vol"].to(device, non_blocking=True)
            xv_clean = batch["x_vol_clean"].to(device, non_blocking=True)
            xd = batch["x_detail"].to(device, non_blocking=True)
            vgm = batch["vol_geo_map"].to(device, non_blocking=True) if args.vol_pure_geo else None
            gm = batch["geo_meta"].to(device, non_blocking=True)
            pm = batch["patch_mask"].to(device, non_blocking=True)
            is_cat = batch["is_catalog"].to(device, non_blocking=True)
            ys = batch["sku_label"].to(device, non_blocking=True)
            yc = batch["cluster_label"].to(device, non_blocking=True)
            yr = batch["route_label"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp):
                out = model(
                    xs, xv, pm, gm, x_detail=xd,
                    return_raw_patches=(jepa_aux is not None or dec2_aux is not None),
                    return_vol_grid=(diff_aux is not None or dec1_aux is not None),
                    vol_geo_map=vgm,
                )
                l_ser = supcon_loss(out["z_series"], yc, temperature=0.10)

                same_c = yc.unsqueeze(0) == yc.unsqueeze(1)
                diff_s = ys.unsqueeze(0) != ys.unsqueeze(1)
                is_p = (yr == rt_micro) | (yr == rt_flav)
                pmask = same_c & diff_s & (is_p.unsqueeze(0) & is_p.unsqueeze(1))
                l_vol = supcon_loss(out["z_vol"], ys, temperature=0.08, ignore_pair_mask=pmask)
                l_dec = decorrelation_loss(out["z_series"], out["z_vol"])

                dsim = maxsim_score_matrix(out["z_detail"], out["det_mask"], out["z_detail"], out["det_mask"])
                l_det = patch_detail_infonce(dsim, ys, temperature=0.07)

                loss = l_ser + args.lambda_vol * l_vol + args.beta_decorr * l_dec + args.lambda_detail * l_det

                if siglip_aux is not None:
                    if args.dual_gran_siglip:
                        l_s_mac, l_s_dif = siglip_aux(out["z_series"], out["z_detail"], out["det_mask"], ys, yc, return_parts=True)
                        l_sig = l_s_dif + 0.35 * l_s_mac
                    else:
                        l_sig = siglip_aux(out["z_series"], out["z_vol"], out["z_detail"], out["det_mask"], ys, yc)
                    loss = loss + args.lambda_siglip * l_sig
                    ep_l["siglip"].append(float(l_sig.item()))

                if (args.lambda_cf_vol > 0.0 or args.lambda_cf_ser > 0.0) and is_siglip_bb:
                    has_cf = batch["has_cf"].to(device, non_blocking=True)
                    cf_idx = torch.where(has_cf > 0.5)[0]
                    if cf_idx.numel() > 0:
                        if args.lambda_cf_vol > 0.0:
                            xv_cf = batch["x_vol_cf"][cf_idx.cpu()].to(device, non_blocking=True)
                            zv_cf = model.encode_vol_only(xv_cf, pm[cf_idx], gm[cf_idx])
                            l_cf_v = (1.0 - (out["z_vol"][cf_idx].float() * zv_cf.float()).sum(dim=-1)).mean()
                            loss = loss + args.lambda_cf_vol * l_cf_v
                            ep_l["cf_v"].append(float(l_cf_v.item()))
                        if args.lambda_cf_ser > 0.0:
                            xs_cf = batch["x_series_cf"][cf_idx.cpu()].to(device, non_blocking=True)
                            zs_cf = model.encode_series(xs_cf)
                            l_cf_s = (1.0 - (out["z_series"][cf_idx].float() * zs_cf.float()).sum(dim=-1)).mean()
                            loss = loss + args.lambda_cf_ser * l_cf_s
                            ep_l["cf_s"].append(float(l_cf_s.item()))

                jmask = None
                jepa_pred = None
                if jepa_aux is not None:
                    c_pm = batch["causal_patch_mask"].to(device, non_blocking=True) if args.causal_jepa else None
                    jmask = sample_jepa_block_mask(xd, pm, patch_size=model.patch_size, ratio_min=0.40, ratio_max=0.50, causal_patch_mask=c_pm)
                    if is_siglip_bb:
                        _, ctx_pt = model.extract_tokens(xd, bool_masked_pos=jmask, mask_token=jepa_aux.input_mask_token, branch="detail")
                    else:
                        _, ctx_pt = model.extract_tokens(xd, bool_masked_pos=jmask)
                    if diff_aux is not None:
                        l_jepa, jepa_pred = jepa_aux(ctx_pt, out["raw_patches"], jmask, pm, return_pred=True)
                    else:
                        l_jepa = jepa_aux(ctx_pt, out["raw_patches"], jmask, pm)
                    loss = loss + args.lambda_jepa * l_jepa
                    ep_l["jepa"].append(float(l_jepa.item()))

                if args.lambda_replay > 0.0 and is_siglip_bb:
                    with torch.no_grad(), model.disable_lora():
                        zs_anchor_raw, _ = model.extract_tokens(xs)
                        zs_anchor = F.normalize(zs_anchor_raw.float(), dim=-1)
                    l_replay = (1.0 - (out["z_series"].float() * zs_anchor).sum(dim=-1)).mean()
                    loss = loss + args.lambda_replay * l_replay
                    ep_l["replay"].append(float(l_replay.item()))

                if diff_aux is not None:
                    xv_teacher = xv_clean if args.vol_pure_geo else xv
                    if diff_teacher is not None:
                        t_diff = diff_teacher(xv_teacher, norm_mean=norm_mean, norm_std=norm_std)
                    else:
                        t_diff = shelf_teacher.extract_single_step_grid(xv_teacher, norm_mean=norm_mean, norm_std=norm_std)
                    l_djepa, d_stats = diff_aux(
                        out["vol_grid_tokens"], t_diff, pm, yr,
                        jepa_pred=jepa_pred, jepa_mask=jmask,
                    )
                    loss = loss + args.lambda_diff_jepa * l_djepa
                    ep_l["djepa"].append(float(l_djepa.item()))
                    ep_l["d_act"].append(d_stats["diff_active_frac"])

                if shelf_teacher is not None and dec1_aux is not None:
                    t_shelf, s_ctx = shelf_teacher(xv, is_cat, norm_mean=norm_mean, norm_std=norm_std)
                    l_d1, d1_st = dec1_aux(out["vol_grid_tokens"], t_shelf, s_ctx, is_cat, pm, yr)
                    loss = loss + args.lambda_dec1 * l_d1
                    ep_l["dec1"].append(float(l_d1.item()))
                    ep_l["d1_act"].append(d1_st["dec1_active"])

                if shelf_teacher is not None and app_dec is not None:
                    g_tgt, s_tgt, a_ctx = shelf_teacher.extract_appearance_stats(xs, is_cat, norm_mean=norm_mean, norm_std=norm_std)
                    l_app, app_st = app_dec(out["z_series"], g_tgt, s_tgt, a_ctx, is_cat, yr)
                    loss = loss + args.lambda_app * l_app
                    ep_l["app"].append(float(l_app.item()))
                    ep_l["app_g"].append(app_st["app_global"])
                    ep_l["app_s"].append(app_st["app_style"])

                if dec2_aux is not None:
                    l_d2, d2_st = dec2_aux(out["raw_patches"], out["z_detail"], pm, out["det_mask"], ys, yc, yr)
                    loss = loss + args.lambda_dec2 * l_d2
                    ep_l["dec2"].append(float(l_d2.item()))
                    ep_l["d2_ce"].append(d2_st["dec2_ce"])
                    ep_l["d2_al"].append(d2_st["dec2_align"])

                ep_l["ser"].append(float(l_ser.item()))
                ep_l["vol"].append(float(l_vol.item()))
                ep_l["dec"].append(float(l_dec.item()))
                ep_l["det"].append(float(l_det.item()))
                ep_l["cka_sv"].append(float(linear_cka(out["z_series"].detach(), out["z_vol"].detach()).item()))
                ep_l["total"].append(float(loss.item()))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_grad_params, 2.0)
            opt.step()
            if jepa_aux is not None:
                jepa_aux.update_ema()
            sched.step()

        if ep in (1, 4, 8, 12, args.epochs) or ep == args.epochs:
            sig_s = f", sig={np.mean(ep_l['siglip']):.3f}" if "siglip" in ep_l else ""
            jepa_s = f", jepa={np.mean(ep_l['jepa']):.3f}" if "jepa" in ep_l else ""
            dj_s = f", djepa={np.mean(ep_l['djepa']):.3f}" if "djepa" in ep_l else ""
            d1_s = f", d1={np.mean(ep_l['dec1']):.3f}" if "dec1" in ep_l else ""
            ap_s = f", app={np.mean(ep_l['app']):.3f}(g={np.mean(ep_l['app_g']):.2f}/s={np.mean(ep_l['app_s']):.2f})" if "app" in ep_l else ""
            d2_s = f", d2={np.mean(ep_l['dec2']):.3f}(ce={np.mean(ep_l['d2_ce']):.2f}/al={np.mean(ep_l['d2_al']):.2f})" if "dec2" in ep_l else ""
            rp_s = f", rp={np.mean(ep_l['replay']):.3f}" if "replay" in ep_l else ""
            cfv_s = f", cfv={np.mean(ep_l['cf_v']):.3f}" if "cf_v" in ep_l else ""
            cfs_s = f", cfs={np.mean(ep_l['cf_s']):.3f}" if "cf_s" in ep_l else ""
            cka_s = f", cka={np.mean(ep_l['cka_sv']):.3f}" if "cka_sv" in ep_l else ""
            print(
                f"[{args.run_name}] Ep {ep:02d}/{args.epochs} ({time.time()-t0:.0f}s) | "
                f"loss={np.mean(ep_l['total']):.4f} (ser={np.mean(ep_l['ser']):.3f}, "
                f"vol={np.mean(ep_l['vol']):.3f}, dec={np.mean(ep_l['dec']):.3f}, "
                f"det={np.mean(ep_l['det']):.3f}{sig_s}{jepa_s}{dj_s}{d1_s}{ap_s}{d2_s}{rp_s}{cfv_s}{cfs_s}{cka_s})",
                flush=True,
            )
        history.append({"epoch": ep, **{k: round(float(np.mean(v)), 5) for k, v in ep_l.items()}})

    train_elapsed = time.time() - t0
    peak_vram_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0
    # Unload training-only modules BEFORE saving / evaluating -> ZERO text/JEPA/Diffusion/Decoder latency!
    if diff_teacher is not None:
        diff_teacher.remove_hooks()
    if shelf_teacher is not None:
        shelf_teacher.remove_hooks()
    del siglip_aux, jepa_aux, diff_teacher, diff_aux, shelf_teacher, dec1_aux, app_dec, dec2_aux
    torch.cuda.empty_cache()

    enc_state = model.trainable_state_dict()
    forbidden = [
        k for k in enc_state
        if any(t in k.lower() for t in ("siglip", "jepa", "text", "predictor", "diff", "unet", "taesd", "dec1", "dec2", "locca", "shelf", "app_dec", "appearance"))
    ]
    assert len(forbidden) == 0, f"Auxiliary keys leaked into inference checkpoint: {forbidden}"

    torch.save({
        "trainable": enc_state,
        "arch": arch_tag,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "history": history,
    }, ckpt_dir / "best.pt")

    # Pure-vision inference evaluation
    model.eval()
    print(f"[{args.run_name}] Pure-vision eval on {len(gallery_records)} gallery + {len(val_records)} val...", flush=True)
    g_ids = [r["sku_id"] for r in gallery_records]
    q_ids = [r["sku_id"] for r in val_records]
    gf = extract_features_v4(model, gallery_records, device, args.size, model.patch_size, fill_rgb, norm_mean=norm_mean, norm_std=norm_std)
    vf = extract_features_v4(model, val_records, device, args.size, model.patch_size, fill_rgb, norm_mean=norm_mean, norm_std=norm_std)

    vs_sim = vf["z_series"] @ gf["z_series"].T
    vv_sim = vf["z_vol"] @ gf["z_vol"].T
    vd_sim = compute_maxsim_chunked(vf["z_detail"], vf["det_mask"], gf["z_detail"], gf["det_mask"], device)

    m_s1 = compute_retrieval_metrics(vs_sim, q_ids, g_ids, sku_meta)
    m_vol = compute_retrieval_metrics(vv_sim, q_ids, g_ids, sku_meta)
    m_det = compute_retrieval_metrics(vd_sim, q_ids, g_ids, sku_meta)
    with torch.no_grad():
        _zs_t = torch.from_numpy(vf["z_series"])
        _zv_t = torch.from_numpy(vf["z_vol"])
        _dm_t = torch.from_numpy(vf["det_mask"]).unsqueeze(-1)
        _zd_mean = F.normalize((torch.from_numpy(vf["z_detail"]) * _dm_t).sum(dim=1) / _dm_t.sum(dim=1).clamp(min=1.0), dim=-1)
        branch_cka = {
            "sv": round(float(linear_cka(_zs_t, _zv_t).item()), 4),
            "sd": round(float(linear_cka(_zs_t, _zd_mean).item()), 4),
            "vd": round(float(linear_cka(_zv_t, _zd_mean).item()), 4),
        }
    print(f"  branch_cka (val): {branch_cka}", flush=True)
    print_metrics_summary(f"{args.run_name} [Stage 1 z_series {model.series_dim}-d]", m_s1)
    print_metrics_summary(f"{args.run_name} [z_vol 256-d only]", m_vol)
    print_metrics_summary(f"{args.run_name} [z_detail 64x128 MaxSim only]", m_det)

    # Tune V4 collision-gate ONLY on train-dev (seen, or seen-only subset when --unseen-dev); canonical defaults otherwise
    if len(dev_records) > 0:
        df_ = extract_features_v4(model, dev_records, device, args.size, model.patch_size, fill_rgb, norm_mean=norm_mean, norm_std=norm_std)
        ds_sim = df_["z_series"] @ gf["z_series"].T
        dv_sim = df_["z_vol"] @ gf["z_vol"].T
        dd_sim = compute_maxsim_chunked(df_["z_detail"], df_["det_mask"], gf["z_detail"], gf["det_mask"], device)
        d_ids = [r["sku_id"] for r in dev_records]
        cfg = tune_reranker_params_v4(ds_sim, dv_sim, dd_sim, d_ids, g_ids, top_k=args.top_k, use_scale=False)
    else:
        cfg = {
            "w1": args.default_w1, "w2": args.default_w2,
            "tau": args.default_tau, "beta": args.default_beta,
            "lam_scale": 0.0, "top_k": args.top_k,
        }

    fin_pure, etas = gated_rerank_v4(
        vs_sim, vv_sim, vd_sim, top_k=cfg["top_k"],
        w1=cfg["w1"], w2=cfg["w2"], tau=cfg["tau"], beta=cfg["beta"],
    )
    m_pure = compute_retrieval_metrics(fin_pure, q_ids, g_ids, sku_meta)
    print_metrics_summary(f"{args.run_name} [V4 Gated Pure Visual K={cfg['top_k']}]", m_pure)
    print(f"  v4 reranker cfg={cfg} | mean_eta={float(etas.mean()):.3f}", flush=True)

    extra = {
        "arch": arch_tag,
        "backbone_type": args.backbone_type,
        "train_sec": round(train_elapsed, 1),
        "sec_per_epoch": round(train_elapsed / max(1, args.epochs), 1),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "trainable_M": round(n_train_enc / 1e6, 3),
        "zero_aux_at_inference": True,
        "lambda_siglip": args.lambda_siglip,
        "lambda_jepa": args.lambda_jepa,
        "lambda_diff_jepa": args.lambda_diff_jepa,
        "lambda_dec1": args.lambda_dec1,
        "lambda_app": args.lambda_app,
        "lambda_dec2": args.lambda_dec2,
        "dec2_no_ce": bool(args.dec2_no_ce),
        "unlock_shallow_ln_bias": bool(args.unlock_shallow_ln_bias),
        "shallow_layers": int(args.shallow_layers) if args.unlock_shallow_ln_bias else 0,
        "vol_pure_geo": bool(args.vol_pure_geo),
        "lambda_replay": float(args.lambda_replay),
        "flavor_hue_protect": bool(args.flavor_hue_protect),
        "lora_weight_decay": float(lora_wd),
        "eval_scale_prior": bool(args.eval_scale_prior),
        "causal_jepa": bool(args.causal_jepa),
        "cf_prob": float(args.cf_prob),
        "cf_spec_only": bool(args.cf_spec_only),
        "lambda_cf_vol": float(args.lambda_cf_vol),
        "lambda_cf_ser": float(args.lambda_cf_ser),
        "dual_gran_siglip": bool(args.dual_gran_siglip),
        "branch_lora": bool(args.branch_lora),
        "branch_lora_rank": int(args.branch_lora_rank),
        "beta_decorr": float(args.beta_decorr),
        "diff_input_size": args.diff_input_size if (args.lambda_diff_jepa > 0.0 or args.lambda_dec1 > 0.0 or args.lambda_app > 0.0) else 0,
        "diff_ckpt": str(args.diff_ckpt) if (args.lambda_diff_jepa > 0.0 or args.lambda_dec1 > 0.0 or args.lambda_app > 0.0) else None,
        "init_from": str(args.init_from) if args.init_from else None,
        "ar_alpha": args.ar_alpha,
        "homog_max_warp": args.homog_max_warp,
        "letterbox_fill": args.letterbox_fill,
        "diff_max_per_sku": args.diff_max_per_sku if args.diff_dir else 0,
        "stage1_only": m_s1,
        "vol_only": m_vol,
        "detail_only": m_det,
        "branch_cka": branch_cka,
        "reranker_cfg": cfg,
        "mean_eta": round(float(etas.mean()), 4),
        "history": history,
    }

    if (args.scenario == "seen" and len(dev_records) > 0) or args.eval_scale_prior:
        sp = ScalePrior().fit(scale_sids, scale_diags)
        if len(sp.params) > 0:
            v_sc = sp.score_matrix([r["bbox_diag"] for r in val_records], g_ids)
            if len(dev_records) > 0:
                d_sc = sp.score_matrix([r["bbox_diag"] for r in dev_records], g_ids)
                cfg_sc = tune_reranker_params_v4(ds_sim, dv_sim, dd_sim, d_ids, g_ids, top_k=args.top_k, s_scale=d_sc, use_scale=True)
            else:
                # Zero test-query leakage: fixed canonical lam_scale when no dev split exists
                cfg_sc = {**cfg, "lam_scale": 0.08}
            fin_sc, _ = gated_rerank_v4(
                vs_sim, vv_sim, vd_sim, top_k=cfg_sc["top_k"],
                w1=cfg_sc["w1"], w2=cfg_sc["w2"], tau=cfg_sc["tau"], beta=cfg_sc["beta"],
                s_scale=v_sc, lam_scale=cfg_sc["lam_scale"],
            )
            m_sc = compute_retrieval_metrics(fin_sc, q_ids, g_ids, sku_meta)
            print_metrics_summary(f"{args.run_name} [V4 Gated + Scale Prior (fit={len(sp.params)} SKUs)]", m_sc)
            net_gain = {
                k: round(float(m_sc[k]["R@1"] - m_pure[k]["R@1"]), 2)
                for k in ("overall", "volume", "volume_type_ar", "volume_type_microtext", "flavor")
                if k in m_sc and k in m_pure
            }
            print(f"  s_scale net gain (pp): {net_gain} | cfg={cfg_sc}", flush=True)
            extra["with_scale_prior"] = m_sc
            extra["scale_prior_net_gain"] = net_gain
            extra["scale_prior_fitted_skus"] = len(sp.params)
            extra["reranker_scale_cfg"] = cfg_sc
            save_metrics(m_sc, metrics_dir / f"{args.run_name}_plus_scale.json", extra={"reranker_scale_cfg": cfg_sc, "scale_prior_net_gain": net_gain, "scale_prior_fitted_skus": len(sp.params)})

    save_metrics(m_pure, metrics_dir / f"{args.run_name}.json", extra=extra)
    if args.save_feats:
        np.savez_compressed(
            ckpt_dir / "gallery_feats.npz",
            g_ids=np.array(g_ids),
            z_series=gf["z_series"].astype(np.float32),
            z_vol=gf["z_vol"].astype(np.float32),
            z_detail=gf["z_detail"].astype(np.float16),
            det_mask=gf["det_mask"].astype(np.float16),
        )
        np.savez_compressed(
            ckpt_dir / "val_feats.npz",
            q_ids=np.array(q_ids),
            pred=np.array(g_ids)[np.argmax(fin_pure, axis=1)],
            z_series=vf["z_series"].astype(np.float32),
            z_vol=vf["z_vol"].astype(np.float32),
            z_detail=vf["z_detail"].astype(np.float16),
            det_mask=vf["det_mask"].astype(np.float16),
        )


if __name__ == "__main__":
    main()
