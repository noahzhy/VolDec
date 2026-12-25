"""Stage 2: VolDec-V4 (s2l_v4_frp + Exp_Causal_CF_Lite) DDP Trainer for OmniSKU-120K.

Implements exact Exp_Causal_CF_Lite architecture & losses scaled to OmniSKU-120K with 2-GPU DDP:
  - Loads stage1_best.pt unfrozen weights onto SigLIP 2-Large-384 BEFORE freezing first 18 layers.
  - MultiBranchLoRALinear(r=8) on last 6 layers (186 trainable keys / 4.953M params).
  - BF16 mixed precision + SDPA + Gradient Checkpointing OFF.
  - z_series (1024-d): crop content_box -> Resize(384) (+ flavor_hue_protect).
  - z_vol (256-d) & z_detail (64x128): real_crop uses direct 384x384 gray-128 letterbox
    (+ 0%-12% Homography Jitter inside content_box); catalog_white tight-crops foreground
    inside content_box + re-letterboxes so physical AR matches real shelf crops!
  - --cf-spec-only: ph_aug FIRST -> erase ONLY spec_boxes (4px ring median fill, NEVER
    flavor_boxes!) -> same-seed Homography -> gray-128 canvas.
  - Losses: l_ser + l_vol (anti-poisoning mask for type_microtext & flavor) + l_cov (1.5)
    + l_det (MaxSim InfoNCE) + lambda_cf_vol (1.5) + lambda_cf_ser (0.0)
    + lambda_replay FRP (0.15) + lambda_jepa (0.5, causal) + offline DualGranularitySigLIP2Aux (0.4).
  - Fixed-size distributed 3:1 Twin:Easy CxMxK sampler (K=2: 1 catalog + 1 real per SKU).
  - Exports pure stage2_best.pt (186 keys, 0 forbidden keys, 0 optimizer keys).
"""

from collections import defaultdict
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset

from voldec.data.omnisku_index import (
    GRAY_FILL,
    TarShardReader,
    build_catalog_letterbox_views,
    build_real_letterbox_views,
    crop_content_box,
    load_omnisku_index,
    meta_from_omnisku_real,
)
from voldec.data.transforms import (
    apply_rot90_aug,
    apply_wide_crop_aug,
    boxes_to_letterbox_patch_mask,
    letterbox_with_meta,
    make_normalize,
    make_series_train_aug,
    make_series_train_aug_flavor_safe,
    make_vol_photometric_aug,
    make_vol_photometric_aug_flavor_safe,
    tight_crop_catalog,
    tight_crop_catalog_padded,
)
from voldec.models.jepa_aux import LatentJEPAPredictor, sample_jepa_block_mask
from voldec.models.siglip2_aux import DualGranularitySigLIP2Aux
from voldec.models.voldec_net import decorrelation_loss, linear_cka, maxsim_score_matrix, patch_detail_infonce, supcon_loss
from voldec.models.voldec_v4_siglip2 import VolDecNetV4SigLIP2
from voldec.rerank.gated_reranker import gated_rerank_v4

FORBIDDEN_KEYS = (
    "siglip", "jepa", "text", "predictor", "diff", "unet",
    "taesd", "dec1", "dec2", "locca", "shelf", "app_dec", "appearance",
)
ROUTE_NAMES = ("easy", "flavor", "type_ar", "type_scale", "type_microtext")


class _AllGatherGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor: torch.Tensor):
        ws = dist.get_world_size()
        rank = dist.get_rank()
        ctx.rank = rank
        ctx.local_size = tensor.size(0)
        buf = [torch.empty_like(tensor) for _ in range(ws)]
        dist.all_gather(buf, tensor.contiguous())
        return torch.cat(buf, dim=0)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        s = ctx.rank * ctx.local_size
        return grad_output[s : s + ctx.local_size].contiguous()


def all_gather_with_grad(x: torch.Tensor, is_ddp: bool) -> torch.Tensor:
    if not is_ddp:
        return x
    return _AllGatherGrad.apply(x)


def all_gather_nograd(x: torch.Tensor, is_ddp: bool) -> torch.Tensor:
    if not is_ddp:
        return x
    ws = dist.get_world_size()
    buf = [torch.empty_like(x) for _ in range(ws)]
    dist.all_gather(buf, x.contiguous())
    return torch.cat(buf, dim=0)


class OmniSKUStage2Dataset(Dataset):
    """Dataset over OmniSKU-120K stage2_twin_skus (34,120 catalog + train_full real crops)."""

    def __init__(
        self,
        data_dir: Path,
        records: list[dict],
        size: int = 384,
        patch_size: int = 16,
        is_train: bool = True,
        homog_max_warp: float = 0.12,
        homog_max_rot: float = 6.0,
        homog_prob: float = 0.75,
        geo_meta_jitter: float = 0.025,
        sku_to_idx: dict[str, int] | None = None,
        cluster_to_idx: dict[str, int] | None = None,
        route_to_idx: dict[str, int] | None = None,
        flavor_hue_protect: bool = True,
        causal_boxes: dict | None = None,
        cf_prob: float = 0.5,
        cf_spec_only: bool = True,
        tight_crop_pad_frac: float = 0.03,
        rot90_prob: float = 0.0,
        wide_crop_prob: float = 0.0,
    ):
        self.reader = TarShardReader(data_dir)
        self.records = records
        self.size = size
        self.patch_size = patch_size
        self.is_train = is_train
        self.homog_max_warp = homog_max_warp
        self.homog_max_rot = homog_max_rot
        self.homog_prob = homog_prob
        self.geo_meta_jitter = geo_meta_jitter
        self.sku_to_idx = sku_to_idx or {}
        self.cluster_to_idx = cluster_to_idx or {}
        self.route_to_idx = route_to_idx or {}
        self.flavor_hue_protect = bool(flavor_hue_protect)
        self.causal_boxes = causal_boxes or {}
        self.cf_prob = float(cf_prob)
        self.cf_spec_only = bool(cf_spec_only)
        self.tight_crop_pad_frac = float(tight_crop_pad_frac)
        self.rot90_prob = float(rot90_prob)
        self.wide_crop_prob = float(wide_crop_prob)

        norm_mean = (0.5, 0.5, 0.5)
        norm_std = (0.5, 0.5, 0.5)
        self.norm = make_normalize(mean=norm_mean, std=norm_std)
        self.series_aug = make_series_train_aug(size, mean=norm_mean, std=norm_std) if is_train else None
        self.series_aug_flavor = make_series_train_aug_flavor_safe(size, mean=norm_mean, std=norm_std) if is_train else None
        self.photo_aug = make_vol_photometric_aug() if is_train else None
        self.photo_aug_flavor = make_vol_photometric_aug_flavor_safe() if is_train else None

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        img_384 = self.reader.read_rec(r)
        is_cat = bool(r["is_catalog"])
        is_flavor = (r["subtype"] == "flavor")
        use_hue_safe = self.is_train and self.flavor_hue_protect and is_flavor
        ser_aug = self.series_aug_flavor if use_hue_safe else self.series_aug
        ph_aug = self.photo_aug_flavor if use_hue_safe else self.photo_aug

        # 1. z_series input: crop body from content_box -> standard Resize/RRC
        # (rot90 / wide_crop applied STRICTLY to z_series on real crops, NEVER to z_vol!)
        img_body, _ = crop_content_box(img_384, r["content_box"])
        if is_cat:
            img_ser_src = tight_crop_catalog_padded(img_body, pad_frac=self.tight_crop_pad_frac)
        else:
            img_ser_src = img_body
            if self.is_train:
                if self.wide_crop_prob > 0.0 and random.random() < self.wide_crop_prob:
                    img_ser_src = apply_wide_crop_aug(img_ser_src)
                if self.rot90_prob > 0.0 and random.random() < self.rot90_prob:
                    img_ser_src = apply_rot90_aug(img_ser_src)
        x_ser = ser_aug(img_ser_src) if self.is_train else self.norm(img_ser_src.resize((self.size, self.size), Image.BICUBIC))

        # 2. Causal boxes selection (strictly spec_boxes for x_cf when cf_spec_only=True!)
        grid = self.size // self.patch_size
        causal_pm = np.zeros((grid, grid), dtype=bool)
        cf_boxes = None
        if self.is_train and self.causal_boxes:
            entry = self.causal_boxes.get(r["sku_id"], {})
            sb = entry.get("spec_boxes", [])
            fb = entry.get("flavor_boxes", [])
            jepa_boxes = list(sb) + list(fb)
            cand_cf = list(sb) if self.cf_spec_only else jepa_boxes
            if cand_cf and self.cf_prob > 0.0 and random.random() < self.cf_prob:
                cf_boxes = cand_cf
        else:
            jepa_boxes = []

        do_homog = self.is_train and self.homog_max_warp > 0.0 and random.random() < self.homog_prob
        h_seed = random.randint(0, 2**31 - 1) if do_homog else 0

        # 3. z_vol & z_detail & optional counterfactual erased z_vol_cf
        if is_cat:
            cv_det, cv_vol, cv_cf, geo_meta, patch_mask, body_wh = build_catalog_letterbox_views(
                img_384, r,
                ph_aug=ph_aug if self.is_train else None,
                do_homog=do_homog,
                homog_max_warp=self.homog_max_warp,
                homog_max_rot=self.homog_max_rot,
                h_seed=h_seed,
                cf_boxes=cf_boxes,
                size=self.size,
                patch_size=self.patch_size,
                fill=GRAY_FILL,
                tight_pad_frac=self.tight_crop_pad_frac,
            )
        else:
            cv_det, cv_vol, cv_cf, geo_meta, patch_mask, body_wh = build_real_letterbox_views(
                img_384, r,
                ph_aug=ph_aug if self.is_train else None,
                do_homog=do_homog,
                homog_max_warp=self.homog_max_warp,
                homog_max_rot=self.homog_max_rot,
                h_seed=h_seed,
                cf_boxes=cf_boxes,
                size=self.size,
                patch_size=self.patch_size,
                fill=GRAY_FILL,
            )

        x_det = self.norm(cv_det)
        x_vol = self.norm(cv_vol) if do_homog else x_det
        if cv_cf is not None:
            x_vol_cf = self.norm(cv_cf)
            has_cf = 1
        else:
            x_vol_cf = x_vol
            has_cf = 0

        if jepa_boxes:
            causal_pm = boxes_to_letterbox_patch_mask(
                body_wh, jepa_boxes, is_catalog=False, fg_bbox=None, size=self.size, patch_size=self.patch_size
            )

        if self.is_train and self.geo_meta_jitter > 0.0:
            gm = geo_meta.copy()
            gm[0] = float(np.clip(gm[0] + random.uniform(-self.geo_meta_jitter, self.geo_meta_jitter), -2.5, 2.5))
        else:
            gm = geo_meta

        out = {
            "x_series": x_ser,
            "x_vol": x_vol,
            "x_detail": x_det,
            "x_vol_cf": x_vol_cf,
            "has_cf": has_cf,
            "causal_patch_mask": torch.from_numpy(causal_pm),
            "geo_meta": torch.from_numpy(gm),
            "patch_mask": torch.from_numpy(patch_mask),
            "is_catalog": int(is_cat),
        }
        if self.sku_to_idx:
            out["sku_label"] = self.sku_to_idx[r["sku_id"]]
            out["cluster_label"] = self.cluster_to_idx[r["cluster_id"]]
            out["route_label"] = self.route_to_idx[r["subtype"]]
        return out


def build_stage2_rank_batches(
    cat_idx_by_sku: dict[str, int],
    real_idxs_by_sku: dict[str, list[int]],
    twin_clusters: list[list[str]],
    easy_skus: list[str],
    twin_skus_per_gpu: int,
    easy_skus_per_gpu: int,
    skus_per_cluster: int,
    batches_per_epoch: int,
    world_size: int,
    rank: int,
    epoch: int,
    seed: int,
) -> list[list[int]]:
    """Strictly fixed-size distributed 3:1 Twin:Easy CxMxK sampler (K=2: 1 catalog + 1 real/SKU).

    Guarantees EXACT same batch length on every rank for every step (zero NCCL deadlock!).
    """
    rng = random.Random(seed + epoch * 1009 + rank * 7919)
    batches: list[list[int]] = []
    # Keep track of pools
    n_tw_cl = len(twin_clusters)
    n_easy = len(easy_skus)
    assert n_tw_cl > 0 and n_easy > 0, "Need non-empty twin_clusters and easy_skus"

    for _ in range(batches_per_epoch):
        picked_twin: list[str] = []
        used_cids: set[int] = set()
        attempts = 0
        while len(picked_twin) < twin_skus_per_gpu and attempts < 200:
            attempts += 1
            ci = rng.randrange(n_tw_cl)
            if ci in used_cids and len(used_cids) < n_tw_cl:
                continue
            used_cids.add(ci)
            members = twin_clusters[ci]
            need = twin_skus_per_gpu - len(picked_twin)
            take = min(need, skus_per_cluster, len(members))
            if take >= len(members):
                picked_twin.extend(members[:take])
            else:
                picked_twin.extend(rng.sample(members, take))
        # Pad deterministically if ever short
        while len(picked_twin) < twin_skus_per_gpu:
            picked_twin.append(rng.choice(twin_clusters[rng.randrange(n_tw_cl)]))

        if n_easy >= easy_skus_per_gpu:
            picked_easy = rng.sample(easy_skus, easy_skus_per_gpu)
        else:
            picked_easy = [rng.choice(easy_skus) for _ in range(easy_skus_per_gpu)]

        skus_batch = picked_twin + picked_easy
        rng.shuffle(skus_batch)
        batch_idxs: list[int] = []
        for sid in skus_batch:
            batch_idxs.append(cat_idx_by_sku[sid])
            batch_idxs.append(rng.choice(real_idxs_by_sku[sid]))
        assert len(batch_idxs) == (twin_skus_per_gpu + easy_skus_per_gpu) * 2
        batches.append(batch_idxs)
    return batches


class VolDecStage2DDPWrapper(nn.Module):
    """Wraps pure-vision encoder + training-only aux modules for one clean DDP pass."""

    def __init__(
        self,
        encoder: VolDecNetV4SigLIP2,
        siglip_aux: DualGranularitySigLIP2Aux,
        jepa_aux: LatentJEPAPredictor,
        rt_micro: int,
        rt_flav: int,
        args,
        is_ddp: bool,
    ):
        super().__init__()
        self.encoder = encoder
        self.siglip_aux = siglip_aux
        self.jepa_aux = jepa_aux
        self.rt_micro = rt_micro
        self.rt_flav = rt_flav
        self.args = args
        self.is_ddp = is_ddp

    def forward(
        self,
        xs: torch.Tensor,
        xv: torch.Tensor,
        xd: torch.Tensor,
        xv_cf: torch.Tensor,
        has_cf: torch.Tensor,
        c_pm: torch.Tensor,
        pm: torch.Tensor,
        gm: torch.Tensor,
        ys: torch.Tensor,
        yc: torch.Tensor,
        yr: torch.Tensor,
    ):
        a = self.args
        device = xs.device
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = self.encoder(xs, xv, pm, gm, x_detail=xd, return_raw_patches=True)

            # Gather embeddings & labels across DDP ranks for global SupCon / MaxSim / Decorr / SigLIP
            zs_all = all_gather_with_grad(out["z_series"].float(), self.is_ddp)
            zv_all = all_gather_with_grad(out["z_vol"].float(), self.is_ddp)
            zd_all = all_gather_with_grad(out["z_detail"].float(), self.is_ddp)
            dm_all = all_gather_nograd(out["det_mask"].float(), self.is_ddp)
            ys_all = all_gather_nograd(ys, self.is_ddp)
            yc_all = all_gather_nograd(yc, self.is_ddp)
            yr_all = all_gather_nograd(yr, self.is_ddp)

            l_ser = supcon_loss(zs_all, yc_all, temperature=0.10)

            # Anti-Poisoning Routing: mask out same-cluster diff-SKU microtext & flavor pairs from z_vol!
            same_c = yc_all.unsqueeze(0) == yc_all.unsqueeze(1)
            diff_s = ys_all.unsqueeze(0) != ys_all.unsqueeze(1)
            is_p = (yr_all == self.rt_micro) | (yr_all == self.rt_flav)
            pmask = same_c & diff_s & (is_p.unsqueeze(0) & is_p.unsqueeze(1))
            l_vol = supcon_loss(zv_all, ys_all, temperature=0.08, ignore_pair_mask=pmask)
            l_dec = decorrelation_loss(zs_all, zv_all)

            dsim = maxsim_score_matrix(zd_all, dm_all, zd_all, dm_all)
            l_det = patch_detail_infonce(dsim, ys_all, temperature=0.07)

            l_global = l_ser + a.lambda_vol * l_vol + a.beta_decorr * l_dec + a.lambda_detail * l_det

            # Offline Dual-Granularity SigLIP 2 Sigmoid Aux (ZERO grad to z_vol!)
            l_s_mac, l_s_dif = self.siglip_aux(zs_all, zd_all, dm_all, ys_all, yc_all, return_parts=True)
            l_sig = l_s_dif + 0.35 * l_s_mac
            l_global = l_global + a.lambda_siglip * l_sig

            # Counterfactual spec-only erasure invariance on z_vol (lambda_cf_ser=0.0)
            cf_idx = torch.where(has_cf > 0.5)[0]
            if a.lambda_cf_vol > 0.0 and cf_idx.numel() > 0:
                zv_cf = self.encoder.encode_vol_only(xv_cf[cf_idx], pm[cf_idx], gm[cf_idx])
                l_cf_v = (1.0 - (out["z_vol"][cf_idx].float() * zv_cf.float()).sum(dim=-1)).mean()
            else:
                l_cf_v = out["z_vol"].sum() * 0.0

            # Causal-JEPA latent masked patch prediction on z_detail branch
            jmask = sample_jepa_block_mask(
                xd, pm, patch_size=self.encoder.patch_size,
                ratio_min=0.40, ratio_max=0.50, causal_patch_mask=c_pm,
            )
            _, ctx_pt = self.encoder.extract_tokens(
                xd, bool_masked_pos=jmask, mask_token=self.jepa_aux.input_mask_token, branch="detail"
            )
            l_jepa = self.jepa_aux(ctx_pt, out["raw_patches"], jmask, pm)

            # FRP Zero-Shot Feature Replay on z_series (0 extra VRAM via LoRA bypass!)
            if a.lambda_replay > 0.0:
                with torch.no_grad(), self.encoder.disable_lora():
                    zs_anchor_raw, _ = self.encoder.extract_tokens(xs)
                    zs_anchor = F.normalize(zs_anchor_raw.float(), dim=-1)
                l_replay = (1.0 - (out["z_series"].float() * zs_anchor).sum(dim=-1)).mean()
            else:
                l_replay = out["z_series"].sum() * 0.0

            l_local = a.lambda_cf_vol * l_cf_v + a.lambda_jepa * l_jepa + a.lambda_replay * l_replay
            loss_disp = l_global + l_local
            ws = float(dist.get_world_size()) if self.is_ddp else 1.0
            loss_backward = l_global * ws + l_local

            cka_sv = linear_cka(zs_all.detach(), zv_all.detach())

        stats = {
            "total": loss_disp.detach(),
            "ser": l_ser.detach(),
            "vol": l_vol.detach(),
            "dec": l_dec.detach(),
            "det": l_det.detach(),
            "sig": l_sig.detach(),
            "cf_v": l_cf_v.detach(),
            "has_cf_n": torch.tensor(float(cf_idx.numel()), device=device),
            "jepa": l_jepa.detach(),
            "replay": l_replay.detach(),
            "cka_sv": cka_sv.detach(),
        }
        return loss_backward, stats


@torch.no_grad()
def extract_v4_distributed(
    encoder: VolDecNetV4SigLIP2,
    data_dir: Path,
    records: list[dict],
    device: torch.device,
    rank: int,
    world_size: int,
    is_ddp: bool,
    batch_size: int = 64,
    num_workers: int = 6,
):
    encoder.eval()
    local_idx = list(range(rank, len(records), world_size))
    local_recs = [records[i] for i in local_idx]
    ds = OmniSKUStage2Dataset(data_dir, local_recs, is_train=False)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    zs, zv, zd, dm = [], [], [], []
    for batch in dl:
        xs = batch["x_series"].to(device, non_blocking=True)
        xv = batch["x_vol"].to(device, non_blocking=True)
        pm = batch["patch_mask"].to(device, non_blocking=True)
        gm = batch["geo_meta"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = encoder(xs, xv, pm, gm, x_detail=None)
        zs.append(out["z_series"].to(torch.float16).cpu().numpy())
        zv.append(out["z_vol"].to(torch.float16).cpu().numpy())
        zd.append(out["z_detail"].to(torch.float16).cpu().numpy())
        dm.append(out["det_mask"].to(torch.float16).cpu().numpy())

    n_loc = len(local_recs)
    s_dim = int(encoder.series_dim)
    v_dim = int(encoder.vol_dim)
    d_dim = int(encoder.detail_dim)
    d_tok = int(encoder.detail_grid * encoder.detail_grid)
    loc = {
        "zs": np.concatenate(zs, 0) if n_loc else np.zeros((0, s_dim), np.float16),
        "zv": np.concatenate(zv, 0) if n_loc else np.zeros((0, v_dim), np.float16),
        "zd": np.concatenate(zd, 0) if n_loc else np.zeros((0, d_tok, d_dim), np.float16),
        "dm": np.concatenate(dm, 0) if n_loc else np.zeros((0, d_tok), np.float16),
        "idx": np.asarray(local_idx, np.int64),
    }
    if not is_ddp:
        out_d = {
            "z_series": np.empty((len(records), s_dim), np.float16),
            "z_vol": np.empty((len(records), v_dim), np.float16),
            "z_detail": np.empty((len(records), d_tok, d_dim), np.float16),
            "det_mask": np.empty((len(records), d_tok), np.float16),
        }
        out_d["z_series"][loc["idx"]] = loc["zs"]
        out_d["z_vol"][loc["idx"]] = loc["zv"]
        out_d["z_detail"][loc["idx"]] = loc["zd"]
        out_d["det_mask"][loc["idx"]] = loc["dm"]
        return out_d

    g_list = [None] * world_size if rank == 0 else None
    dist.gather_object(loc, g_list, dst=0)
    if rank == 0:
        out_d = {
            "z_series": np.empty((len(records), s_dim), np.float16),
            "z_vol": np.empty((len(records), v_dim), np.float16),
            "z_detail": np.empty((len(records), d_tok, d_dim), np.float16),
            "det_mask": np.empty((len(records), d_tok), np.float16),
        }
        for part in g_list:
            pi = part["idx"]
            out_d["z_series"][pi] = part["zs"]
            out_d["z_vol"][pi] = part["zv"]
            out_d["z_detail"][pi] = part["zd"]
            out_d["det_mask"][pi] = part["dm"]
        return out_d
    return None


@torch.no_grad()
def topk_gated_eval_gpu(
    qf: dict,
    gf: dict,
    q_ids: list[str],
    g_ids: list[str],
    sku_meta: dict,
    device: torch.device,
    top_k: int = 50,
    w1: float = 0.25,
    w2: float = 0.75,
    tau: float = 0.06,
    beta: float = 0.06,
    chunk: int = 256,
) -> dict:
    """Fast GPU Top-K collision-gated evaluation (no dense N_q x N_g MaxSim OOM!)."""
    g_sku_to_i = {s: i for i, s in enumerate(g_ids)}
    gt_idx = np.array([g_sku_to_i[s] for s in q_ids], dtype=np.int64)
    g_cl_names = [sku_meta[s]["cluster_id"] for s in g_ids]
    cl_to_i = {c: i for i, c in enumerate(sorted(set(g_cl_names)))}
    g_cl = np.array([cl_to_i[c] for c in g_cl_names], dtype=np.int32)
    q_cl = np.array([cl_to_i[sku_meta[s]["cluster_id"]] for s in q_ids], dtype=np.int32)
    q_sl = np.array([sku_meta[s]["slice"] for s in q_ids])
    q_rt = np.array([sku_meta[s]["routing_type"] for s in q_ids])

    gs = torch.from_numpy(gf["z_series"]).to(device, dtype=torch.float16)
    gv = torch.from_numpy(gf["z_vol"]).to(device, dtype=torch.float16)
    gd = torch.from_numpy(gf["z_detail"]).to(device, dtype=torch.float16)
    gm = torch.from_numpy(gf["det_mask"]).to(device, dtype=torch.float16)
    k = min(top_k, gs.size(0))

    s1_top1, g_top1 = [], []
    for i in range(0, len(q_ids), chunk):
        qs = torch.from_numpy(qf["z_series"][i : i + chunk]).to(device, dtype=torch.float16)
        qv = torch.from_numpy(qf["z_vol"][i : i + chunk]).to(device, dtype=torch.float16)
        qd = torch.from_numpy(qf["z_detail"][i : i + chunk]).to(device, dtype=torch.float16)
        qm = torch.from_numpy(qf["det_mask"][i : i + chunk]).to(device, dtype=torch.float16)

        ss_all = torch.matmul(qs, gs.T)  # (C, Ng)
        top_ss, top_idx = torch.topk(ss_all, k=k, dim=1)  # (C, K)
        s1_top1.append(top_idx[:, 0].cpu().numpy())

        # Gather Top-K candidates for z_vol and z_detail
        cand_v = gv[top_idx]  # (C, K, 256)
        sv = (cand_v * qv.unsqueeze(1)).sum(dim=-1).float()  # (C, K)

        cand_d = gd[top_idx]  # (C, K, 64, 128)
        cand_m = gm[top_idx]  # (C, K, 64)
        sim_d = torch.einsum("cpw,ckqw->ckpq", qd, cand_d)  # (C, K, 64, 64)
        sim_d = sim_d.masked_fill(cand_m.unsqueeze(2) <= 0.5, -1e4)
        max_d = sim_d.max(dim=-1).values  # (C, K, 64)
        sd = ((max_d.float() * qm.float().unsqueeze(1)).sum(dim=-1) / qm.float().sum(dim=-1, keepdim=True).clamp(min=1.0))

        ss_k = top_ss.float()
        ds = ss_k[:, 0] - (ss_k[:, 1] if k > 1 else ss_k[:, 0])
        eta = torch.sigmoid(((tau - ds) / max(beta, 1e-4)).clamp(-20.0, 20.0)).unsqueeze(1)
        fin = (1.0 - eta) * ss_k + eta * (w1 * sv + w2 * sd)
        best_pos = torch.argmax(fin, dim=1)
        g_top1.append(top_idx[torch.arange(qs.size(0), device=device), best_pos].cpu().numpy())

    del gs, gv, gd, gm
    torch.cuda.empty_cache()

    p_s1 = np.concatenate(s1_top1, 0)
    p_g = np.concatenate(g_top1, 0)
    r1_s1 = (p_s1 == gt_idx).astype(np.float32)
    r1_g = (p_g == gt_idx).astype(np.float32)
    tsr_g = ((p_g != gt_idx) & (g_cl[p_g] == q_cl)).astype(np.float32)

    def _s(mask, arr):
        return round(float(arr[mask].mean() * 100.0), 2) if int(mask.sum()) > 0 else 0.0

    am = np.ones(len(q_ids), dtype=bool)
    return {
        "n_queries": len(q_ids),
        "n_gallery": len(g_ids),
        "s1_overall": _s(am, r1_s1),
        "gated_overall": _s(am, r1_g),
        "gain_pp": round(_s(am, r1_g) - _s(am, r1_s1), 2),
        "tsr": _s(am, tsr_g),
        "easy": _s(q_sl == "easy", r1_g),
        "volume": _s(q_sl == "volume", r1_g),
        "type_ar": _s(q_rt == "type_ar", r1_g),
        "type_scale": _s(q_rt == "type_scale", r1_g),
        "type_microtext": _s(q_rt == "type_microtext", r1_g),
        "flavor": _s(q_sl == "flavor", r1_g),
    }


def run_omnisku_stage2_ddp(args):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))
        device = torch.device(f"cuda:{local_rank}")
        is_ddp = True
    else:
        rank, world_size, local_rank = 0, 1, 0
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        is_ddp = False

    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)

    data_dir = Path(args.omnisku_dir)
    out_dir = Path(args.omnisku_out_dir)
    metrics_dir = Path(args.omnisku_metrics_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        metrics_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load zero-leakage Stage 2 subset & offline caches
    idx = load_omnisku_index(data_dir)
    cat_map = idx.get_stage2_catalog_map()  # 34,120 train_full catalog anchors
    real_recs = idx.get_stage2_train_records()
    sku_meta = idx.build_sku_meta_map()

    sorted_s2_skus = sorted(idx.stage2_sku_set)
    assert set(sorted_s2_skus).issubset(idx.sorted_train_set)
    assert set(sorted_s2_skus).isdisjoint(idx.test_unseen_skus | idx.test_coldstart_skus)

    # Load offline causal boxes (strictly train-only whitelist filtered)
    cb_path = Path(args.causal_boxes_json) if args.causal_boxes_json else (data_dir / "causal_boxes_catalog.json")
    all_cb = json.loads(cb_path.read_text(encoding="utf-8"))["boxes"]
    train_cb = {sid: all_cb[sid] for sid in sorted_s2_skus if sid in all_cb}
    assert set(train_cb.keys()).issubset(idx.sorted_train_set)

    # Load offline bilingual text embeds (ZERO text model loaded!)
    txt_cache_p = Path(args.text_embeds_pt) if args.text_embeds_pt else (data_dir / "stage2_text_embeds.pt")
    txt_payload = torch.load(txt_cache_p, map_location="cpu", weights_only=False)
    txt_sku_to_row = {s: i for i, s in enumerate(txt_payload["sku_ids"])}
    assert set(sorted_s2_skus).issubset(txt_sku_to_row.keys()) or args.smoke_subset, (
        "stage2_text_embeds.pt missing Stage 2 SKUs!"
    )

    if args.smoke_subset:
        # Restrict training records strictly to SKUs present in smoke text_embeds
        avail = sorted(s for s in sorted_s2_skus if s in txt_sku_to_row)
        avail_set = set(avail)
        sorted_s2_skus = avail
        cat_map = {s: cat_map[s] for s in avail}
        real_recs = [r for r in real_recs if r["sku_id"] in avail_set]
        train_cb = {s: train_cb[s] for s in avail if s in train_cb}

    # Align text tensors to sorted_s2_skus order
    order_rows = [txt_sku_to_row[s] for s in sorted_s2_skus]
    macro_emb = txt_payload["macro_text_emb"][order_rows]
    diff_emb = txt_payload["diff_text_emb"][order_rows]
    del txt_payload

    # Optional Stage 2 extreme-blur filtering (STRICTLY train real_recs ONLY — NEVER val_seen or test!)
    blur_filter_stats: dict = {"enabled": False}
    bf_pct = float(getattr(args, "blur_filter_pct", 0.0))
    bf_vol_pct = float(getattr(args, "blur_filter_vol_pct", -1.0))
    bf_json = getattr(args, "blur_scores_json", None)
    if bf_json is not None and (bf_pct > 0.0 or bf_vol_pct > 0.0):
        bf_eff_vol = bf_vol_pct if bf_vol_pct >= 0.0 else bf_pct
        assert 0.0 <= bf_pct < 0.8 and 0.0 <= bf_eff_vol < 0.8, (
            f"Invalid blur filter pcts: global={bf_pct}, vol={bf_eff_vol}"
        )
        bf_payload = json.loads(Path(bf_json).read_text(encoding="utf-8"))
        scores_map = bf_payload["scores"]
        # Compute thresholds STRICTLY from the current training real_recs q_scores (index 2)
        all_q = np.array([float(scores_map[r["sample_key"]][2]) for r in real_recs], dtype=np.float64)
        vol_mask = np.array(
            [r["cluster_type"] == "Volume-Confused" or r["subtype"] == "type_microtext" for r in real_recs],
            dtype=bool,
        )
        th_global = float(np.quantile(all_q, bf_pct)) if bf_pct > 0.0 else -1.0
        th_vol = float(np.quantile(all_q[vol_mask], bf_eff_vol)) if (bf_eff_vol > 0.0 and vol_mask.any()) else -1.0

        by_sku_recs: dict[str, list[dict]] = defaultdict(list)
        for r in real_recs:
            by_sku_recs[r["sku_id"]].append(r)

        kept_recs: list[dict] = []
        rescued_skus = 0
        slice_before: dict[str, int] = defaultdict(int)
        slice_after: dict[str, int] = defaultdict(int)
        slice_dropped: dict[str, int] = defaultdict(int)
        for sid in sorted_s2_skus:
            s_recs = by_sku_recs.get(sid, [])
            if not s_recs:
                continue
            scored = [(float(scores_map[r["sample_key"]][2]), r) for r in s_recs]
            s_kept = []
            for qs, r in scored:
                is_v = (r["cluster_type"] == "Volume-Confused" or r["subtype"] == "type_microtext")
                sl = "volume" if r["cluster_type"] == "Volume-Confused" else ("flavor" if r["cluster_type"] == "Flavor-Confused" else "easy")
                slice_before[sl] += 1
                if r["subtype"] == "type_microtext":
                    slice_before["type_microtext"] += 1
                th = th_vol if is_v else th_global
                if qs >= th:
                    s_kept.append(r)
                    slice_after[sl] += 1
                    if r["subtype"] == "type_microtext":
                        slice_after["type_microtext"] += 1
                else:
                    slice_dropped[sl] += 1
                    if r["subtype"] == "type_microtext":
                        slice_dropped["type_microtext"] += 1
            if not s_kept:
                # Fallback: keep single highest q_score real crop so 0 SKUs are ever dropped!
                best_r = max(scored, key=lambda x: x[0])[1]
                s_kept.append(best_r)
                rescued_skus += 1
                sl = "volume" if best_r["cluster_type"] == "Volume-Confused" else ("flavor" if best_r["cluster_type"] == "Flavor-Confused" else "easy")
                slice_after[sl] += 1
                slice_dropped[sl] = max(0, slice_dropped[sl] - 1)
                if best_r["subtype"] == "type_microtext":
                    slice_after["type_microtext"] += 1
                    slice_dropped["type_microtext"] = max(0, slice_dropped["type_microtext"] - 1)
            kept_recs.extend(s_kept)

        kept_skus = {r["sku_id"] for r in kept_recs}
        orig_skus = set(by_sku_recs.keys())
        assert kept_skus == orig_skus, f"Blur filter dropped SKUs: {len(orig_skus) - len(kept_skus)}"
        n_before = len(real_recs)
        real_recs = kept_recs
        blur_filter_stats = {
            "enabled": True,
            "blur_scores_json": str(bf_json),
            "blur_filter_pct": bf_pct,
            "blur_filter_vol_pct": bf_eff_vol,
            "th_global_q": round(th_global, 5),
            "th_vol_q": round(th_vol, 5),
            "n_before": n_before,
            "n_after": len(real_recs),
            "n_dropped": n_before - len(real_recs),
            "drop_pct_actual": round((n_before - len(real_recs)) * 100.0 / max(1, n_before), 2),
            "rescued_skus_fallback": rescued_skus,
            "by_slice": {
                sl: {
                    "before": slice_before[sl],
                    "after": slice_after[sl],
                    "dropped": slice_dropped[sl],
                    "drop_pct": round(slice_dropped[sl] * 100.0 / max(1, slice_before[sl]), 2),
                }
                for sl in sorted(slice_before.keys())
            },
        }
        if rank == 0:
            print(
                f"[Stage 2 BlurFilter] {n_before:,} -> {len(real_recs):,} "
                f"(dropped {blur_filter_stats['n_dropped']:,} / {blur_filter_stats['drop_pct_actual']:.2f}%, "
                f"th_global={th_global:.4f}, th_vol={th_vol:.4f}, rescued_skus={rescued_skus:,}) | "
                f"by_slice={blur_filter_stats['by_slice']}",
                flush=True,
            )

    # Unified records list: [catalog anchors ..., real crops ...]
    cat_recs = [cat_map[s] for s in sorted_s2_skus]
    all_records = cat_recs + real_recs
    cat_idx_by_sku = {s: i for i, s in enumerate(sorted_s2_skus)}
    real_idxs_by_sku: dict[str, list[int]] = defaultdict(list)
    for offset_i, r in enumerate(real_recs, start=len(cat_recs)):
        real_idxs_by_sku[r["sku_id"]].append(offset_i)

    sku_to_idx = {s: i for i, s in enumerate(sorted_s2_skus)}
    cluster_to_idx = {c: i for i, c in enumerate(sorted({idx.stage2_twin_skus[s]["cluster_id"] for s in sorted_s2_skus}))}
    route_to_idx = {rn: i for i, rn in enumerate(ROUTE_NAMES)}

    by_cl: dict[str, list[str]] = defaultdict(list)
    easy_skus: list[str] = []
    for s in sorted_s2_skus:
        m = idx.stage2_twin_skus[s]
        if m["cluster_type"] == "Easy":
            easy_skus.append(s)
        else:
            by_cl[m["cluster_id"]].append(s)
    twin_clusters = [sorted(v) for v in by_cl.values() if len(v) >= 2]
    if not easy_skus:
        easy_skus = sorted_s2_skus[: max(1, len(sorted_s2_skus) // 4)]
    if not twin_clusters:
        twin_clusters = [sorted_s2_skus[:2]]

    # Build deterministic stratified val_seen monitor subset (for fast per-epoch early stopping)
    # ZERO blur filtering is ever applied to val_seen!
    rng_m = random.Random(args.seed)
    val_all = idx.splits["val_seen"]
    assert len(val_all) == 97327 or args.smoke_subset or len(val_all) > 0
    if args.monitor_queries > 0 and args.monitor_queries < len(val_all):
        val_by_sub = defaultdict(list)
        for r in val_all:
            val_by_sub[r["subtype"]].append(r)
        mon_q = []
        tot = len(val_all)
        for st, items in sorted(val_by_sub.items()):
            take = max(1, int(round(args.monitor_queries * len(items) / tot)))
            mon_q.extend(rng_m.sample(items, min(take, len(items))))
        mon_q = mon_q[: args.monitor_queries]
    else:
        mon_q = list(val_all)

    s1_cat_map = idx.get_stage1_catalog_map()
    mon_needed_skus = {r["sku_id"] for r in mon_q}
    mon_needed_cids = {sku_meta[s]["cluster_id"] for s in mon_needed_skus}
    # Include all queried SKUs + their twin siblings in gallery
    mon_gal_skus = {s for s, rc in s1_cat_map.items() if s in mon_needed_skus or rc["cluster_id"] in mon_needed_cids}
    if len(mon_gal_skus) < args.monitor_gallery_min:
        extras = [s for s in sorted(s1_cat_map.keys()) if s not in mon_gal_skus]
        rng_m.shuffle(extras)
        mon_gal_skus.update(extras[: args.monitor_gallery_min - len(mon_gal_skus)])
    mon_gal = [s1_cat_map[s] for s in sorted(mon_gal_skus)]

    if rank == 0:
        print(
            f"[Stage 2 DDP] CF-Lite on OmniSKU-120K | world_size={world_size} "
            f"skus={len(sorted_s2_skus):,} (twin_cl={len(twin_clusters):,}, easy={len(easy_skus):,}) "
            f"causal_boxes={len(train_cb):,} twin:easy/gpu={args.twin_skus_per_gpu}:{args.easy_skus_per_gpu} "
            f"(K=2 -> {(args.twin_skus_per_gpu+args.easy_skus_per_gpu)*2} img/GPU, "
            f"{(args.twin_skus_per_gpu+args.easy_skus_per_gpu)*2*world_size} global) "
            f"epochs={args.epochs} bpe={args.batches_per_epoch} "
            f"cf_spec_only={args.cf_spec_only} cf_v={args.lambda_cf_vol} cf_s={args.lambda_cf_ser} "
            f"cov={args.beta_decorr} replay={args.lambda_replay} jepa={args.lambda_jepa} sig={args.lambda_siglip} "
            f"grad_ckpt=False monitor={len(mon_q):,}q/{len(mon_gal):,}g",
            flush=True,
        )

    # 2. Build VolDecNetV4SigLIP2 initialized from stage1_best.pt
    encoder = VolDecNetV4SigLIP2(
        backbone_name=args.backbone,
        lora_last_n=args.lora_last_n,
        lora_rank=args.lora_rank,
        ar_alpha=args.ar_alpha,
        use_ar_meta=True,
        branch_lora=args.branch_lora,
        branch_lora_rank=args.branch_lora_rank,
        use_grad_ckpt=False,
        stage1_ckpt=args.stage1_ckpt,
    ).to(device)

    n_train_enc = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    if rank == 0:
        print(
            f"[Stage 2 DDP] Loaded stage1_ckpt={args.stage1_ckpt} | "
            f"Pure-vision trainable params={n_train_enc/1e6:.3f}M (0 text / 0 JEPA params)",
            flush=True,
        )

    siglip_aux = DualGranularitySigLIP2Aux(
        series_dim=encoder.series_dim,
        detail_dim=encoder.detail_dim,
        twin_weight=4.0,
        precomputed_macro_emb=macro_emb,
        precomputed_diff_emb=diff_emb,
    ).to(device)
    jepa_aux = LatentJEPAPredictor(
        in_dim=encoder.hidden_dim,
        pred_dim=384,
        depth=2,
        heads=6,
        grid=args.size // encoder.patch_size,
        ema_decay=0.996,
    ).to(device)
    # input_mask_token is applied inside the frozen no_grad() ViT prefix, so it never receives grads
    jepa_aux.input_mask_token.requires_grad_(False)

    wrapper_raw = VolDecStage2DDPWrapper(
        encoder=encoder,
        siglip_aux=siglip_aux,
        jepa_aux=jepa_aux,
        rt_micro=route_to_idx["type_microtext"],
        rt_flav=route_to_idx["flavor"],
        args=args,
        is_ddp=is_ddp,
    ).to(device)
    wrapper_ddp = DDP(wrapper_raw, device_ids=[local_rank], find_unused_parameters=False) if is_ddp else wrapper_raw

    lora_params = [p for n, p in encoder.named_parameters() if p.requires_grad and n.startswith("backbone.") and "lora_" in n]
    head_params = [p for n, p in encoder.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
    aux_params = [p for p in siglip_aux.parameters() if p.requires_grad] + [p for p in jepa_aux.parameters() if p.requires_grad]
    lora_wd = args.lora_weight_decay if args.lora_weight_decay >= 0.0 else args.weight_decay
    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": args.lr_lora, "weight_decay": lora_wd},
        {"params": head_params, "lr": args.lr_head, "weight_decay": args.weight_decay},
        {"params": aux_params, "lr": args.lr_head, "weight_decay": args.weight_decay},
    ])
    total_steps = args.epochs * args.batches_per_epoch
    warmup_steps = max(1, int(total_steps * 0.05))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.02, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    all_grad_params = lora_params + head_params + aux_params

    ds = OmniSKUStage2Dataset(
        data_dir, all_records,
        size=args.size, patch_size=encoder.patch_size, is_train=True,
        homog_max_warp=args.homog_max_warp,
        sku_to_idx=sku_to_idx, cluster_to_idx=cluster_to_idx, route_to_idx=route_to_idx,
        flavor_hue_protect=args.flavor_hue_protect,
        causal_boxes=train_cb,
        cf_prob=args.cf_prob,
        cf_spec_only=args.cf_spec_only,
        tight_crop_pad_frac=float(getattr(args, "tight_crop_pad_frac", 0.03)),
        rot90_prob=float(getattr(args, "rot90_prob", 0.0)),
        wide_crop_prob=float(getattr(args, "wide_crop_prob", 0.0)),
    )

    best_mon_r1 = -1.0
    no_improve = 0
    history = []
    t_start = time.time()

    for ep in range(1, args.epochs + 1):
        rank_batches = build_stage2_rank_batches(
            cat_idx_by_sku, real_idxs_by_sku, twin_clusters, easy_skus,
            twin_skus_per_gpu=args.twin_skus_per_gpu,
            easy_skus_per_gpu=args.easy_skus_per_gpu,
            skus_per_cluster=args.skus_per_cluster,
            batches_per_epoch=args.batches_per_epoch,
            world_size=world_size, rank=rank, epoch=ep, seed=args.seed,
        )
        dl = DataLoader(
            ds, batch_sampler=rank_batches,
            num_workers=args.num_workers, pin_memory=True,
            persistent_workers=(args.num_workers > 0),
            prefetch_factor=2 if args.num_workers > 0 else None,
        )

        wrapper_ddp.train()
        torch.cuda.reset_peak_memory_stats(device)
        t_ep = time.time()
        ep_l = defaultdict(list)

        for step_idx, batch in enumerate(dl, start=1):
            xs = batch["x_series"].to(device, non_blocking=True)
            xv = batch["x_vol"].to(device, non_blocking=True)
            xd = batch["x_detail"].to(device, non_blocking=True)
            xv_cf = batch["x_vol_cf"].to(device, non_blocking=True)
            has_cf = batch["has_cf"].to(device, non_blocking=True)
            c_pm = batch["causal_patch_mask"].to(device, non_blocking=True)
            pm = batch["patch_mask"].to(device, non_blocking=True)
            gm = batch["geo_meta"].to(device, non_blocking=True)
            ys = batch["sku_label"].to(device, non_blocking=True)
            yc = batch["cluster_label"].to(device, non_blocking=True)
            yr = batch["route_label"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            loss, st = wrapper_ddp(xs, xv, xd, xv_cf, has_cf, c_pm, pm, gm, ys, yc, yr)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_grad_params, 2.0)
            opt.step()
            jepa_aux.update_ema()
            sched.step()

            for k, v in st.items():
                ep_l[k].append(float(v.item()))

            if rank == 0 and (step_idx == 1 or step_idx % 100 == 0 or step_idx == len(rank_batches)):
                pk_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                print(
                    f"  [S2 Ep {ep:02d}/{args.epochs} Step {step_idx:4d}/{len(rank_batches)}] "
                    f"tot={np.mean(ep_l['total'][-50:]):.3f} ser={np.mean(ep_l['ser'][-50:]):.3f} "
                    f"vol={np.mean(ep_l['vol'][-50:]):.3f} det={np.mean(ep_l['det'][-50:]):.3f} "
                    f"cfv={np.mean(ep_l['cf_v'][-50:]):.3f} jepa={np.mean(ep_l['jepa'][-50:]):.3f} "
                    f"sig={np.mean(ep_l['sig'][-50:]):.3f} rp={np.mean(ep_l['replay'][-50:]):.3f} "
                    f"cka={np.mean(ep_l['cka_sv'][-50:]):.3f} vram={pk_gb:.2f}GB",
                    flush=True,
                )

        ep_sec = time.time() - t_ep
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

        # Monitor val_seen Gated R@1
        t_ev = time.time()
        gf_m = extract_v4_distributed(encoder, data_dir, mon_gal, device, rank, world_size, is_ddp, batch_size=64, num_workers=6)
        qf_m = extract_v4_distributed(encoder, data_dir, mon_q, device, rank, world_size, is_ddp, batch_size=64, num_workers=6)
        mon_res = {}
        if rank == 0:
            mon_res = topk_gated_eval_gpu(
                qf_m, gf_m,
                [r["sku_id"] for r in mon_q],
                [r["sku_id"] for r in mon_gal],
                sku_meta, device,
                top_k=args.top_k, w1=args.default_w1, w2=args.default_w2,
                tau=args.default_tau, beta=args.default_beta,
            )
            mon_res["eval_sec"] = round(time.time() - t_ev, 1)
            print(
                f"[Stage 2 DDP] Ep {ep:02d}/{args.epochs} ({ep_sec/60:.1f}m, vram={peak_gb:.2f}GB, ev={mon_res['eval_sec']}s) | "
                f"val_seen_mon S1={mon_res['s1_overall']:.2f}% -> Gated={mon_res['gated_overall']:.2f}% ({mon_res['gain_pp']:+.2f} pp) | "
                f"Easy={mon_res['easy']:.2f}% Vol={mon_res['volume']:.2f}% (AR={mon_res['type_ar']:.2f}% SC={mon_res['type_scale']:.2f}% MT={mon_res['type_microtext']:.2f}%) "
                f"Flv={mon_res['flavor']:.2f}% TSR={mon_res['tsr']:.2f}%",
                flush=True,
            )
        obj = [mon_res]
        if is_ddp:
            dist.broadcast_object_list(obj, src=0)
        mon_res = obj[0]

        ep_rec = {
            "epoch": ep,
            "train_sec": round(ep_sec, 1),
            "peak_vram_gb": round(peak_gb, 2),
            "losses": {k: round(float(np.mean(v)), 5) for k, v in ep_l.items()},
            "val_seen_monitor": mon_res,
        }
        history.append(ep_rec)

        cur_r1 = float(mon_res["gated_overall"])
        improved = cur_r1 > best_mon_r1
        if improved:
            best_mon_r1 = cur_r1
            no_improve = 0
        else:
            no_improve += 1

        if rank == 0 and improved:
            enc_state = encoder.trainable_state_dict()
            bad = [k for k in enc_state if any(w in k.lower() for w in FORBIDDEN_KEYS)]
            assert len(bad) == 0, f"Forbidden keys leaked into stage2_best.pt: {bad}"
            assert len(enc_state) > 0, "Empty trainable state dict!"
            ckpt_p = out_dir / "stage2_best.pt"
            tmp_p = out_dir / "stage2_best.pt.tmp"
            torch.save({
                "trainable": enc_state,
                "arch": "voldec_v4_siglip2",
                "stage1_ckpt": str(args.stage1_ckpt),
                "epoch": ep,
                "val_seen_monitor": mon_res,
                "blur_filter_stats": blur_filter_stats,
                "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "history": history,
            }, tmp_p)
            os.replace(tmp_p, ckpt_p)
            print(f"  [Checkpoint] NEW BEST stage2_best.pt (ep={ep}, mon Gated R@1={best_mon_r1:.2f}%, keys={len(enc_state)}, forbidden=0)", flush=True)

        if rank == 0:
            (metrics_dir / "stage2_history.json").write_text(
                json.dumps({
                    "best_mon_gated_r1": best_mon_r1,
                    "blur_filter_stats": blur_filter_stats,
                    "history": history,
                    "total_sec": round(time.time() - t_start, 1),
                }, indent=2),
                encoding="utf-8",
            )

        if args.patience > 0 and no_improve >= args.patience:
            if rank == 0:
                print(f"[Stage 2 DDP] Early stopping triggered at ep={ep} (no improvement for {args.patience} epochs, best={best_mon_r1:.2f}%)", flush=True)
            break

    if rank == 0:
        print(f"\n[Stage 2 DDP] COMPLETE in {(time.time()-t_start)/60:.1f} min | Best monitor Gated R@1={best_mon_r1:.2f}%", flush=True)
    if is_ddp:
        dist.destroy_process_group()
