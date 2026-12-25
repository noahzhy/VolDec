"""Stage 4: Unified Acceptance Evaluation, Geometry/Causal Stress Tests, Purity & Latency Audit.

Evaluates on OmniSKU-120K:
  1. Standard Retrieval: val_seen (97,327 vs 51,051), test_unseen_clusters (5,497 vs 56,516 & 2,770),
     test_coldstart (5,385 vs 56,516 & 2,695), test_1shot (2,690 vs 56,516+2,690 & 2,690+2,690).
     Compares Zero-Shot SigLIP 2-Large-384, stage1_best.pt, and stage2_best.pt
     (Stage-1 z_series, z_vol-only, z_detail-only, and Top-50 Gated V4 + gain).
     Reranker params (w1, w2, tau, beta) tuned strictly on a 5,000-query val_seen dev subset!
  2. Geometry Stress Tests (600 Volume test_unseen_clusters queries):
     ±20% anisotropic horizontal stretch (sensitivity >= 10x vs forced-resize / B3')
     and 0% -> 12% top-down perspective tilt R@1 drop.
  3. Independent OCR Erasure Causal Masking Re-Verification (all 349 type_microtext test queries):
     z_vol Delta pos_sim (target < 0.004), Delta R@1, z_series Delta, z_detail Delta, Gated Delta.
  4. Engineering Purity & Latency Audit:
     stage1_best.pt & stage2_best.pt key checks, single/dual-GPU vision latency, and
     FAISS HNSW-1024 + Top-50 GPU FP16 Stage-2 rerank latency on the actual 56,516-SKU catalog.
  5. Writes JSON + full Markdown report.
"""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import re
import sys
import time

import faiss
import numpy as np
from PIL import Image
from rapidocr_onnxruntime import RapidOCR
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import SiglipVisionModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_causal_masking import (
    _NUM_UNIT_RE,
    clamp_box,
    corner_band_boxes,
    erase_boxes,
    sample_matched_random_boxes,
)
from voldec.data.omnisku_index import (
    GRAY_FILL,
    TarShardReader,
    crop_content_box,
    load_omnisku_index,
    load_sku_titles,
    meta_from_omnisku_real,
    tight_crop_catalog_to_lb128,
)
from voldec.data.transforms import (
    apply_anisotropic_stretch,
    apply_perspective_tilt,
    letterbox_with_meta,
    make_normalize,
    tight_crop_catalog,
    tight_crop_catalog_padded,
)
from voldec.models.voldec_net import linear_cka
from voldec.models.voldec_v4_siglip2 import VolDecNetV4SigLIP2
from voldec.retrieval.postproc import (
    apply_alpha_qe,
    apply_centering_whitening,
    apply_dba,
    compute_56k_error_attribution,
    compute_gallery_hubness_csls,
    fit_centering_whitening,
    retrieve_top5_with_csls,
    tune_zca_and_csls_on_dev,
)

FORBIDDEN = (
    "siglip", "jepa", "text", "predictor", "diff", "unet",
    "taesd", "dec1", "dec2", "locca", "shelf", "app_dec", "appearance",
)


class DirectLBDataset(Dataset):
    """Direct 384x384 gray-128 letterbox reader for Zero-Shot / Stage 1 evaluation.
    When tight_crop_catalog=True, applies tight_crop_catalog_padded -> LB-128 on catalog anchors.
    """

    def __init__(self, data_dir: Path, records: list[dict], tight_crop_catalog: bool = False, tight_crop_pad_frac: float = 0.03):
        self.reader = TarShardReader(data_dir)
        self.records = records
        self.tight_crop_catalog = bool(tight_crop_catalog)
        self.tight_crop_pad_frac = float(tight_crop_pad_frac)
        self.norm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        im = self.reader.read_rec(r)
        if self.tight_crop_catalog and r.get("is_catalog", False):
            im = tight_crop_catalog_to_lb128(im, r["content_box"], size=384, pad_frac=self.tight_crop_pad_frac, fill=GRAY_FILL)
        return self.norm(im)


class V4EvalDataset(Dataset):
    def __init__(self, data_dir: Path, records: list[dict], size: int = 384, patch_size: int = 16, stretch: float = 0.0, tilt: float = 0.0, force_resize: bool = False, tight_crop_pad_frac: float = 0.03):
        self.reader = TarShardReader(data_dir)
        self.records = records
        self.size = size
        self.patch_size = patch_size
        self.stretch = stretch
        self.tilt = tilt
        self.force_resize = force_resize
        self.tight_crop_pad_frac = float(tight_crop_pad_frac)
        self.norm = make_normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        im_384 = self.reader.read_rec(r)
        is_cat = bool(r["is_catalog"])
        body, _ = crop_content_box(im_384, r["content_box"])
        if is_cat:
            body_eff = tight_crop_catalog_padded(body, pad_frac=self.tight_crop_pad_frac)
        else:
            body_eff = body
            if self.stretch != 0.0:
                body_eff = apply_anisotropic_stretch(body_eff, self.stretch)
            if self.tilt > 0.0:
                body_eff = apply_perspective_tilt(body_eff, self.tilt)

        xs = self.norm(body_eff.resize((self.size, self.size), Image.BICUBIC))
        if self.force_resize:
            cv = body_eff.resize((self.size, self.size), Image.BICUBIC)
            g = self.size // self.patch_size
            gm = np.array([0.0, 0.5, 0.5, 1.0], dtype=np.float32)
            pm = np.ones((g, g), dtype=np.float32)
            xv = self.norm(cv)
        elif (not is_cat) and self.stretch == 0.0 and self.tilt == 0.0:
            # Direct read of pre-packed 384x384 gray-128 letterbox (ZERO re-resize!)
            gm, pm = meta_from_omnisku_real(r, size=self.size, patch_size=self.patch_size)
            xv = self.norm(im_384)
        else:
            cv, gm, pm = letterbox_with_meta(body_eff, size=self.size, fill=GRAY_FILL, patch_size=self.patch_size, tight_white=False)
            xv = self.norm(cv)
        return xs, xv, torch.from_numpy(pm), torch.from_numpy(gm)


def extract_single_vec_2gpu(
    backbone_path: str,
    stage1_ckpt: Path | None,
    data_dir: Path,
    records: list[dict],
    devices: list[torch.device],
    batch_size: int = 128,
    tight_crop_catalog: bool = False,
    tight_crop_pad_frac: float = 0.03,
) -> np.ndarray:
    """Fast multi-GPU feature extraction with a single main-thread DataLoader (fork-safe)."""
    if len(records) == 0:
        return np.zeros((0, 768), dtype=np.float16)
    models = []
    for dev in devices:
        m = SiglipVisionModel.from_pretrained(backbone_path, local_files_only=True, attn_implementation="sdpa")
        if stage1_ckpt is not None:
            ck = torch.load(str(stage1_ckpt), map_location="cpu", weights_only=False)
            m.load_state_dict(ck["unfrozen_backbone"], strict=False)
        models.append(m.to(dev).eval())
    dim = int(models[0].config.hidden_size)

    ds = DirectLBDataset(data_dir, records, tight_crop_catalog=tight_crop_catalog, tight_crop_pad_frac=tight_crop_pad_frac)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True)

    @torch.inference_mode()
    def _fwd(model, dev, xb):
        xb = xb.to(dev, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p = F.normalize(model(pixel_values=xb).pooler_output.float(), dim=-1)
        return p.to(torch.float16).cpu().numpy()

    out = []
    if len(devices) == 1:
        for xb in dl:
            out.append(_fwd(models[0], devices[0], xb))
    else:
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as ex:
            pending = []
            for bi, xb in enumerate(dl):
                gi = bi % len(devices)
                pending.append(ex.submit(_fwd, models[gi], devices[gi], xb))
                if len(pending) >= len(devices) * 2:
                    out.append(pending.pop(0).result())
            for fut in pending:
                out.append(fut.result())

    for m in models:
        del m
    torch.cuda.empty_cache()
    return np.concatenate(out, 0) if out else np.zeros((0, dim), dtype=np.float16)

def load_stage2_encoder(backbone: str, stage1_ckpt: Path | None, stage2_ckpt: Path, dev: torch.device) -> tuple[VolDecNetV4SigLIP2, dict]:
    ck = torch.load(str(stage2_ckpt), map_location="cpu", weights_only=False)
    ca = ck.get("args", {})
    s1_p = stage1_ckpt if stage1_ckpt is not None else ca.get("stage1_ckpt")
    m = VolDecNetV4SigLIP2(
        backbone_name=backbone,
        lora_last_n=int(ca.get("lora_last_n", 6)),
        lora_rank=int(ca.get("lora_rank", 16)),
        ar_alpha=float(ca.get("ar_alpha", 0.10)),
        use_ar_meta=True,
        branch_lora=bool(ca.get("branch_lora", True)),
        branch_lora_rank=int(ca.get("branch_lora_rank", 8)),
        use_grad_ckpt=False,
        stage1_ckpt=s1_p,
    ).to(dev)
    m.load_trainable_state_dict(ck["trainable"])
    m.eval()
    return m, ck


def extract_v4_2gpu(models: list[VolDecNetV4SigLIP2], devices: list[torch.device], data_dir: Path, records: list[dict], batch_size: int = 64, stretch: float = 0.0, tilt: float = 0.0, force_resize: bool = False, tight_crop_pad_frac: float = 0.03) -> dict:
    """Fast multi-GPU V4 extraction with a single main-thread DataLoader (fork-safe)."""
    s_dim = int(models[0].series_dim)
    v_dim = int(models[0].vol_dim)
    d_dim = int(models[0].detail_dim)
    d_tok = int(models[0].detail_grid * models[0].detail_grid)
    if len(records) == 0:
        return {
            "z_series": np.zeros((0, s_dim), np.float16),
            "z_vol": np.zeros((0, v_dim), np.float16),
            "z_detail": np.zeros((0, d_tok, d_dim), np.float16),
            "det_mask": np.zeros((0, d_tok), np.float16),
        }
    ds = V4EvalDataset(data_dir, records, 384, models[0].patch_size, stretch=stretch, tilt=tilt, force_resize=force_resize, tight_crop_pad_frac=tight_crop_pad_frac)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True)

    @torch.inference_mode()
    def _fwd(model, dev, batch):
        xs, xv, pm, gm = batch
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(
                xs.to(dev, non_blocking=True),
                xv.to(dev, non_blocking=True),
                pm.to(dev, non_blocking=True),
                gm.to(dev, non_blocking=True),
                x_detail=None,
            )
        return (
            out["z_series"].to(torch.float16).cpu().numpy(),
            out["z_vol"].to(torch.float16).cpu().numpy(),
            out["z_detail"].to(torch.float16).cpu().numpy(),
            out["det_mask"].to(torch.float16).cpu().numpy(),
        )

    parts = []
    if len(devices) == 1:
        for batch in dl:
            parts.append(_fwd(models[0], devices[0], batch))
    else:
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as ex:
            pending = []
            for bi, batch in enumerate(dl):
                gi = bi % len(devices)
                pending.append(ex.submit(_fwd, models[gi], devices[gi], batch))
                if len(pending) >= len(devices) * 2:
                    parts.append(pending.pop(0).result())
            for fut in pending:
                parts.append(fut.result())

    return {
        "z_series": np.concatenate([p[0] for p in parts], 0),
        "z_vol": np.concatenate([p[1] for p in parts], 0),
        "z_detail": np.concatenate([p[2] for p in parts], 0),
        "det_mask": np.concatenate([p[3] for p in parts], 0),
    }

@torch.inference_mode()
def eval_single_vec_gpu(q_emb: np.ndarray, g_emb: np.ndarray, q_ids: list[str], g_ids: list[str], sku_meta: dict, dev: torch.device, chunk: int = 1024) -> dict:
    g_cl_map = {c: i for i, c in enumerate(sorted({sku_meta[s]["cluster_id"] for s in g_ids}))}
    g_sku_map = {s: i for i, s in enumerate(sorted(set(g_ids) | set(q_ids)))}
    g_sku_arr = np.array([g_sku_map[s] for s in g_ids], dtype=np.int32)
    g_cl_arr = np.array([g_cl_map[sku_meta[s]["cluster_id"]] for s in g_ids], dtype=np.int32)
    q_sku_arr = np.array([g_sku_map[s] for s in q_ids], dtype=np.int32)
    q_cl_arr = np.array([g_cl_map.get(sku_meta[s]["cluster_id"], -1) for s in q_ids], dtype=np.int32)
    q_sl = np.array([sku_meta[s]["slice"] for s in q_ids])
    q_rt = np.array([sku_meta[s]["routing_type"] for s in q_ids])

    gt = torch.from_numpy(g_emb).to(dev, dtype=torch.float16)
    k = min(5, gt.size(0))
    top5_l = []
    for i in range(0, len(q_ids), chunk):
        qt = torch.from_numpy(q_emb[i : i + chunk]).to(dev, dtype=torch.float16)
        _, topi = torch.topk(torch.matmul(qt, gt.T), k=k, dim=1)
        top5_l.append(topi.cpu().numpy())
    del gt
    torch.cuda.empty_cache()

    top5 = np.concatenate(top5_l, 0)
    top5_skus = g_sku_arr[top5]
    r1 = (top5_skus[:, 0] == q_sku_arr).astype(np.float32)
    r5 = (top5_skus == q_sku_arr[:, None]).any(axis=1).astype(np.float32)
    tsr = ((top5_skus[:, 0] != q_sku_arr) & (g_cl_arr[top5[:, 0]] == q_cl_arr)).astype(np.float32)
    return _summarize_slices(r1, r5, None, tsr, q_sl, q_rt)


def _summarize_slices(r1, r5, ap, tsr, q_sl, q_rt) -> dict:
    def s(mask):
        n = int(mask.sum())
        if n == 0:
            return {"n": 0, "R@1": 0.0, "R@5": 0.0, "TSR": 0.0}
        d = {
            "n": n,
            "R@1": round(float(r1[mask].mean() * 100.0), 2),
            "R@5": round(float(r5[mask].mean() * 100.0), 2),
            "TSR": round(float(tsr[mask].mean() * 100.0), 2),
        }
        if ap is not None:
            d["mAP@50"] = round(float(ap[mask].mean() * 100.0), 2)
        return d

    am = np.ones(len(r1), dtype=bool)
    return {
        "overall": s(am),
        "easy": s(q_sl == "easy"),
        "volume": s(q_sl == "volume"),
        "flavor": s(q_sl == "flavor"),
        "type_ar": s(q_rt == "type_ar"),
        "type_scale": s(q_rt == "type_scale"),
        "type_microtext": s(q_rt == "type_microtext"),
    }


@torch.inference_mode()
def precompute_topk_candidates(qf: dict, gf: dict, dev: torch.device, top_k: int = 50, chunk: int = 256):
    """Return (top_idx, ss_k, sv_k, sd_k, s1_top1) strictly on Stage-1 Top-K candidates."""
    gs = torch.from_numpy(gf["z_series"]).to(dev, dtype=torch.float16)
    gv = torch.from_numpy(gf["z_vol"]).to(dev, dtype=torch.float16)
    gd = torch.from_numpy(gf["z_detail"]).to(dev, dtype=torch.float16)
    gm = torch.from_numpy(gf["det_mask"]).to(dev, dtype=torch.float16)
    k = min(top_k, gs.size(0))

    ti_l, ss_l, sv_l, sd_l = [], [], [], []
    for i in range(0, len(qf["z_series"]), chunk):
        qs = torch.from_numpy(qf["z_series"][i : i + chunk]).to(dev, dtype=torch.float16)
        qv = torch.from_numpy(qf["z_vol"][i : i + chunk]).to(dev, dtype=torch.float16)
        qd = torch.from_numpy(qf["z_detail"][i : i + chunk]).to(dev, dtype=torch.float16)
        qm = torch.from_numpy(qf["det_mask"][i : i + chunk]).to(dev, dtype=torch.float16)

        top_ss, top_idx = torch.topk(torch.matmul(qs, gs.T), k=k, dim=1)
        cand_v = gv[top_idx]
        sv = (cand_v * qv.unsqueeze(1)).sum(dim=-1).float()
        cand_d = gd[top_idx]
        cand_m = gm[top_idx]
        sim_d = torch.einsum("cpw,ckqw->ckpq", qd, cand_d)
        sim_d = sim_d.masked_fill(cand_m.unsqueeze(2) <= 0.5, -1e4)
        max_d = sim_d.max(dim=-1).values
        sd = (max_d.float() * qm.float().unsqueeze(1)).sum(dim=-1) / qm.float().sum(dim=-1, keepdim=True).clamp(min=1.0)

        ti_l.append(top_idx.cpu().numpy())
        ss_l.append(top_ss.float().cpu().numpy())
        sv_l.append(sv.cpu().numpy())
        sd_l.append(sd.cpu().numpy())

    del gs, gv, gd, gm
    torch.cuda.empty_cache()
    return (
        np.concatenate(ti_l, 0),
        np.concatenate(ss_l, 0),
        np.concatenate(sv_l, 0),
        np.concatenate(sd_l, 0),
    )


def score_topk_matrix(scores_k: np.ndarray, top_idx: np.ndarray, q_ids: list[str], g_ids: list[str], sku_meta: dict) -> dict:
    g_cl_map = {c: i for i, c in enumerate(sorted({sku_meta[s]["cluster_id"] for s in g_ids}))}
    g_sku_map = {s: i for i, s in enumerate(sorted(set(g_ids) | set(q_ids)))}
    g_sku_arr = np.array([g_sku_map[s] for s in g_ids], dtype=np.int32)
    g_cl_arr = np.array([g_cl_map[sku_meta[s]["cluster_id"]] for s in g_ids], dtype=np.int32)
    q_sku_arr = np.array([g_sku_map[s] for s in q_ids], dtype=np.int32)
    q_cl_arr = np.array([g_cl_map.get(sku_meta[s]["cluster_id"], -1) for s in q_ids], dtype=np.int32)
    q_sl = np.array([sku_meta[s]["slice"] for s in q_ids])
    q_rt = np.array([sku_meta[s]["routing_type"] for s in q_ids])

    order = np.argsort(-scores_k, axis=1)
    ranked_gi = np.take_along_axis(top_idx, order, axis=1)
    ranked_skus = g_sku_arr[ranked_gi]

    r1 = (ranked_skus[:, 0] == q_sku_arr).astype(np.float32)
    r5 = (ranked_skus[:, :5] == q_sku_arr[:, None]).any(axis=1).astype(np.float32)
    tsr = ((ranked_skus[:, 0] != q_sku_arr) & (g_cl_arr[ranked_gi[:, 0]] == q_cl_arr)).astype(np.float32)

    rel = (ranked_skus == q_sku_arr[:, None]).astype(np.float32)
    cs = np.cumsum(rel, axis=1)
    ranks = np.arange(1, rel.shape[1] + 1, dtype=np.float32)[None, :]
    tot_rel = np.maximum(rel.sum(axis=1), 1.0)
    ap = (cs * rel / ranks).sum(axis=1) / tot_rel
    return _summarize_slices(r1, r5, ap, tsr, q_sl, q_rt)


def apply_gate_k(ss_k, sv_k, sd_k, w1, w2, tau, beta):
    ds = ss_k[:, 0] - (ss_k[:, 1] if ss_k.shape[1] > 1 else ss_k[:, 0])
    eta = 1.0 / (1.0 + np.exp(-np.clip((tau - ds) / max(beta, 1e-4), -20.0, 20.0)))
    return (1.0 - eta[:, None]) * ss_k + eta[:, None] * (w1 * sv_k + w2 * sd_k), float(eta.mean())


def tune_gate_on_dev(top_idx, ss_k, sv_k, sd_k, q_ids, g_ids, sku_meta):
    g_sku_map = {s: i for i, s in enumerate(sorted(set(g_ids) | set(q_ids)))}
    g_sku_arr = np.array([g_sku_map[s] for s in g_ids], dtype=np.int32)
    q_sku_arr = np.array([g_sku_map[s] for s in q_ids], dtype=np.int32)
    best_acc = -1.0
    best_cfg = {"w1": 0.25, "w2": 0.75, "tau": 0.06, "beta": 0.06, "top_k": int(ss_k.shape[1])}
    for w1, w2 in [(0.15, 0.85), (0.25, 0.75), (0.40, 0.60), (0.55, 0.45), (0.70, 0.30)]:
        for tau in [0.06, 0.12, 0.20, 0.30]:
            for beta in [0.03, 0.06]:
                fin, _ = apply_gate_k(ss_k, sv_k, sd_k, w1, w2, tau, beta)
                top1_gi = top_idx[np.arange(len(q_ids)), np.argmax(fin, axis=1)]
                acc = float(np.mean(g_sku_arr[top1_gi] == q_sku_arr))
                if acc > best_acc:
                    best_acc = acc
                    best_cfg = {"w1": w1, "w2": w2, "tau": tau, "beta": beta, "top_k": int(ss_k.shape[1]), "dev_r1": round(acc * 100.0, 2)}
    return best_cfg


def eval_stage2_split(qf, gf, q_ids, g_ids, sku_meta, dev, cfg, top_k=50):
    ti, ss_k, sv_k, sd_k = precompute_topk_candidates(qf, gf, dev, top_k=top_k)
    m_s1 = score_topk_matrix(ss_k, ti, q_ids, g_ids, sku_meta)
    m_vol_top50 = score_topk_matrix(sv_k, ti, q_ids, g_ids, sku_meta)
    m_det_top50 = score_topk_matrix(sd_k, ti, q_ids, g_ids, sku_meta)
    fin_k, mean_eta = apply_gate_k(ss_k, sv_k, sd_k, cfg["w1"], cfg["w2"], cfg["tau"], cfg["beta"])
    m_gated = score_topk_matrix(fin_k, ti, q_ids, g_ids, sku_meta)

    # Full-gallery z_vol-only R@1 (exact single-vector 256-d)
    m_vol_full = eval_single_vec_gpu(qf["z_vol"], gf["z_vol"], q_ids, g_ids, sku_meta, dev)

    with torch.no_grad():
        n_c = min(4000, len(q_ids))
        zs = torch.from_numpy(qf["z_series"][:n_c]).float()
        zv = torch.from_numpy(qf["z_vol"][:n_c]).float()
        dm = torch.from_numpy(qf["det_mask"][:n_c]).float().unsqueeze(-1)
        zd = F.normalize((torch.from_numpy(qf["z_detail"][:n_c]).float() * dm).sum(dim=1) / dm.sum(dim=1).clamp(min=1.0), dim=-1)
        cka = {
            "sv": round(float(linear_cka(zs, zv).item()), 4),
            "sd": round(float(linear_cka(zs, zd).item()), 4),
            "vd": round(float(linear_cka(zv, zd).item()), 4),
        }

    return {
        "n_queries": len(q_ids),
        "n_gallery": len(g_ids),
        "stage1_z_series": m_s1,
        "z_vol_only_full": m_vol_full,
        "z_vol_top50": m_vol_top50,
        "z_detail_top50": m_det_top50,
        "gated_v4": m_gated,
        "gain_overall_pp": round(m_gated["overall"]["R@1"] - m_s1["overall"]["R@1"], 2),
        "mean_eta": round(mean_eta, 4),
        "branch_cka": cka,
    }


@torch.inference_mode()
def encode_pil_v4(model: VolDecNetV4SigLIP2, imgs_body: list[Image.Image], dev: torch.device, is_cat: bool = False, bs: int = 32, tight_crop_pad_frac: float = 0.03):
    norm = make_normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    zs, zv, zd, dm = [], [], [], []
    for i in range(0, len(imgs_body), bs):
        xs_l, xv_l, pm_l, gm_l = [], [], [], []
        for im in imgs_body[i : i + bs]:
            src = tight_crop_catalog_padded(im, pad_frac=tight_crop_pad_frac) if is_cat else im
            xs_l.append(norm(src.resize((384, 384), Image.BICUBIC)))
            cv, gm, pm = letterbox_with_meta(src, size=384, fill=GRAY_FILL, patch_size=model.patch_size, tight_white=False)
            xv_l.append(norm(cv))
            pm_l.append(torch.from_numpy(pm))
            gm_l.append(torch.from_numpy(gm))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(torch.stack(xs_l).to(dev), torch.stack(xv_l).to(dev), torch.stack(pm_l).to(dev), torch.stack(gm_l).to(dev), x_detail=None)
        zs.append(out["z_series"].float().cpu().numpy())
        zv.append(out["z_vol"].float().cpu().numpy())
        zd.append(out["z_detail"].float().cpu().numpy())
        dm.append(out["det_mask"].float().cpu().numpy())
    return {
        "z_series": np.concatenate(zs, 0),
        "z_vol": np.concatenate(zv, 0),
        "z_detail": np.concatenate(zd, 0),
        "det_mask": np.concatenate(dm, 0),
    }


@torch.inference_mode()
def run_geometry_stress(models, devices, data_dir, g_recs, q_vol_recs, g_ids, dev):
    print("\n=== [Stage 4] Geometry Stress: ±20% Stretch & 0%->12% Tilt ===", flush=True)
    s2i = {s: i for i, s in enumerate(g_ids)}
    gt = np.array([s2i[r["sku_id"]] for r in q_vol_recs])

    gf_s2 = extract_v4_2gpu(models, devices, data_dir, g_recs, batch_size=64)
    gv = gf_s2["z_vol"].astype(np.float32)

    # Also compute on-dataset forced-resize baseline drop (for same-dataset sensitivity ratio)
    gf_fr = extract_v4_2gpu(models, devices, data_dir, g_recs, batch_size=64, force_resize=True)
    gv_fr = gf_fr["z_vol"].astype(np.float32)
    q0_fr = extract_v4_2gpu(models, devices, data_dir, q_vol_recs, batch_size=64, force_resize=True)["z_vol"].astype(np.float32)
    qm20_fr = extract_v4_2gpu(models, devices, data_dir, q_vol_recs, batch_size=64, stretch=-0.20, force_resize=True)["z_vol"].astype(np.float32)
    fr_m20_drop = float((q0_fr @ gv_fr.T)[np.arange(len(gt)), gt].mean() - (qm20_fr @ gv_fr.T)[np.arange(len(gt)), gt].mean())
    b3p_ref_drop = 0.0013  # Historical B3' forced-resize reference from MVP-1K

    stretch_factors = [-0.20, -0.10, 0.0, 0.10, 0.20]
    tilt_factors = [0.0, 0.04, 0.08, 0.12]
    st_sim, st_r1, cached = [], [], []
    for sf in stretch_factors:
        qf = extract_v4_2gpu(models, devices, data_dir, q_vol_recs, batch_size=64, stretch=sf)
        qs = qf["z_series"].astype(np.float32)
        qv = qf["z_vol"].astype(np.float32)
        cached.append((qs, qv))
        sv = qv @ gv.T
        st_sim.append(round(float(sv[np.arange(len(gt)), gt].mean()), 4))
        st_r1.append(round(float((np.argmax(sv, axis=1) == gt).mean() * 100.0), 2))
    q0_s = cached[2][0]
    s_self = [round(float((qs * q0_s).sum(axis=1).mean()), 4) for qs, _ in cached]

    ti_sim, ti_r1 = [st_sim[2]], [st_r1[2]]
    for tf in tilt_factors[1:]:
        qf = extract_v4_2gpu(models, devices, data_dir, q_vol_recs, batch_size=64, tilt=tf)
        sv = qf["z_vol"].astype(np.float32) @ gv.T
        ti_sim.append(round(float(sv[np.arange(len(gt)), gt].mean()), 4))
        ti_r1.append(round(float((np.argmax(sv, axis=1) == gt).mean() * 100.0), 2))

    dm20 = round(st_sim[2] - st_sim[0], 4)
    out = {
        "n_queries": len(q_vol_recs),
        "n_gallery": len(g_recs),
        "stretch_factors": stretch_factors,
        "tilt_factors": tilt_factors,
        "vol_stretch_sim_gt": st_sim,
        "vol_stretch_r1": st_r1,
        "series_stretch_self_sim": s_self,
        "series_drop_m20_self": round(1.0 - s_self[0], 4),
        "vol_drop_m20_gt": dm20,
        "forced_resize_m20_drop_same_ds": round(fr_m20_drop, 4),
        "sensitivity_vs_b3p_ref": round(abs(dm20) / max(1e-4, b3p_ref_drop), 2),
        "sensitivity_vs_same_ds_fr": round(abs(dm20) / max(1e-4, abs(fr_m20_drop)), 2),
        "tilt_sim": ti_sim,
        "tilt_r1": ti_r1,
        "tilt_r1_drop_12_pp": round(ti_r1[0] - ti_r1[-1], 2),
    }
    print(
        f"  z_vol@0={st_r1[2]:.2f}% | -20% drop={dm20:.4f} "
        f"(vs B3'={out['sensitivity_vs_b3p_ref']:.2f}x, vs same-ds FR={out['sensitivity_vs_same_ds_fr']:.2f}x) | "
        f"z_series m20_self={out['series_drop_m20_self']:.4f} | tilt12={-out['tilt_r1_drop_12_pp']:+.2f} pp",
        flush=True,
    )
    return out


def run_ocr_masking_check(model, data_dir, mt_recs, gal_recs, g_ids, sku_meta, cfg, dev, tight_crop_pad_frac: float = 0.03):
    print(f"\n=== [Stage 4] Independent OCR Causal Masking Re-Check (n={len(mt_recs)}) ===", flush=True)
    reader = TarShardReader(data_dir)
    ocr = RapidOCR()
    rng = random.Random(42)
    imgs_orig, imgs_spec, imgs_ctrl, imgs_corner = [], [], [], []
    hit_mask = []
    for r in mt_recs:
        im_384 = reader.read_rec(r)
        body, _ = crop_content_box(im_384, r["content_box"])
        w, h = body.size
        res, _ = ocr(np.asarray(body))
        sboxes = []
        if res:
            for poly, txt, _c in res:
                if _NUM_UNIT_RE.search(str(txt)):
                    xs = [pt[0] for pt in poly]
                    ys = [pt[1] for pt in poly]
                    sboxes.append(clamp_box(min(xs), min(ys), max(xs), max(ys), w, h, pad=4))
        has_ocr = len(sboxes) > 0
        hit_mask.append(has_ocr)
        if not has_ocr:
            sboxes = corner_band_boxes(w, h)
        cboxes = sample_matched_random_boxes(w, h, sboxes, rng)
        b_corn = corner_band_boxes(w, h)
        imgs_orig.append(body)
        imgs_spec.append(erase_boxes(body, sboxes))
        imgs_ctrl.append(erase_boxes(body, cboxes))
        imgs_corner.append(erase_boxes(body, b_corn))

    cat_bodies = [crop_content_box(reader.read_rec(r), r["content_box"])[0] for r in gal_recs]
    gf = encode_pil_v4(model, cat_bodies, dev, is_cat=True, bs=64, tight_crop_pad_frac=tight_crop_pad_frac)
    reader.close()

    q_ids = [r["sku_id"] for r in mt_recs]
    s2i = {s: i for i, s in enumerate(g_ids)}
    gt_idx = np.array([s2i[s] for s in q_ids])
    hit_arr = np.array(hit_mask, dtype=bool)
    sub_idx = np.where(hit_arr)[0]

    def _branch_stats(sim, idx_sel):
        s_sel = sim[idx_sel]
        g_sel = gt_idx[idx_sel]
        r1 = float(np.mean(np.argmax(s_sel, axis=1) == g_sel) * 100.0)
        ps = float(s_sel[np.arange(len(g_sel)), g_sel].mean())
        return {"r1": round(r1, 2), "pos_sim": round(ps, 4)}

    cond_res_all, cond_res_ocr = {}, {}
    for cname, imgs in (("original", imgs_orig), ("spec_text_erased", imgs_spec), ("matched_area_random_control", imgs_ctrl), ("corner_band_erased", imgs_corner)):
        qf = encode_pil_v4(model, imgs, dev, is_cat=False, bs=64)
        ss = qf["z_series"] @ gf["z_series"].T
        sv = qf["z_vol"] @ gf["z_vol"].T
        # MaxSim on GPU
        gd = torch.from_numpy(gf["z_detail"]).to(dev, dtype=torch.float16)
        gm = torch.from_numpy(gf["det_mask"]).to(dev, dtype=torch.float16)
        sd_parts = []
        for i in range(0, len(imgs), 64):
            qd = torch.from_numpy(qf["z_detail"][i : i + 64]).to(dev, dtype=torch.float16)
            qm = torch.from_numpy(qf["det_mask"][i : i + 64]).to(dev, dtype=torch.float16)
            parts_j = []
            for j in range(0, gd.size(0), 256):
                sim_d = torch.einsum("qpd,gkd->qgpk", qd, gd[j : j + 256]).masked_fill((gm[j : j + 256] <= 0.5).unsqueeze(0).unsqueeze(2), -1e4)
                parts_j.append(((sim_d.max(dim=-1).values * qm.unsqueeze(1)).sum(dim=-1) / qm.sum(dim=-1, keepdim=True).clamp(min=1.0)).float().cpu().numpy())
            sd_parts.append(np.concatenate(parts_j, 1))
        sd = np.concatenate(sd_parts, 0)
        del gd, gm
        torch.cuda.empty_cache()

        k = min(cfg["top_k"], len(g_ids))
        top_idx = np.argpartition(-ss, k - 1, axis=1)[:, :k]
        ss_k = np.take_along_axis(ss, top_idx, axis=1)
        sv_k = np.take_along_axis(sv, top_idx, axis=1)
        sd_k = np.take_along_axis(sd, top_idx, axis=1)
        fin_k, _ = apply_gate_k(ss_k, sv_k, sd_k, cfg["w1"], cfg["w2"], cfg["tau"], cfg["beta"])
        fin = ss.copy() - 10.0
        for i in range(len(q_ids)):
            fin[i, top_idx[i]] = fin_k[i]

        all_i = np.arange(len(q_ids))
        cond_res_all[cname] = {b: _branch_stats(m, all_i) for b, m in (("z_vol", sv), ("z_series", ss), ("z_detail", sd), ("gated_v4", fin))}
        if len(sub_idx) > 0:
            cond_res_ocr[cname] = {b: _branch_stats(m, sub_idx) for b, m in (("z_vol", sv), ("z_series", ss), ("z_detail", sd), ("gated_v4", fin))}

    def _deltas(d):
        return {
            b: {
                "orig_r1": d["original"][b]["r1"],
                "erased_r1": d["spec_text_erased"][b]["r1"],
                "delta_r1": round(d["spec_text_erased"][b]["r1"] - d["original"][b]["r1"], 2),
                "delta_pos_sim": round(d["spec_text_erased"][b]["pos_sim"] - d["original"][b]["pos_sim"], 4),
                "ctrl_delta_r1": round(d["matched_area_random_control"][b]["r1"] - d["original"][b]["r1"], 2),
            }
            for b in ("z_vol", "z_series", "z_detail", "gated_v4")
        }

    out = {
        "n_all": len(mt_recs),
        "n_ocr_localized": int(len(sub_idx)),
        "all_deltas": _deltas(cond_res_all),
        "ocr_deltas": _deltas(cond_res_ocr) if cond_res_ocr else {},
    }
    od = out["ocr_deltas"] if out["ocr_deltas"] else out["all_deltas"]
    print(
        f"  [OCR n={len(sub_idx)}/{len(mt_recs)}] "
        f"z_vol Δ={od['z_vol']['delta_r1']:+.2f}pp (Δpos_sim={od['z_vol']['delta_pos_sim']:+.4f}) | "
        f"z_ser Δ={od['z_series']['delta_r1']:+.2f}pp | z_det Δ={od['z_detail']['delta_r1']:+.2f}pp | "
        f"Gated Δ={od['gated_v4']['delta_r1']:+.2f}pp",
        flush=True,
    )
    return out


def run_latency_and_purity_audit(stage1_ckpt: Path, stage2_ckpt: Path, models: list[VolDecNetV4SigLIP2], gf_full: dict, qf_sample: dict, devices: list[torch.device]) -> dict:
    model = models[0]
    print("\n=== [Stage 4] Purity & Latency Audit ===", flush=True)
    ck1 = torch.load(str(stage1_ckpt), map_location="cpu", weights_only=False)
    s1_keys = list(ck1["unfrozen_backbone"].keys())
    s1_bad = [k for k in s1_keys if "optimizer" in k.lower()]

    ck2 = torch.load(str(stage2_ckpt), map_location="cpu", weights_only=False)
    s2_keys = list(ck2["trainable"].keys())
    s2_bad = [k for k in s2_keys if any(w in k.lower() for w in FORBIDDEN)]
    s2_params = sum(v.numel() for v in ck2["trainable"].values())
    assert len(s1_bad) == 0, f"stage1 optimizer leak: {s1_bad}"
    assert len(s2_bad) == 0, f"stage2 forbidden leak: {s2_bad}"

    # Single-GPU vision encoder latency (BS=1 & BS=32)
    dev0 = devices[0]
    enc_lat = {}
    for bs in (1, 32):
        xs = torch.randn(bs, 3, 384, 384, device=dev0)
        xv = torch.randn(bs, 3, 384, 384, device=dev0)
        pm = torch.ones(bs, 24, 24, device=dev0)
        gm = torch.zeros(bs, 4, device=dev0)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(3):
                _ = model(xs, xv, pm, gm)
            torch.cuda.synchronize(dev0)
            t0 = time.perf_counter()
            n_it = 15 if bs == 1 else 8
            for _ in range(n_it):
                _ = model(xs, xv, pm, gm)
            torch.cuda.synchronize(dev0)
        ms = (time.perf_counter() - t0) * 1000.0 / n_it
        enc_lat[f"bs{bs}_ms_per_batch"] = round(ms, 2)
        enc_lat[f"bs{bs}_ms_per_img"] = round(ms / bs, 2)

    # Dual-GPU concurrent vision encoder latency (BS=32x2)
    dual_enc_lat = None
    if len(devices) >= 2 and len(models) >= 2:
        import concurrent.futures
        bs_d = 32
        d_inputs = [
            (
                torch.randn(bs_d, 3, 384, 384, device=d),
                torch.randn(bs_d, 3, 384, 384, device=d),
                torch.ones(bs_d, 24, 24, device=d),
                torch.zeros(bs_d, 4, device=d),
            )
            for d in devices[:2]
        ]

        @torch.inference_mode()
        def _run_enc_once(m, d, inp):
            xs_d, xv_d, pm_d, gm_d = inp
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = m(xs_d, xv_d, pm_d, gm_d)
            torch.cuda.synchronize(d)

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            for _ in range(3):
                futs = [ex.submit(_run_enc_once, models[i], devices[i], d_inputs[i]) for i in range(2)]
                for f in futs:
                    f.result()
            n_it = 8
            t0 = time.perf_counter()
            for _ in range(n_it):
                futs = [ex.submit(_run_enc_once, models[i], devices[i], d_inputs[i]) for i in range(2)]
                for f in futs:
                    f.result()
            ms_2gpu = (time.perf_counter() - t0) * 1000.0 / n_it
        tot_bs = bs_d * 2
        dual_enc_lat = {
            "bs_total": tot_bs,
            "ms_per_batch": round(ms_2gpu, 2),
            "ms_per_img": round(ms_2gpu / tot_bs, 2),
            "img_per_sec": round(tot_bs * 1000.0 / max(1e-3, ms_2gpu), 1),
        }

    # FAISS HNSW-1024 + Top-50 GPU FP16 Stage-2 rerank latency on actual catalog
    gs = np.ascontiguousarray(gf_full["z_series"].astype(np.float32))
    gv_t = torch.from_numpy(gf_full["z_vol"]).to(dev0, dtype=torch.float16)
    gd_t = torch.from_numpy(gf_full["z_detail"]).to(dev0, dtype=torch.float16)
    idx = faiss.IndexHNSWFlat(gs.shape[1], 16, faiss.METRIC_INNER_PRODUCT)
    idx.hnsw.efConstruction = 200
    idx.hnsw.efSearch = 64
    t_b = time.perf_counter()
    idx.add(gs)
    build_s = round(time.perf_counter() - t_b, 2)

    n_q = min(300, len(qf_sample["z_series"]))
    q_s = np.ascontiguousarray(qf_sample["z_series"][:n_q].astype(np.float32))
    q_v = qf_sample["z_vol"][:n_q]
    q_d = qf_sample["z_detail"][:n_q]
    k = min(50, len(gs))
    for i in range(20):
        _, I = idx.search(q_s[i : i + 1], k)
        _ = torch.mv(gv_t[torch.from_numpy(I[0]).to(dev0)], torch.from_numpy(q_v[i]).to(dev0, dtype=torch.float16))
    torch.cuda.synchronize(dev0)

    s1_ms, s2_ms, tot_ms = [], [], []
    for i in range(n_q):
        t0 = time.perf_counter()
        D, I = idx.search(q_s[i : i + 1], k)
        t1 = time.perf_counter()
        it = torch.from_numpy(I[0]).to(dev0, dtype=torch.long)
        qv_t = torch.from_numpy(q_v[i]).to(dev0, dtype=torch.float16)
        qd_t = torch.from_numpy(q_d[i]).to(dev0, dtype=torch.float16)
        sv_t = torch.mv(gv_t[it], qv_t)
        sd_t = torch.matmul(gd_t[it], qd_t.T).max(dim=1).values.mean(dim=1)
        _ = 0.25 * sv_t + 0.75 * sd_t
        torch.cuda.synchronize(dev0)
        t2 = time.perf_counter()
        s1_ms.append((t1 - t0) * 1000.0)
        s2_ms.append((t2 - t1) * 1000.0)
        tot_ms.append((t2 - t0) * 1000.0)
    del gv_t, gd_t
    torch.cuda.empty_cache()

    def pct(a):
        return {
            "p50_ms": round(float(np.percentile(a, 50)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3),
            "p99_ms": round(float(np.percentile(a, 99)), 3),
        }

    out = {
        "stage1_ckpt": {
            "path": str(stage1_ckpt),
            "size_mb": round(stage1_ckpt.stat().st_size / 1024 / 1024, 1),
            "n_keys": len(s1_keys),
            "optimizer_keys": len(s1_bad),
            "best_epoch": ck1.get("epoch"),
        },
        "stage2_ckpt": {
            "path": str(stage2_ckpt),
            "size_mb": round(stage2_ckpt.stat().st_size / 1024 / 1024, 1),
            "n_keys": len(s2_keys),
            "trainable_M": round(s2_params / 1e6, 3),
            "forbidden_keys": len(s2_bad),
            "best_epoch": ck2.get("epoch"),
            "zero_text_jepa_latency": True,
        },
        "encoder_latency_single_gpu": enc_lat,
        "encoder_latency_dual_gpu": dual_enc_lat,
        "retrieval_hnsw1024_gpu_fp16": {
            "n_gallery": len(gs),
            "hnsw_build_sec": build_s,
            "top_k": k,
            "stage1_hnsw": pct(s1_ms),
            "stage2_rerank": pct(s2_ms),
            "total": pct(tot_ms),
        },
    }
    dual_str = (
        f" | dual BS64={dual_enc_lat['ms_per_img']}ms/img ({dual_enc_lat['img_per_sec']}img/s)"
        if dual_enc_lat else ""
    )
    print(
        f"  stage1={out['stage1_ckpt']['size_mb']}MB (opt_keys=0) | "
        f"stage2={out['stage2_ckpt']['size_mb']}MB ({len(s2_keys)} keys, {out['stage2_ckpt']['trainable_M']}M, forbidden=0) | "
        f"enc BS1={enc_lat['bs1_ms_per_img']}ms BS32={enc_lat['bs32_ms_per_img']}ms/img{dual_str} | "
        f"HNSW+S2 ({len(gs):,}) P50={out['retrieval_hnsw1024_gpu_fp16']['total']['p50_ms']}ms P99={out['retrieval_hnsw1024_gpu_fp16']['total']['p99_ms']}ms",
        flush=True,
    )
    return out


def write_markdown_report(res: dict, out_md: Path):
    def fmt_row(label, m_s1, m_g, gain, m_vol=None):
        v_str = f"{m_vol['volume']['R@1']:.2f}%" if m_vol else "—"
        return (
            f"| {label} | {m_s1['overall']['R@1']:.2f}% | **{m_g['overall']['R@1']:.2f}%** | "
            f"{gain:+.2f} pp | {m_g['volume']['R@1']:.2f}% | {m_g['type_microtext']['R@1']:.2f}% | "
            f"{m_g['flavor']['R@1']:.2f}% | {m_g['overall']['TSR']:.2f}% | {v_str} |"
        )

    lines = [
        "# OmniSKU-120K 双阶段自动化流水线验收报告（Stage 1 + VolDec-V4 `s2l_v4_frp + CF-Lite`）",
        "",
        f"> **数据集**：`data/omnisku120k`（106,253 SKU / 916,532 图，严格按 `sorted_train_skus.json` 与 `stage2_twin_skus.json` 防泄漏过滤）  ",
        f"> **重排超参（仅在 `val_seen` dev 子集调优）**：`{json.dumps(res['reranker_cfg'])}`",
        "",
        "## 1. 标准检索指标总表",
        "",
        "| 评测集（查询 / 底库） | Stage-1 (`z_series`) | **Gated V4 Ov R@1** | Gain | Volume R@1 | MicroText R@1 | Flavor R@1 | TSR ↓ | `z_vol` 单分支(Vol) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key, title in (
        ("val_seen", "`val_seen` (vs 51,051 train catalog)"),
        ("test_unseen_full_gal", "`test_unseen_clusters` (vs 56,516 full catalog)"),
        ("test_unseen_split_gal", "`test_unseen_clusters` (vs 2,770 split catalog)"),
        ("test_coldstart_full_gal", "`test_coldstart` (vs 56,516 full catalog)"),
        ("test_coldstart_split_gal", "`test_coldstart` (vs 2,695 split catalog)"),
        ("test_1shot_full_gal", "`test_1shot` (vs 56,516+2,690 full gallery)"),
        ("test_1shot_split_gal", "`test_1shot` (vs 2,690+2,690 split gallery)"),
    ):
        d = res["stage2"].get(key)
        if d:
            lines.append(fmt_row(title, d["stage1_z_series"], d["gated_v4"], d["gain_overall_pp"], d["z_vol_only_full"]))

    lines += [
        "",
        "### 基线对照（Zero-Shot `SigLIP 2-Large-384` vs `Stage 1` vs `Stage 2 Gated`）",
        "",
        "| 评测集 | Zero-Shot R@1 | Stage-1 Best R@1 | Stage-2 `z_series` R@1 | Stage-2 Gated R@1 | Stage-2 CKA (`sv/sd/vd`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key, title in (
        ("val_seen", "`val_seen`"),
        ("test_unseen_full_gal", "`test_unseen_clusters` (full gal)"),
        ("test_coldstart_full_gal", "`test_coldstart` (full gal)"),
        ("test_1shot_full_gal", "`test_1shot` (full gal)"),
    ):
        zs = res.get("zeroshot", {}).get(key, {}).get("overall", {}).get("R@1", 0.0)
        s1 = res.get("stage1", {}).get(key, {}).get("overall", {}).get("R@1", 0.0)
        s2 = res["stage2"].get(key, {})
        if s2:
            c = s2["branch_cka"]
            lines.append(
                f"| {title} | {zs:.2f}% | {s1:.2f}% | {s2['stage1_z_series']['overall']['R@1']:.2f}% | "
                f"**{s2['gated_v4']['overall']['R@1']:.2f}%** | `{c['sv']}/{c['sd']}/{c['vd']}` |"
            )

    g = res["geometry_stress"]
    cm = res["causal_masking"]
    od = cm["ocr_deltas"] if cm.get("ocr_deltas") else cm["all_deltas"]
    pa = res["purity_and_latency"]
    ret = pa["retrieval_hnsw1024_gpu_fp16"]

    lines += [
        "",
        "## 2. 几何与因果防作弊压测",
        "",
        "| 压测项 | 实测结果 | 目标 / 备注 |",
        "| :--- | :--- | :--- |",
        f"| `±20%` 非等比拉伸 (`z_vol` -20% sim drop) | `{g['vol_drop_m20_gt']:.4f}` | vs `B3'` 倍率 **`{g['sensitivity_vs_b3p_ref']:.2f}×`** / 同数据集 FR **`{g['sensitivity_vs_same_ds_fr']:.2f}×`**（目标 `≥ 10×`） |",
        f"| `z_series` `-20%` 拉伸自相似跌落 | `{g['series_drop_m20_self']:.4f}` | 越小越稳 |",
        f"| `12%` 透视倾斜 `z_vol` R@1 跌落 | **`{-g['tilt_r1_drop_12_pp']:+.2f} pp`** | `0%={g['tilt_r1'][0]:.2f}% → 12%={g['tilt_r1'][-1]:.2f}%` |",
        f"| 独立 OCR 抹除 (`n={cm['n_ocr_localized']}/{cm['n_all']}`) `z_vol` Δpos_sim | **`{od['z_vol']['delta_pos_sim']:+.4f}`** | ΔR@1=`{od['z_vol']['delta_r1']:+.2f} pp`（目标 `< 0.004`） |",
        f"| 独立 OCR 抹除 `z_series` / `z_detail` / `Gated` ΔR@1 | `{od['z_series']['delta_r1']:+.2f}` / `{od['z_detail']['delta_r1']:+.2f}` / `{od['gated_v4']['delta_r1']:+.2f} pp` | 随机面积对照 `z_detail` Δ=`{od['z_detail']['ctrl_delta_r1']:+.2f} pp` |",
        "",
        "## 3. 工程纯度与延迟审计",
        "",
        f"- **`stage1_best.pt`**：`{pa['stage1_ckpt']['size_mb']} MB`，解冻键数 `{pa['stage1_ckpt']['n_keys']}`，优化器键残留 **`{pa['stage1_ckpt']['optimizer_keys']}`**，最佳 Epoch `{pa['stage1_ckpt']['best_epoch']}`。",
        f"- **`stage2_best.pt`**：`{pa['stage2_ckpt']['size_mb']} MB`，键数 **`{pa['stage2_ckpt']['n_keys']}`**（`{pa['stage2_ckpt']['trainable_M']}M` 参数），禁用辅助键残留 **`{pa['stage2_ckpt']['forbidden_keys']}`**，推理期文本/JEPA 延迟 **`0 ms`**。",
        f"- **视觉编码延迟（单卡 L20 BF16）**：`BS=1` **`{pa['encoder_latency_single_gpu']['bs1_ms_per_img']} ms/img`**，`BS=32` **`{pa['encoder_latency_single_gpu']['bs32_ms_per_img']} ms/img`**。"
        + (
            f"\n- **视觉编码延迟（双卡 2× L20 BF16 并发）**：`BS=32×2=64` **`{pa['encoder_latency_dual_gpu']['ms_per_img']} ms/img`**（**`{pa['encoder_latency_dual_gpu']['img_per_sec']} img/s`**）。"
            if pa.get("encoder_latency_dual_gpu") else ""
        ),
        f"- **检索延迟（HNSW-1024 + Top-50 GPU FP16，`{ret['n_gallery']:,}` SKU 底库）**：Stage-1 P50/P99 = `{ret['stage1_hnsw']['p50_ms']}/{ret['stage1_hnsw']['p99_ms']} ms`，Stage-2 P50/P99 = `{ret['stage2_rerank']['p50_ms']}/{ret['stage2_rerank']['p99_ms']} ms`，**End-to-End P50/P99 = `{ret['total']['p50_ms']}/{ret['total']['p99_ms']} ms`**。",
        "",
    ]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")


def eval_single_vec_from_top5(top5: np.ndarray, q_ids: list[str], g_ids: list[str], sku_meta: dict) -> dict:
    g_cl_map = {c: i for i, c in enumerate(sorted({sku_meta[s]["cluster_id"] for s in g_ids}))}
    g_sku_map = {s: i for i, s in enumerate(sorted(set(g_ids) | set(q_ids)))}
    g_sku_arr = np.array([g_sku_map[s] for s in g_ids], dtype=np.int32)
    g_cl_arr = np.array([g_cl_map[sku_meta[s]["cluster_id"]] for s in g_ids], dtype=np.int32)
    q_sku_arr = np.array([g_sku_map[s] for s in q_ids], dtype=np.int32)
    q_cl_arr = np.array([g_cl_map.get(sku_meta[s]["cluster_id"], -1) for s in q_ids], dtype=np.int32)
    q_sl = np.array([sku_meta[s]["slice"] for s in q_ids])
    q_rt = np.array([sku_meta[s]["routing_type"] for s in q_ids])
    top5_skus = g_sku_arr[top5]
    r1 = (top5_skus[:, 0] == q_sku_arr).astype(np.float32)
    r5 = (top5_skus == q_sku_arr[:, None]).any(axis=1).astype(np.float32)
    tsr = ((top5_skus[:, 0] != q_sku_arr) & (g_cl_arr[top5[:, 0]] == q_cl_arr)).astype(np.float32)
    return _summarize_slices(r1, r5, None, tsr, q_sl, q_rt)


@torch.inference_mode()
def run_hybrid_eval(s1_q: np.ndarray, s1_g: np.ndarray, s2_qf: dict, s2_gf: dict, q_ids: list[str], g_ids: list[str], sku_meta: dict, dev: torch.device, cfg: dict, top_k: int = 50, chunk: int = 256, hubness_r_g: np.ndarray | None = None, csls_lam: float = 0.0):
    """Stage 1 Top-K recall (optional CSLS) + Stage 2 (z_vol + z_detail) gated rerank."""
    gs = torch.from_numpy(s1_g).to(dev, dtype=torch.float16)
    gv = torch.from_numpy(s2_gf["z_vol"]).to(dev, dtype=torch.float16)
    gd = torch.from_numpy(s2_gf["z_detail"]).to(dev, dtype=torch.float16)
    gm = torch.from_numpy(s2_gf["det_mask"]).to(dev, dtype=torch.float16)
    rg_t = torch.from_numpy((csls_lam * hubness_r_g).astype(np.float32)).to(dev) if (hubness_r_g is not None and csls_lam != 0.0) else None
    k = min(top_k, gs.size(0))
    ti_l, ss_l, sv_l, sd_l = [], [], [], []
    for i in range(0, len(q_ids), chunk):
        qs = torch.from_numpy(s1_q[i : i + chunk]).to(dev, dtype=torch.float16)
        qv = torch.from_numpy(s2_qf["z_vol"][i : i + chunk]).to(dev, dtype=torch.float16)
        qd = torch.from_numpy(s2_qf["z_detail"][i : i + chunk]).to(dev, dtype=torch.float16)
        qm = torch.from_numpy(s2_qf["det_mask"][i : i + chunk]).to(dev, dtype=torch.float16)
        sim_s = torch.matmul(qs, gs.T).float()
        if rg_t is not None:
            sim_s = sim_s - rg_t.unsqueeze(0)
        top_ss, top_idx = torch.topk(sim_s, k=k, dim=1)
        sv = (gv[top_idx] * qv.unsqueeze(1)).sum(dim=-1).float()
        sim_d = torch.einsum("cpw,ckqw->ckpq", qd, gd[top_idx]).masked_fill(gm[top_idx].unsqueeze(2) <= 0.5, -1e4)
        sd = (sim_d.max(dim=-1).values.float() * qm.float().unsqueeze(1)).sum(dim=-1) / qm.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
        ti_l.append(top_idx.cpu().numpy())
        ss_l.append(top_ss.cpu().numpy())
        sv_l.append(sv.cpu().numpy())
        sd_l.append(sd.cpu().numpy())
    del gs, gv, gd, gm
    if rg_t is not None:
        del rg_t
    torch.cuda.empty_cache()
    ti = np.concatenate(ti_l, 0)
    ss_k = np.concatenate(ss_l, 0)
    sv_k = np.concatenate(sv_l, 0)
    sd_k = np.concatenate(sd_l, 0)
    ds = ss_k[:, 0] - (ss_k[:, 1] if ss_k.shape[1] > 1 else ss_k[:, 0])
    eta = 1.0 / (1.0 + np.exp(-np.clip((cfg["tau"] - ds) / max(cfg["beta"], 1e-4), -20.0, 20.0)))
    gamma = float(cfg.get("gamma", 1.0))
    fin = (1.0 - gamma * eta[:, None]) * ss_k + (gamma * eta[:, None]) * (cfg["w1"] * sv_k + cfg["w2"] * sd_k)
    return score_topk_matrix(fin, ti, q_ids, g_ids, sku_meta), (ti, ss_k, sv_k, sd_k)


def tune_hybrid_gate_on_dev(ti, ss_k, sv_k, sd_k, q_ids, g_ids, sku_meta):
    g_sku_map = {s: i for i, s in enumerate(sorted(set(g_ids) | set(q_ids)))}
    g_sku_arr = np.array([g_sku_map[s] for s in g_ids], dtype=np.int32)
    q_sku_arr = np.array([g_sku_map[s] for s in q_ids], dtype=np.int32)
    best_acc = -1.0
    best_cfg = {"w1": 0.25, "w2": 0.75, "tau": 0.03, "beta": 0.06, "gamma": 0.30, "top_k": int(ss_k.shape[1])}
    ds = ss_k[:, 0] - (ss_k[:, 1] if ss_k.shape[1] > 1 else ss_k[:, 0])
    for w1, w2 in [(0.25, 0.75), (0.40, 0.60), (0.15, 0.85)]:
        rer = w1 * sv_k + w2 * sd_k
        for tau in [0.03, 0.06, 0.10]:
            eta = 1.0 / (1.0 + np.exp(-np.clip((tau - ds) / 0.06, -20.0, 20.0)))
            for gamma in [0.15, 0.30, 0.50, 0.75]:
                fin = (1.0 - gamma * eta[:, None]) * ss_k + (gamma * eta[:, None]) * rer
                top1_gi = ti[np.arange(len(q_ids)), np.argmax(fin, axis=1)]
                acc = float(np.mean(g_sku_arr[top1_gi] == q_sku_arr))
                if acc > best_acc:
                    best_acc = acc
                    best_cfg = {"w1": w1, "w2": w2, "tau": tau, "beta": 0.06, "gamma": gamma, "top_k": int(ss_k.shape[1]), "dev_r1": round(acc * 100.0, 2)}
    return best_cfg


def run_postproc_suite(
    g_full_e: np.ndarray,
    g_seen_e: np.ndarray,
    q_vs_e: np.ndarray,
    q_un_e: np.ndarray,
    q_co_e: np.ndarray,
    sup_e: np.ndarray,
    q_os_e: np.ndarray,
    g_full_ids: list[str],
    g_seen_ids: list[str],
    unseen_cat_ids: list[str],
    cold_cat_ids: list[str],
    os_cat_ids: list[str],
    q_vs_ids: list[str],
    q_un_ids: list[str],
    q_co_ids: list[str],
    sup_ids: list[str],
    q_os_ids: list[str],
    sku_meta: dict,
    sorted_train_set: set[str],
    sku_titles: dict[str, str],
    dev: torch.device,
    do_attribution: bool = True,
) -> dict:
    """Evaluate zero-leakage post-processing variants strictly fitted on (g_seen, val_seen dev 5k)."""
    n_dev = min(5000, len(q_vs_e))
    q_dev_e = q_vs_e[:n_dev]
    q_dev_ids = q_vs_ids[:n_dev]
    id_to_full = {s: i for i, s in enumerate(g_full_ids)}
    un_rows = np.array([id_to_full[s] for s in unseen_cat_ids], dtype=np.int64)
    co_rows = np.array([id_to_full[s] for s in cold_cat_ids], dtype=np.int64)
    seen_rows = np.array([id_to_full[s] for s in g_seen_ids], dtype=np.int64)

    tune = tune_zca_and_csls_on_dev(g_seen_e, q_dev_e, q_dev_ids, g_seen_ids, dev=dev)
    bz = tune["best_zca"]
    print(f"  [PostProc] Dev-tuned ZCA={bz} (raw_dev={tune['raw_dev_r1']}%)", flush=True)

    st_mc = fit_centering_whitening(g_seen_e, q_dev_e, mode="mean_center")
    st_dc = fit_centering_whitening(g_seen_e, q_dev_e, mode="domain_center")
    st_zca = fit_centering_whitening(g_seen_e, q_dev_e, mode="domain_zca", power=bz["power"], reg=bz["reg"])

    variants = []

    def _eval_variant(name, q_vs_v, q_un_v, q_co_v, sup_v, q_os_v, g_full_v, csls_lam=0.0, rg_full=None):
        g_seen_v = g_full_v[seen_rows]
        g_un_v = g_full_v[un_rows]
        g_co_v = g_full_v[co_rows]
        g_1s_v = np.concatenate([g_full_v, sup_v], 0)
        g_1s_ids = g_full_ids + sup_ids

        rg_seen = rg_full[seen_rows] if rg_full is not None else None
        rg_un = rg_full[un_rows] if rg_full is not None else None
        rg_co = rg_full[co_rows] if rg_full is not None else None
        rg_1s = np.concatenate([rg_full, np.zeros((len(sup_v),), dtype=np.float32)], 0) if rg_full is not None else None

        t5_vs, _, _ = retrieve_top5_with_csls(q_vs_v, g_seen_v, dev=dev, hubness_r_g=rg_seen, csls_lam=csls_lam)
        t5_un, _, _ = retrieve_top5_with_csls(q_un_v, g_full_v, dev=dev, hubness_r_g=rg_full, csls_lam=csls_lam)
        t5_un_sp, _, _ = retrieve_top5_with_csls(q_un_v, g_un_v, dev=dev, hubness_r_g=rg_un, csls_lam=csls_lam)
        t5_co, _, _ = retrieve_top5_with_csls(q_co_v, g_full_v, dev=dev, hubness_r_g=rg_full, csls_lam=csls_lam)
        t5_co_sp, _, _ = retrieve_top5_with_csls(q_co_v, g_co_v, dev=dev, hubness_r_g=rg_co, csls_lam=csls_lam)
        t5_os, _, _ = retrieve_top5_with_csls(q_os_v, g_1s_v, dev=dev, hubness_r_g=rg_1s, csls_lam=csls_lam)

        res_v = {
            "val_seen": eval_single_vec_from_top5(t5_vs, q_vs_ids, g_seen_ids, sku_meta),
            "test_unseen_full_gal": eval_single_vec_from_top5(t5_un, q_un_ids, g_full_ids, sku_meta),
            "test_unseen_split_gal": eval_single_vec_from_top5(t5_un_sp, q_un_ids, unseen_cat_ids, sku_meta),
            "test_coldstart_full_gal": eval_single_vec_from_top5(t5_co, q_co_ids, g_full_ids, sku_meta),
            "test_coldstart_split_gal": eval_single_vec_from_top5(t5_co_sp, q_co_ids, cold_cat_ids, sku_meta),
            "test_1shot_full_gal": eval_single_vec_from_top5(t5_os, q_os_ids, g_1s_ids, sku_meta),
        }
        if do_attribution:
            res_v["attr_unseen_56k"] = compute_56k_error_attribution(
                t5_un, q_un_v, g_full_v, q_un_ids, g_full_ids, sku_meta, sorted_train_set, sku_titles
            )
            res_v["attr_coldstart_56k"] = compute_56k_error_attribution(
                t5_co, q_co_v, g_full_v, q_co_ids, g_full_ids, sku_meta, sorted_train_set, sku_titles
            )
        print(
            f"  [PP {name:24s}] vs={res_v['val_seen']['overall']['R@1']:5.2f}% | "
            f"unseen56k={res_v['test_unseen_full_gal']['overall']['R@1']:5.2f}% (TSR={res_v['test_unseen_full_gal']['overall']['TSR']:4.2f}%) | "
            f"cold56k={res_v['test_coldstart_full_gal']['overall']['R@1']:5.2f}% | "
            f"1shot56k={res_v['test_1shot_full_gal']['overall']['R@1']:5.2f}%",
            flush=True,
        )
        return res_v

    out = {"dev_tune": tune, "variants": {}}

    # 1. Raw
    out["variants"]["raw"] = _eval_variant("raw", q_vs_e, q_un_e, q_co_e, sup_e, q_os_e, g_full_e)

    # 2. Mean-Centering (shared mu_g_train)
    mc_q_vs, mc_g = apply_centering_whitening(q_vs_e, g_full_e, st_mc)
    mc_q_un, _ = apply_centering_whitening(q_un_e, g_full_e[:1], st_mc)
    mc_q_co, _ = apply_centering_whitening(q_co_e, g_full_e[:1], st_mc)
    mc_sup, mc_q_os = apply_centering_whitening(sup_e, q_os_e, st_mc)
    out["variants"]["mean_center"] = _eval_variant("mean_center", mc_q_vs, mc_q_un, mc_q_co, mc_sup, mc_q_os, mc_g)

    # 3. Domain-Centering (separate mu_g_train & mu_q_dev)
    dc_q_vs, dc_g = apply_centering_whitening(q_vs_e, g_full_e, st_dc)
    dc_q_un, _ = apply_centering_whitening(q_un_e, g_full_e[:1], st_dc)
    dc_q_co, _ = apply_centering_whitening(q_co_e, g_full_e[:1], st_dc)
    dc_q_os, dc_sup = apply_centering_whitening(q_os_e, sup_e, st_dc)
    # Note: support images are REAL crops, so center with mu_q_dev!
    dc_sup_real, _ = apply_centering_whitening(sup_e, g_full_e[:1], st_dc)
    out["variants"]["domain_center"] = _eval_variant("domain_center", dc_q_vs, dc_q_un, dc_q_co, dc_sup_real, dc_q_os, dc_g)

    # 4. Domain-ZCA Whitening (dev-tuned shrinkage)
    zw_q_vs, zw_g = apply_centering_whitening(q_vs_e, g_full_e, st_zca)
    zw_q_un, _ = apply_centering_whitening(q_un_e, g_full_e[:1], st_zca)
    zw_q_co, _ = apply_centering_whitening(q_co_e, g_full_e[:1], st_zca)
    zw_q_os, _ = apply_centering_whitening(q_os_e, g_full_e[:1], st_zca)
    zw_sup_real, _ = apply_centering_whitening(sup_e, g_full_e[:1], st_zca)
    out["variants"]["domain_zca"] = _eval_variant("domain_zca", zw_q_vs, zw_q_un, zw_q_co, zw_sup_real, zw_q_os, zw_g)

    # 5. Raw + CSLS Hubness (computed strictly against val_seen dev 5k real queries!)
    rg_raw = compute_gallery_hubness_csls(g_full_e, q_dev_e, k=10, dev=dev)
    for lam in (0.15, 0.25, 0.35):
        out["variants"][f"raw_csls_{lam:.2f}"] = _eval_variant(
            f"raw_csls_{lam:.2f}", q_vs_e, q_un_e, q_co_e, sup_e, q_os_e, g_full_e, csls_lam=lam, rg_full=rg_raw
        )

    # 6. Domain-ZCA + CSLS Hubness
    rg_zw = compute_gallery_hubness_csls(zw_g, zw_q_vs[:n_dev], k=10, dev=dev)
    out["variants"]["domain_zca_csls_0.25"] = _eval_variant(
        "domain_zca_csls_0.25", zw_q_vs, zw_q_un, zw_q_co, zw_sup_real, zw_q_os, zw_g, csls_lam=0.25, rg_full=rg_zw
    )

    # 7. Domain-ZCA + conservative thresholded α-QE + DBA
    zw_g_dba = apply_dba(zw_g, k=3, alpha=4.0, weight=0.15, sim_thresh=0.85, dev=dev)
    zw_q_vs_qe = apply_alpha_qe(zw_q_vs, zw_g_dba, k=3, alpha=4.0, weight=0.20, sim_thresh=0.70, dev=dev)
    zw_q_un_qe = apply_alpha_qe(zw_q_un, zw_g_dba, k=3, alpha=4.0, weight=0.20, sim_thresh=0.70, dev=dev)
    zw_q_co_qe = apply_alpha_qe(zw_q_co, zw_g_dba, k=3, alpha=4.0, weight=0.20, sim_thresh=0.70, dev=dev)
    zw_q_os_qe = apply_alpha_qe(zw_q_os, zw_g_dba, k=3, alpha=4.0, weight=0.20, sim_thresh=0.70, dev=dev)
    out["variants"]["domain_zca_dba_aqe"] = _eval_variant(
        "domain_zca_dba_aqe", zw_q_vs_qe, zw_q_un_qe, zw_q_co_qe, zw_sup_real, zw_q_os_qe, zw_g_dba
    )

    # 8. Raw + conservative α-QE + DBA
    g_dba = apply_dba(g_full_e, k=3, alpha=4.0, weight=0.15, sim_thresh=0.85, dev=dev)
    q_vs_qe = apply_alpha_qe(q_vs_e, g_dba, k=3, alpha=4.0, weight=0.20, sim_thresh=0.70, dev=dev)
    q_un_qe = apply_alpha_qe(q_un_e, g_dba, k=3, alpha=4.0, weight=0.20, sim_thresh=0.70, dev=dev)
    q_co_qe = apply_alpha_qe(q_co_e, g_dba, k=3, alpha=4.0, weight=0.20, sim_thresh=0.70, dev=dev)
    q_os_qe = apply_alpha_qe(q_os_e, g_dba, k=3, alpha=4.0, weight=0.20, sim_thresh=0.70, dev=dev)
    out["variants"]["raw_dba_aqe"] = _eval_variant(
        "raw_dba_aqe", q_vs_qe, q_un_qe, q_co_qe, sup_e, q_os_qe, g_dba
    )

    # 9. Best Combo: Domain-ZCA + DBA/α-QE + CSLS(0.25)
    rg_combo = compute_gallery_hubness_csls(zw_g_dba, zw_q_vs_qe[:n_dev], k=10, dev=dev)
    out["variants"]["zca_dba_aqe_csls"] = _eval_variant(
        "zca_dba_aqe_csls", zw_q_vs_qe, zw_q_un_qe, zw_q_co_qe, zw_sup_real, zw_q_os_qe, zw_g_dba, csls_lam=0.25, rg_full=rg_combo
    )

    # Select best variant by val_seen R@1? No, check both val_seen & record exact winner for hybrid.
    return out, (st_zca, zw_g, zw_q_vs, zw_q_un, zw_q_co, zw_sup_real, zw_q_os, rg_zw)


def eval_rp2k_suite(
    backbone_path: str,
    stage1_ckpt: Path | None,
    rp2k_dir: Path,
    rp2k_splits: Path,
    devices: list[torch.device],
    s2_models: list | None = None,
    hybrid_cfg: dict | None = None,
    bs_single: int = 64,
    bs_v4: int = 32,
    top_k: int = 50,
    s1_only_note: str = "",
) -> dict:
    """Zero-shot cross-dataset evaluation on RP2K Twin-Benchmark (mode=lb128, tight_white=False).

    ZERO RP2K tuning: if Hybrid is evaluated, uses OmniSKU val_seen dev-tuned hybrid_cfg strictly.
    """
    from scripts.benchmark.eval_rp2k_twin_bench import (
        RP2KSingleVecDataset,
        RP2KV4Dataset,
        SIGLIP_MEAN,
        SIGLIP_STD,
        _extract_2gpu_single,
        _extract_2gpu_v4,
        apply_gate,
        compute_intra_cluster_hits,
        compute_intra_cluster_hits_gated,
        compute_topk_rerank_scores,
        compute_topk_single,
        fwd_siglip,
        summarize_ranking,
    )

    t_r = time.time()
    dev0 = devices[0]
    bench = json.loads(rp2k_splits.read_text(encoding="utf-8"))
    sku_meta = bench["sku_meta"]
    gallery = bench["gallery"]
    queries = bench["queries"]
    splits = bench["splits"]
    g_ids = [g["sku_id"] for g in gallery]
    g_sku_to_row = {s: i for i, s in enumerate(g_ids)}
    all_q_ids = [q["sku_id"] for q in queries]

    eval_views = [
        ("overall_full_gal", splits["overall"]["query_indices"], splits["overall"]["gallery_skus"]),
        ("twin_only_full_gal", splits["twin_only"]["query_indices"], splits["overall"]["gallery_skus"]),
        ("twin_only_split_gal", splits["twin_only"]["query_indices"], splits["twin_only"]["gallery_skus"]),
        ("unseen_twin_full_gal", splits["unseen_twin"]["query_indices"], splits["overall"]["gallery_skus"]),
        ("unseen_twin_split_gal", splits["unseen_twin"]["query_indices"], splits["unseen_twin"]["gallery_skus"]),
        ("one_shot_coldstart", splits["one_shot_coldstart"]["query_indices"], splits["one_shot_coldstart"]["gallery_skus"]),
        ("severe_degradation", splits["severe_degradation"]["query_indices"], splits["severe_degradation"]["gallery_skus"]),
    ]

    rp_out: dict = {
        "meta": {
            "rp2k_dir": str(rp2k_dir),
            "rp2k_splits": str(rp2k_splits),
            "backbone": str(backbone_path),
            "stage1_ckpt": str(stage1_ckpt) if stage1_ckpt else None,
            "mode": "lb128",
            "tight_white_used": False,
            "n_gallery": len(gallery),
            "n_queries": len(queries),
            "zero_rp2k_tuning": True,
            "hybrid_cfg_used": hybrid_cfg,
            "note": s1_only_note,
        },
        "models": {},
    }

    # 1. Stage 1 (or Zero-Shot if stage1_ckpt is None)
    print(f"\n=== [RP2K Eval] Loading Stage 1 ({stage1_ckpt}) ===", flush=True)
    s1_models = []
    ck1 = torch.load(str(stage1_ckpt), map_location="cpu", weights_only=False) if stage1_ckpt is not None else None
    for d in devices:
        m = SiglipVisionModel.from_pretrained(backbone_path, local_files_only=True, attn_implementation="sdpa")
        if ck1 is not None:
            m.load_state_dict(ck1["unfrozen_backbone"], strict=False)
        s1_models.append(m.to(d).eval())
    s1_g = _extract_2gpu_single(s1_models, devices, RP2KSingleVecDataset(rp2k_dir, gallery, "lb128", SIGLIP_MEAN, SIGLIP_STD), bs_single, fwd_siglip)
    s1_q = _extract_2gpu_single(s1_models, devices, RP2KSingleVecDataset(rp2k_dir, queries, "lb128", SIGLIP_MEAN, SIGLIP_STD), bs_single, fwd_siglip)
    for m in s1_models:
        del m
    del ck1
    torch.cuda.empty_cache()

    s1_key = "stage1" if stage1_ckpt is not None else "zeroshot"
    rp_out["models"][s1_key] = {}
    intra_s1 = compute_intra_cluster_hits(s1_q, s1_g, all_q_ids, g_ids, sku_meta)
    for vn, qi_list, g_skus in eval_views:
        qi = np.array(qi_list, dtype=np.int64)
        gr = np.array([g_sku_to_row[s] for s in g_skus], dtype=np.int64)
        qids_v = [all_q_ids[i] for i in qi_list]
        ti, _ = compute_topk_single(s1_q[qi], s1_g[gr], dev0, top_k=top_k)
        m_v, _ = summarize_ranking(ti, qids_v, g_skus, sku_meta, intra_hits=intra_s1[qi])
        rp_out["models"][s1_key][vn] = m_v

    ov = rp_out["models"][s1_key]["overall_full_gal"]["overall"]["R@1"]
    uf = rp_out["models"][s1_key]["unseen_twin_full_gal"]["overall"]["R@1"]
    us = rp_out["models"][s1_key]["unseen_twin_split_gal"]["overall"]["R@1"]
    sd = rp_out["models"][s1_key]["severe_degradation"]["overall"]["R@1"]
    sd_v = rp_out["models"][s1_key]["severe_degradation"]["volume"]["R@1"]
    sd_f = rp_out["models"][s1_key]["severe_degradation"]["flavor"]["R@1"]
    print(
        f"  [RP2K {s1_key:10s}] Ov={ov:.2f}% | UnseenTwin(full/sp)={uf:.2f}%/{us:.2f}% | "
        f"SevereDeg={sd:.2f}% (Vol={sd_v:.2f}% Flv={sd_f:.2f}%)",
        flush=True,
    )

    # 2. Optional Hybrid (Stage 1 Top-50 + Stage 2 z_vol/z_detail Gated Rerank, OmniSKU dev-tuned cfg)
    if s2_models is not None and len(s2_models) > 0:
        print("\n=== [RP2K Eval] Extracting Stage 2 VolDec-V4 features ===", flush=True)
        s2_g = _extract_2gpu_v4(s2_models, devices, RP2KV4Dataset(rp2k_dir, gallery), bs_v4)
        s2_q = _extract_2gpu_v4(s2_models, devices, RP2KV4Dataset(rp2k_dir, queries), bs_v4)

        # Single-branch S2 references (z_series & z_vol)
        for br in ("z_series", "z_vol"):
            mkey = f"stage2_{br}"
            rp_out["models"][mkey] = {}
            intra_br = compute_intra_cluster_hits(s2_q[br], s2_g[br], all_q_ids, g_ids, sku_meta)
            for vn, qi_list, g_skus in eval_views:
                qi = np.array(qi_list, dtype=np.int64)
                gr = np.array([g_sku_to_row[s] for s in g_skus], dtype=np.int64)
                qids_v = [all_q_ids[i] for i in qi_list]
                ti, _ = compute_topk_single(s2_q[br][qi], s2_g[br][gr], dev0, top_k=top_k)
                m_v, _ = summarize_ranking(ti, qids_v, g_skus, sku_meta, intra_hits=intra_br[qi])
                rp_out["models"][mkey][vn] = m_v

        cfg = dict(hybrid_cfg) if hybrid_cfg is not None else {"w1": 0.25, "w2": 0.75, "tau": 0.06, "beta": 0.06, "gamma": 0.30}
        cfg.setdefault("gamma", 1.0)
        cfg.setdefault("beta", 0.06)
        rp_out["models"]["hybrid_omnisku_cfg"] = {}
        intra_h = compute_intra_cluster_hits_gated(s1_q, s1_g, s2_q, s2_g, all_q_ids, g_ids, sku_meta, cfg)
        for vn, qi_list, g_skus in eval_views:
            qi = np.array(qi_list, dtype=np.int64)
            gr = np.array([g_sku_to_row[s] for s in g_skus], dtype=np.int64)
            qids_v = [all_q_ids[i] for i in qi_list]
            s2_qv = {k: v[qi] for k, v in s2_q.items()}
            s2_gv = {k: v[gr] for k, v in s2_g.items()}
            ti, ss_k, sv_k, sd_k = compute_topk_rerank_scores(s1_q[qi], s1_g[gr], s2_qv, s2_gv, dev0, top_k=top_k)
            fin, _ = apply_gate(ss_k, sv_k, sd_k, cfg["w1"], cfg["w2"], cfg["tau"], cfg["beta"], cfg["gamma"])
            ord_idx = np.argsort(-fin, axis=1)
            ti_ord = np.take_along_axis(ti, ord_idx, axis=1)
            m_v, _ = summarize_ranking(ti_ord, qids_v, g_skus, sku_meta, intra_hits=intra_h[qi], coarse_top1_gi=ti[:, 0])
            rp_out["models"]["hybrid_omnisku_cfg"][vn] = m_v

        hov = rp_out["models"]["hybrid_omnisku_cfg"]["overall_full_gal"]["overall"]["R@1"]
        huf = rp_out["models"]["hybrid_omnisku_cfg"]["unseen_twin_full_gal"]["overall"]["R@1"]
        hus = rp_out["models"]["hybrid_omnisku_cfg"]["unseen_twin_split_gal"]["overall"]["R@1"]
        hsd = rp_out["models"]["hybrid_omnisku_cfg"]["severe_degradation"]["overall"]["R@1"]
        hsd_v = rp_out["models"]["hybrid_omnisku_cfg"]["severe_degradation"]["volume"]["R@1"]
        hsd_f = rp_out["models"]["hybrid_omnisku_cfg"]["severe_degradation"]["flavor"]["R@1"]
        print(
            f"  [RP2K {'hybrid':10s}] Ov={hov:.2f}% | UnseenTwin(full/sp)={huf:.2f}%/{hus:.2f}% | "
            f"SevereDeg={hsd:.2f}% (Vol={hsd_v:.2f}% Flv={hsd_f:.2f}%) | cfg={cfg}",
            flush=True,
        )

    rp_out["elapsed_sec"] = round(time.time() - t_r, 1)
    print(f"  [RP2K Eval] Done in {rp_out['elapsed_sec']}s", flush=True)
    return rp_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("/datadrive/haoyu/VolDec/data/omnisku120k"))
    ap.add_argument("--backbone", default="/datadrive/haoyu/VolDec/models/siglip2-large-patch16-384")
    ap.add_argument("--stage1-ckpt", type=Path, default=Path("/datadrive/haoyu/VolDec/results/omnisku120k/checkpoints/stage1_best.pt"))
    ap.add_argument("--stage2-ckpt", type=Path, default=Path("/datadrive/haoyu/VolDec/results/omnisku120k/checkpoints/stage2_best.pt"))
    ap.add_argument("--out-json", type=Path, default=Path("/datadrive/haoyu/VolDec/results/omnisku120k/metrics/omnisku120k_eval_suite.json"))
    ap.add_argument("--out-md", type=Path, default=Path("/datadrive/haoyu/VolDec/results/OMNISKU120K_VOLDEC_CFLITE_REPORT.md"))
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--tight-crop-catalog", action="store_true", help="Apply tight_crop_catalog_padded -> LB-128 on catalog anchors")
    ap.add_argument("--tight-crop-pad-frac", type=float, default=0.03)
    ap.add_argument("--skip-zeroshot", action="store_true")
    ap.add_argument("--skip-stage2", action="store_true")
    ap.add_argument("--postproc-suite", action="store_true")
    ap.add_argument("--error-attribution", action="store_true")
    ap.add_argument("--eval-hybrid", action="store_true")
    ap.add_argument("--eval-rp2k", action="store_true", help="Also run zero-shot cross-dataset RP2K evaluation (mode=lb128, tight_white=False)")
    ap.add_argument("--only-rp2k", action="store_true", help="Run ONLY RP2K cross-dataset evaluation (fast standalone baseline mode)")
    ap.add_argument("--rp2k-dir", type=Path, default=Path("/datadrive/haoyu/VolDec/data/rp2k_cache/datasets/khyeh0719/rp2k-dataset/versions/2"))
    ap.add_argument("--rp2k-splits", type=Path, default=Path("/datadrive/haoyu/VolDec/data/public_twin/rp2k_splits.json"))
    ap.add_argument("--rp2k-bs-single", type=int, default=64)
    ap.add_argument("--rp2k-bs-v4", type=int, default=32)
    ap.add_argument("--smoke", action="store_true", help="Fast end-to-end smoke test mode")
    args = ap.parse_args()

    t0 = time.time()
    n_gpu = torch.cuda.device_count()
    devices = [torch.device(f"cuda:{i}") for i in range(min(2, n_gpu))] if n_gpu > 0 else [torch.device("cpu")]
    dev0 = devices[0]
    print(
        f"[Stage 4 Eval] devices={devices} backbone={Path(args.backbone).name} "
        f"tight_crop_catalog={args.tight_crop_catalog} (pad={args.tight_crop_pad_frac}) "
        f"postproc={args.postproc_suite} attr={args.error_attribution} hybrid={args.eval_hybrid} "
        f"rp2k={args.eval_rp2k or args.only_rp2k} smoke={args.smoke}",
        flush=True,
    )

    if args.only_rp2k:
        s2_models = None
        if not args.skip_stage2 and args.stage2_ckpt and args.stage2_ckpt.exists():
            s2_models = [load_stage2_encoder(args.backbone, args.stage1_ckpt, args.stage2_ckpt, d)[0] for d in devices]
        rp_res = eval_rp2k_suite(
            args.backbone, args.stage1_ckpt, args.rp2k_dir, args.rp2k_splits, devices,
            s2_models=s2_models, hybrid_cfg=None,
            bs_single=args.rp2k_bs_single, bs_v4=args.rp2k_bs_v4, top_k=args.top_k,
        )
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps({"rp2k": rp_res, "total_eval_sec": round(time.time() - t0, 1)}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[Stage 4 Eval (RP2K only)] DONE in {time.time()-t0:.1f}s -> {args.out_json}", flush=True)
        return

    idx = load_omnisku_index(args.data_dir)
    sku_meta = idx.build_sku_meta_map()
    sku_titles = load_sku_titles(args.data_dir) if args.error_attribution else {}
    all_cat_map = idx.get_all_catalog_map()
    s1_cat_map = idx.get_stage1_catalog_map()

    full_cat_recs = [all_cat_map[s] for s in sorted(all_cat_map.keys())]
    seen_cat_recs = [s1_cat_map[s] for s in sorted(s1_cat_map.keys())]
    val_seen_recs = list(idx.splits["val_seen"])
    unseen_recs = list(idx.splits["test_unseen_clusters"])
    cold_recs = list(idx.splits["test_coldstart"])

    # Build 1-shot support & query records from test_1shot.json
    cs_by_key = {r["sample_key"]: r for r in cold_recs}
    os_support_recs = []
    os_query_recs = []
    for sid in sorted(idx.test_1shot.keys()):
        pair = idx.test_1shot[sid]
        os_support_recs.append(cs_by_key[pair["support"]["sample_key"]])
        os_query_recs.append(cs_by_key[pair["query"]["sample_key"]])

    unseen_cat_recs = [all_cat_map[s] for s in sorted(idx.test_unseen_skus)]
    cold_cat_recs = [all_cat_map[s] for s in sorted(idx.test_coldstart_skus)]
    os_cat_recs = [all_cat_map[s] for s in sorted(idx.test_1shot.keys())]

    if args.smoke:
        rng_s = random.Random(42)
        val_seen_recs = rng_s.sample(val_seen_recs, 200)
        unseen_recs = rng_s.sample(unseen_recs, 200)
        cold_recs = rng_s.sample(cold_recs, 200)
        os_keep = set(sorted(idx.test_1shot.keys())[:100])
        os_support_recs = [r for r in os_support_recs if r["sku_id"] in os_keep]
        os_query_recs = [r for r in os_query_recs if r["sku_id"] in os_keep]
        seen_needed = {r["sku_id"] for r in val_seen_recs}
        seen_cat_recs = [s1_cat_map[s] for s in sorted(seen_needed) if s in s1_cat_map] + [s1_cat_map[s] for s in sorted(s1_cat_map.keys()) if s not in seen_needed][:300]
        unseen_cat_recs = list({r["sku_id"]: r for r in ([all_cat_map[s] for s in sorted({r["sku_id"] for r in unseen_recs})] + unseen_cat_recs[:200])}.values())
        cold_cat_recs = list({r["sku_id"]: r for r in ([all_cat_map[s] for s in sorted({r["sku_id"] for r in cold_recs})] + cold_cat_recs[:200])}.values())
        os_cat_recs = [all_cat_map[s] for s in sorted(os_keep)]
        full_cat_recs = list({r["sku_id"]: r for r in (seen_cat_recs + unseen_cat_recs + cold_cat_recs + os_cat_recs)}.values())

    g_full_ids = [r["sku_id"] for r in full_cat_recs]
    g_seen_ids = [r["sku_id"] for r in seen_cat_recs]
    unseen_cat_ids = [r["sku_id"] for r in unseen_cat_recs]
    cold_cat_ids = [r["sku_id"] for r in cold_cat_recs]
    os_cat_ids = [r["sku_id"] for r in os_cat_recs]
    q_vs_ids = [r["sku_id"] for r in val_seen_recs]
    q_un_ids = [r["sku_id"] for r in unseen_recs]
    q_co_ids = [r["sku_id"] for r in cold_recs]
    sup_ids = [r["sku_id"] for r in os_support_recs]
    q_os_ids = [r["sku_id"] for r in os_query_recs]
    id_to_row = {s: i for i, s in enumerate(g_full_ids)}
    seen_idx_rows = [id_to_row[s] for s in g_seen_ids]
    unseen_idx_rows = [id_to_row[s] for s in unseen_cat_ids]
    cold_idx_rows = [id_to_row[s] for s in cold_cat_ids]

    # 1. Zero-Shot & Stage 1 single-vector baselines
    results = {
        "meta": {
            "backbone": str(args.backbone),
            "stage1_ckpt": str(args.stage1_ckpt),
            "tight_crop_catalog": bool(args.tight_crop_catalog),
            "tight_crop_pad_frac": float(args.tight_crop_pad_frac),
            "n_full_catalog": len(full_cat_recs),
        },
        "zeroshot": {},
        "stage1": {},
        "stage2": {},
    }
    s1_cached = None
    pp_artifacts = None
    tags = []
    if not args.skip_zeroshot:
        tags.append(("zeroshot", None))
    tags.append(("stage1", args.stage1_ckpt))

    for tag, ck_p in tags:
        print(f"\n=== [Stage 4] Evaluating {tag} ===", flush=True)
        g_full_e = extract_single_vec_2gpu(
            args.backbone, ck_p, args.data_dir, full_cat_recs, devices,
            tight_crop_catalog=args.tight_crop_catalog, tight_crop_pad_frac=args.tight_crop_pad_frac,
        )
        g_seen_e = g_full_e[seen_idx_rows]
        g_un_e = g_full_e[unseen_idx_rows]
        g_co_e = g_full_e[cold_idx_rows]
        q_vs_e = extract_single_vec_2gpu(args.backbone, ck_p, args.data_dir, val_seen_recs, devices)
        q_un_e = extract_single_vec_2gpu(args.backbone, ck_p, args.data_dir, unseen_recs, devices)
        q_co_e = extract_single_vec_2gpu(args.backbone, ck_p, args.data_dir, cold_recs, devices)
        sup_e = extract_single_vec_2gpu(args.backbone, ck_p, args.data_dir, os_support_recs, devices)
        q_os_e = extract_single_vec_2gpu(args.backbone, ck_p, args.data_dir, os_query_recs, devices)

        g_1s_e = np.concatenate([g_full_e, sup_e], 0)
        g_1s_ids = g_full_ids + sup_ids
        g_1s_sp_e = np.concatenate([g_full_e[[id_to_row[s] for s in os_cat_ids]], sup_e], 0)
        g_1s_sp_ids = os_cat_ids + sup_ids

        t5_vs, _, _ = retrieve_top5_with_csls(q_vs_e, g_seen_e, dev=dev0)
        t5_un, _, _ = retrieve_top5_with_csls(q_un_e, g_full_e, dev=dev0)
        t5_un_sp, _, _ = retrieve_top5_with_csls(q_un_e, g_un_e, dev=dev0)
        t5_co, _, _ = retrieve_top5_with_csls(q_co_e, g_full_e, dev=dev0)
        t5_co_sp, _, _ = retrieve_top5_with_csls(q_co_e, g_co_e, dev=dev0)
        t5_os, _, _ = retrieve_top5_with_csls(q_os_e, g_1s_e, dev=dev0)
        t5_os_sp, _, _ = retrieve_top5_with_csls(q_os_e, g_1s_sp_e, dev=dev0)

        results[tag]["val_seen"] = eval_single_vec_from_top5(t5_vs, q_vs_ids, g_seen_ids, sku_meta)
        results[tag]["test_unseen_full_gal"] = eval_single_vec_from_top5(t5_un, q_un_ids, g_full_ids, sku_meta)
        results[tag]["test_unseen_split_gal"] = eval_single_vec_from_top5(t5_un_sp, q_un_ids, unseen_cat_ids, sku_meta)
        results[tag]["test_coldstart_full_gal"] = eval_single_vec_from_top5(t5_co, q_co_ids, g_full_ids, sku_meta)
        results[tag]["test_coldstart_split_gal"] = eval_single_vec_from_top5(t5_co_sp, q_co_ids, cold_cat_ids, sku_meta)
        results[tag]["test_1shot_full_gal"] = eval_single_vec_from_top5(t5_os, q_os_ids, g_1s_ids, sku_meta)
        results[tag]["test_1shot_split_gal"] = eval_single_vec_from_top5(t5_os_sp, q_os_ids, g_1s_sp_ids, sku_meta)

        if args.error_attribution and tag == "stage1":
            results["error_attribution_raw"] = {
                "test_unseen_full_gal": compute_56k_error_attribution(
                    t5_un, q_un_e, g_full_e, q_un_ids, g_full_ids, sku_meta, idx.sorted_train_set, sku_titles
                ),
                "test_coldstart_full_gal": compute_56k_error_attribution(
                    t5_co, q_co_e, g_full_e, q_co_ids, g_full_ids, sku_meta, idx.sorted_train_set, sku_titles
                ),
            }

        print(
            f"  [{tag}] val_seen={results[tag]['val_seen']['overall']['R@1']:.2f}% | "
            f"unseen56k={results[tag]['test_unseen_full_gal']['overall']['R@1']:.2f}% (sp={results[tag]['test_unseen_split_gal']['overall']['R@1']:.2f}%) | "
            f"cold56k={results[tag]['test_coldstart_full_gal']['overall']['R@1']:.2f}% (sp={results[tag]['test_coldstart_split_gal']['overall']['R@1']:.2f}%) | "
            f"1shot56k={results[tag]['test_1shot_full_gal']['overall']['R@1']:.2f}%",
            flush=True,
        )

        if tag == "stage1":
            if args.postproc_suite:
                print("\n=== [Stage 4] Zero-Leakage Post-Processing Suite (Centering / ZCA / CSLS / α-QE+DBA) ===", flush=True)
                pp_res, pp_artifacts = run_postproc_suite(
                    g_full_e, g_seen_e, q_vs_e, q_un_e, q_co_e, sup_e, q_os_e,
                    g_full_ids, g_seen_ids, unseen_cat_ids, cold_cat_ids, os_cat_ids,
                    q_vs_ids, q_un_ids, q_co_ids, sup_ids, q_os_ids,
                    sku_meta, idx.sorted_train_set, sku_titles, dev0,
                    do_attribution=args.error_attribution,
                )
                results["postproc_suite"] = pp_res
            if args.eval_hybrid and not args.skip_stage2:
                s1_cached = (g_full_e, q_vs_e, q_un_e, q_co_e, sup_e, q_os_e)

    if args.skip_stage2:
        if args.eval_rp2k:
            results["rp2k"] = eval_rp2k_suite(
                args.backbone, args.stage1_ckpt, args.rp2k_dir, args.rp2k_splits, devices,
                s2_models=None, hybrid_cfg=None,
                bs_single=args.rp2k_bs_single, bs_v4=args.rp2k_bs_v4, top_k=args.top_k,
            )
        results["total_eval_sec"] = round(time.time() - t0, 1)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[Stage 4 Eval (Stage 1 only)] DONE in {results['total_eval_sec']}s -> {args.out_json}", flush=True)
        return

    # 2. Stage 2 VolDec-V4 CF-Lite evaluation
    print("\n=== [Stage 4] Loading Stage 2 VolDec-V4 CF-Lite Encoder ===", flush=True)
    s2_models = []
    for d in devices:
        m, _ = load_stage2_encoder(args.backbone, args.stage1_ckpt, args.stage2_ckpt, d)
        s2_models.append(m)

    gf_full = extract_v4_2gpu(s2_models, devices, args.data_dir, full_cat_recs, batch_size=64, tight_crop_pad_frac=args.tight_crop_pad_frac)
    row_by_sku = {s: i for i, s in enumerate(g_full_ids)}

    def _slice_feats(f_dict, recs):
        rows = np.array([row_by_sku[r["sku_id"]] for r in recs], dtype=np.int64)
        return {k: v[rows] for k, v in f_dict.items()}

    def _concat_feats(a, b):
        return {k: np.concatenate([a[k], b[k]], 0) for k in a}

    gf_seen = _slice_feats(gf_full, seen_cat_recs)
    gf_unseen = _slice_feats(gf_full, unseen_cat_recs)
    gf_cold = _slice_feats(gf_full, cold_cat_recs)
    gf_os_cat = _slice_feats(gf_full, os_cat_recs)

    qf_val = extract_v4_2gpu(s2_models, devices, args.data_dir, val_seen_recs, batch_size=64, tight_crop_pad_frac=args.tight_crop_pad_frac)
    qf_unseen = extract_v4_2gpu(s2_models, devices, args.data_dir, unseen_recs, batch_size=64, tight_crop_pad_frac=args.tight_crop_pad_frac)
    qf_cold = extract_v4_2gpu(s2_models, devices, args.data_dir, cold_recs, batch_size=64, tight_crop_pad_frac=args.tight_crop_pad_frac)
    qf_os_sup = extract_v4_2gpu(s2_models, devices, args.data_dir, os_support_recs, batch_size=64, tight_crop_pad_frac=args.tight_crop_pad_frac)
    qf_os_qry = extract_v4_2gpu(s2_models, devices, args.data_dir, os_query_recs, batch_size=64, tight_crop_pad_frac=args.tight_crop_pad_frac)

    # Tune reranker strictly on deterministic val_seen dev subset (ZERO test leakage!)
    n_dev = min(5000, len(val_seen_recs))
    dev_q_sel = {k: v[:n_dev] for k, v in qf_val.items()}
    dev_q_ids = q_vs_ids[:n_dev]
    ti_d, ss_d, sv_d, sd_d = precompute_topk_candidates(dev_q_sel, gf_seen, dev0, top_k=args.top_k)
    best_cfg = tune_gate_on_dev(ti_d, ss_d, sv_d, sd_d, dev_q_ids, g_seen_ids, sku_meta)
    results["reranker_cfg"] = best_cfg
    print(f"  Tuned reranker strictly on val_seen dev (n={n_dev}): {best_cfg}", flush=True)

    eval_jobs = [
        ("val_seen", qf_val, gf_seen, q_vs_ids, g_seen_ids),
        ("test_unseen_full_gal", qf_unseen, gf_full, q_un_ids, g_full_ids),
        ("test_unseen_split_gal", qf_unseen, gf_unseen, q_un_ids, unseen_cat_ids),
        ("test_coldstart_full_gal", qf_cold, gf_full, q_co_ids, g_full_ids),
        ("test_coldstart_split_gal", qf_cold, gf_cold, q_co_ids, cold_cat_ids),
        ("test_1shot_full_gal", qf_os_qry, _concat_feats(gf_full, qf_os_sup), q_os_ids, g_full_ids + sup_ids),
        ("test_1shot_split_gal", qf_os_qry, _concat_feats(gf_os_cat, qf_os_sup), q_os_ids, os_cat_ids + sup_ids),
    ]
    for name, qf_j, gf_j, q_ids_j, g_ids_j in eval_jobs:
        r_j = eval_stage2_split(qf_j, gf_j, q_ids_j, g_ids_j, sku_meta, dev0, best_cfg, top_k=args.top_k)
        results["stage2"][name] = r_j
        print(
            f"  [S2 {name:24s}] S1={r_j['stage1_z_series']['overall']['R@1']:5.2f}% -> Gated={r_j['gated_v4']['overall']['R@1']:5.2f}% "
            f"({r_j['gain_overall_pp']:+.2f}pp) | Vol={r_j['gated_v4']['volume']['R@1']:5.2f}% MT={r_j['gated_v4']['type_microtext']['R@1']:5.2f}% "
            f"Flv={r_j['gated_v4']['flavor']['R@1']:5.2f}% TSR={r_j['gated_v4']['overall']['TSR']:5.2f}%",
            flush=True,
        )

    # 2b. Optional Hybrid (Stage 1 Top-50 + Stage 2 z_vol/z_detail Gated Rerank) — both Raw and +ZCA/CSLS!
    if args.eval_hybrid and s1_cached is not None:
        print("\n=== [Stage 4] Evaluating Hybrid (Stage 1 Top-50 + Stage 2 z_vol/z_detail Rerank) ===", flush=True)
        g_full_e, q_vs_e, q_un_e, q_co_e, sup_e, q_os_e = s1_cached
        g_seen_e = g_full_e[seen_idx_rows]
        _, (ht_d, hss_d, hsv_d, hsd_d) = run_hybrid_eval(
            q_vs_e[:n_dev], g_seen_e, dev_q_sel, gf_seen, dev_q_ids, g_seen_ids, sku_meta, dev0,
            {"w1": 0.25, "w2": 0.75, "tau": 0.03, "beta": 0.06, "gamma": 0.30, "top_k": args.top_k}, top_k=args.top_k,
        )
        h_cfg = tune_hybrid_gate_on_dev(ht_d, hss_d, hsv_d, hsd_d, dev_q_ids, g_seen_ids, sku_meta)
        results["hybrid_cfg"] = h_cfg
        results["hybrid"] = {}
        print(f"  Tuned Hybrid gate on val_seen dev: {h_cfg}", flush=True)
        for name, sq, sg, qf_j, gf_j, q_ids_j, g_ids_j in [
            ("val_seen", q_vs_e, g_seen_e, qf_val, gf_seen, q_vs_ids, g_seen_ids),
            ("test_unseen_full_gal", q_un_e, g_full_e, qf_unseen, gf_full, q_un_ids, g_full_ids),
            ("test_unseen_split_gal", q_un_e, g_full_e[unseen_idx_rows], qf_unseen, gf_unseen, q_un_ids, unseen_cat_ids),
            ("test_coldstart_full_gal", q_co_e, g_full_e, qf_cold, gf_full, q_co_ids, g_full_ids),
            ("test_coldstart_split_gal", q_co_e, g_full_e[cold_idx_rows], qf_cold, gf_cold, q_co_ids, cold_cat_ids),
            ("test_1shot_full_gal", q_os_e, np.concatenate([g_full_e, sup_e], 0), qf_os_qry, _concat_feats(gf_full, qf_os_sup), q_os_ids, g_full_ids + sup_ids),
        ]:
            hm, _ = run_hybrid_eval(sq, sg, qf_j, gf_j, q_ids_j, g_ids_j, sku_meta, dev0, h_cfg, top_k=args.top_k)
            results["hybrid"][name] = hm
            print(f"  [Hybrid {name:24s}] Ov={hm['overall']['R@1']:5.2f}% Vol={hm['volume']['R@1']:5.2f}% MT={hm['type_microtext']['R@1']:5.2f}% Flv={hm['flavor']['R@1']:5.2f}% TSR={hm['overall']['TSR']:5.2f}%", flush=True)

        if pp_artifacts is not None:
            st_zca, zw_g, zw_q_vs, zw_q_un, zw_q_co, zw_sup_real, zw_q_os, rg_zw = pp_artifacts
            rg_zw_seen = rg_zw[seen_idx_rows]
            rg_zw_un = rg_zw[unseen_idx_rows]
            rg_zw_co = rg_zw[cold_idx_rows]
            rg_zw_1s = np.concatenate([rg_zw, np.zeros((len(zw_sup_real),), dtype=np.float32)], 0)
            results["hybrid_zca_csls"] = {}
            for name, sq, sg, qf_j, gf_j, q_ids_j, g_ids_j, rg_j in [
                ("val_seen", zw_q_vs, zw_g[seen_idx_rows], qf_val, gf_seen, q_vs_ids, g_seen_ids, rg_zw_seen),
                ("test_unseen_full_gal", zw_q_un, zw_g, qf_unseen, gf_full, q_un_ids, g_full_ids, rg_zw),
                ("test_unseen_split_gal", zw_q_un, zw_g[unseen_idx_rows], qf_unseen, gf_unseen, q_un_ids, unseen_cat_ids, rg_zw_un),
                ("test_coldstart_full_gal", zw_q_co, zw_g, qf_cold, gf_full, q_co_ids, g_full_ids, rg_zw),
                ("test_coldstart_split_gal", zw_q_co, zw_g[cold_idx_rows], qf_cold, gf_cold, q_co_ids, cold_cat_ids, rg_zw_co),
                ("test_1shot_full_gal", zw_q_os, np.concatenate([zw_g, zw_sup_real], 0), qf_os_qry, _concat_feats(gf_full, qf_os_sup), q_os_ids, g_full_ids + sup_ids, rg_zw_1s),
            ]:
                hm, _ = run_hybrid_eval(sq, sg, qf_j, gf_j, q_ids_j, g_ids_j, sku_meta, dev0, h_cfg, top_k=args.top_k, hubness_r_g=rg_j, csls_lam=0.25)
                results["hybrid_zca_csls"][name] = hm
                print(f"  [Hybrid+ZCA+CSLS {name:20s}] Ov={hm['overall']['R@1']:5.2f}% Vol={hm['volume']['R@1']:5.2f}% MT={hm['type_microtext']['R@1']:5.2f}% Flv={hm['flavor']['R@1']:5.2f}% TSR={hm['overall']['TSR']:5.2f}%", flush=True)

    # 3. Geometry stress test (600 Volume queries from test_unseen_clusters)
    unseen_cat_id_set = {r["sku_id"] for r in unseen_cat_recs}
    vol_unseen = [
        r for r in idx.splits["test_unseen_clusters"]
        if r["cluster_type"] == "Volume-Confused" and r["sku_id"] in unseen_cat_id_set
    ]
    q_vol_stress = vol_unseen[: (60 if args.smoke else 600)]
    results["geometry_stress"] = run_geometry_stress(
        s2_models, devices, args.data_dir, unseen_cat_recs, q_vol_stress, unseen_cat_ids, dev0
    )

    # 4. Independent OCR causal masking re-check (all 349 test type_microtext queries)
    mt_test = [
        r for r in (idx.splits["test_unseen_clusters"] + idx.splits["test_coldstart"])
        if r["subtype"] == "type_microtext"
    ]
    if args.smoke:
        mt_test = mt_test[:24]
    mt_gal_skus = {r["sku_id"] for r in mt_test}
    mt_gal_cids = {sku_meta[s]["cluster_id"] for s in mt_gal_skus}
    mt_gal_recs = [all_cat_map[s] for s in sorted(all_cat_map.keys()) if s in mt_gal_skus or sku_meta[s]["cluster_id"] in mt_gal_cids]
    if len(mt_gal_recs) < 200:
        extra = [r for r in unseen_cat_recs if r["sku_id"] not in {x["sku_id"] for x in mt_gal_recs}][: 200 - len(mt_gal_recs)]
        mt_gal_recs.extend(extra)
    results["causal_masking"] = run_ocr_masking_check(
        s2_models[0], args.data_dir, mt_test, mt_gal_recs, [r["sku_id"] for r in mt_gal_recs], sku_meta, best_cfg, dev0,
        tight_crop_pad_frac=args.tight_crop_pad_frac,
    )

    # 5. Purity & Latency Audit
    results["purity_and_latency"] = run_latency_and_purity_audit(
        args.stage1_ckpt, args.stage2_ckpt, s2_models, gf_full, qf_unseen, devices
    )
    if args.eval_rp2k:
        results["rp2k"] = eval_rp2k_suite(
            args.backbone, args.stage1_ckpt, args.rp2k_dir, args.rp2k_splits, devices,
            s2_models=s2_models, hybrid_cfg=results.get("hybrid_cfg") or results.get("reranker_cfg"),
            bs_single=args.rp2k_bs_single, bs_v4=args.rp2k_bs_v4, top_k=args.top_k,
        )
    results["total_eval_sec"] = round(time.time() - t0, 1)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown_report(results, args.out_md)
    print(f"\n[Stage 4 Eval] DONE in {results['total_eval_sec']}s -> {args.out_json} & {args.out_md}", flush=True)



if __name__ == "__main__":
    main()
