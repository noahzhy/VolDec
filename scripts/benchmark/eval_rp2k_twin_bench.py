"""Track A Zero-Shot Cross-Dataset Evaluation & Reviewer Defense Suite on RP2K Twin-Benchmark.

Evaluates purely visual encoders (0 ms text / JEPA inference overhead) across 2x L20 BF16:
  1. DINOv3-L/16-384 (vanilla, LB-128, STRICT CLS token feats[:, 0], assert shape[1]==581)
  2. SigLIP 2-Large-384 (vanilla, LB-128)
  3. Cat2Real-DINOv3-384 (official 384x384 Resize & LB-W255)
  4. OmniSKU-120K Stage 1 (stage1_best.pt, LB-128)
  5. OmniSKU-120K Stage 2 VolDec-V4 (stage2_best.pt: z_series, z_vol, Gated default & dev-calib)
  6. Hybrid: Stage 1 Top-50 Shortlist + Stage 2 (z_vol + z_detail) Gated Rerank (default & dev-calib)

IMPORTANT: Every RP2K image (both Gallery anchor and Query) is a real-shelf crop,
so `tight_white=False` is enforced everywhere and `tight_crop_catalog` is NEVER called.

Also runs:
  - McNemar's exact/chi2 test + Paired Bootstrap 95% CI (B=2000)
  - Defense 1: CPU RapidOCR (PP-OCRv4) cascade control vs FAISS HNSW-1024 + GPU FP16 rerank
               latency (P50/P99) and index memory savings
  - Defense 2: ±20% anisotropic stretch sensitivity (n=200 Volume) & 4px OCR spec-box erasure
               causal audit with matched-area random-box control
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
from pathlib import Path
import random
import re
import sys
import time

import faiss
import numpy as np
from PIL import Image
from rapidocr_onnxruntime import RapidOCR
from safetensors.torch import load_file
from scipy.stats import binomtest, chi2 as chi2_dist
import timm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import AutoModel, SiglipVisionModel

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_causal_masking import (  # noqa: E402
    _NUM_UNIT_RE,
    clamp_box,
    erase_boxes,
    sample_matched_random_boxes,
)
from scripts.eval_omnisku120k_suite import load_stage2_encoder  # noqa: E402
from voldec.data.transforms import (  # noqa: E402
    apply_anisotropic_stretch,
    letterbox_with_meta,
    make_normalize,
)

GRAY_FILL = (128, 128, 128)
WHITE_FILL = (255, 255, 255)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SIGLIP_MEAN = (0.5, 0.5, 0.5)
SIGLIP_STD = (0.5, 0.5, 0.5)

TIMM_DINOV3_NAME = "vit_large_patch16_dinov3.lvd1689m"


# --- Datasets (strictly tight_white=False for ALL real-shelf RP2K crops) ---

class RP2KSingleVecDataset(Dataset):
    def __init__(
        self,
        data_dir: Path,
        records: list[dict],
        mode: str = "lb128",
        mean=SIGLIP_MEAN,
        std=SIGLIP_STD,
        size: int = 384,
        stretch: float = 0.0,
        override_images: list[Image.Image] | None = None,
    ):
        assert mode in ("resize", "lb128", "lb_w255")
        self.data_dir = data_dir
        self.records = records
        self.mode = mode
        self.size = size
        self.stretch = stretch
        self.override_images = override_images
        self.norm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

    def __len__(self):
        return len(self.override_images) if self.override_images is not None else len(self.records)

    def __getitem__(self, idx: int):
        if self.override_images is not None:
            im = self.override_images[idx].convert("RGB")
        else:
            with Image.open(self.data_dir / self.records[idx]["rel_path"]) as raw:
                im = raw.convert("RGB")
        if self.stretch != 0.0:
            im = apply_anisotropic_stretch(im, self.stretch)
        if self.mode == "resize":
            out = im.resize((self.size, self.size), Image.BICUBIC)
        elif self.mode == "lb128":
            out, _, _ = letterbox_with_meta(im, size=self.size, fill=GRAY_FILL, patch_size=16, tight_white=False)
        else:
            out, _, _ = letterbox_with_meta(im, size=self.size, fill=WHITE_FILL, patch_size=16, tight_white=False)
        return self.norm(out)


class RP2KV4Dataset(Dataset):
    def __init__(
        self,
        data_dir: Path,
        records: list[dict],
        size: int = 384,
        patch_size: int = 16,
        stretch: float = 0.0,
        override_images: list[Image.Image] | None = None,
    ):
        self.data_dir = data_dir
        self.records = records
        self.size = size
        self.patch_size = patch_size
        self.stretch = stretch
        self.override_images = override_images
        self.norm = make_normalize(mean=SIGLIP_MEAN, std=SIGLIP_STD)

    def __len__(self):
        return len(self.override_images) if self.override_images is not None else len(self.records)

    def __getitem__(self, idx: int):
        if self.override_images is not None:
            im = self.override_images[idx].convert("RGB")
        else:
            with Image.open(self.data_dir / self.records[idx]["rel_path"]) as raw:
                im = raw.convert("RGB")
        if self.stretch != 0.0:
            im = apply_anisotropic_stretch(im, self.stretch)
        xs = self.norm(im.resize((self.size, self.size), Image.BICUBIC))
        cv, gm, pm = letterbox_with_meta(im, size=self.size, fill=GRAY_FILL, patch_size=self.patch_size, tight_white=False)
        xv = self.norm(cv)
        return xs, xv, torch.from_numpy(pm), torch.from_numpy(gm)


# --- Multi-GPU Extraction Helpers ---

def _extract_2gpu_single(models: list, devices: list[torch.device], ds: Dataset, batch_size: int, fwd_fn, num_workers: int = 8) -> np.ndarray:
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    @torch.inference_mode()
    def _run(model, dev, xb):
        return fwd_fn(model, dev, xb)

    parts = []
    if len(devices) == 1:
        for xb in dl:
            parts.append(_run(models[0], devices[0], xb))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as ex:
            pending = []
            for bi, xb in enumerate(dl):
                gi = bi % len(devices)
                pending.append(ex.submit(_run, models[gi], devices[gi], xb))
                if len(pending) >= len(devices) * 2:
                    parts.append(pending.pop(0).result())
            for fut in pending:
                parts.append(fut.result())
    return np.concatenate(parts, 0) if parts else np.zeros((0, 1024), dtype=np.float16)


def _extract_2gpu_v4(models: list, devices: list[torch.device], ds: Dataset, batch_size: int, num_workers: int = 8) -> dict:
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    @torch.inference_mode()
    def _run(model, dev, batch):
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
            parts.append(_run(models[0], devices[0], batch))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as ex:
            pending = []
            for bi, batch in enumerate(dl):
                gi = bi % len(devices)
                pending.append(ex.submit(_run, models[gi], devices[gi], batch))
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


def load_vanilla_dinov3_strict_cls(model_dir: Path, dev: torch.device):
    m = timm.create_model(TIMM_DINOV3_NAME, pretrained=False, num_classes=0, img_size=384)
    sd = load_file(str(model_dir / "model.safetensors"))
    m.load_state_dict(sd, strict=True)
    return m.to(dev).eval()


def fwd_dinov3_cls(model, dev, xb):
    xb = xb.to(dev, non_blocking=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        feats = model.forward_features(xb)
        assert feats.shape[1] == 581, f"Expected 581 tokens (1 CLS + 4 reg + 576 patches), got {feats.shape}"
        cls_tok = F.normalize(feats[:, 0].float(), dim=-1)
    return cls_tok.to(torch.float16).cpu().numpy()


def fwd_cat2real_cls(model, dev, xb):
    xb = xb.to(dev, non_blocking=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(pixel_values=xb)
        p = out.pooler_output if out.pooler_output is not None else out.last_hidden_state[:, 0]
        p = F.normalize(p.float(), dim=-1)
    return p.to(torch.float16).cpu().numpy()


def fwd_siglip(model, dev, xb):
    xb = xb.to(dev, non_blocking=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        p = F.normalize(model(pixel_values=xb).pooler_output.float(), dim=-1)
    return p.to(torch.float16).cpu().numpy()


# --- Retrieval Scoring, Intra-Cluster R@1, CFPR, Gate Tuning ---

@torch.inference_mode()
def compute_topk_single(q_emb: np.ndarray, g_emb: np.ndarray, dev: torch.device, top_k: int = 50, chunk: int = 1024):
    gt = torch.from_numpy(g_emb).to(dev, dtype=torch.float16)
    k = min(top_k, gt.size(0))
    idx_l, sc_l = [], []
    for i in range(0, len(q_emb), chunk):
        qt = torch.from_numpy(q_emb[i : i + chunk]).to(dev, dtype=torch.float16)
        sc, ti = torch.topk(torch.matmul(qt, gt.T), k=k, dim=1)
        idx_l.append(ti.cpu().numpy().astype(np.int32))
        sc_l.append(sc.float().cpu().numpy().astype(np.float32))
    del gt
    torch.cuda.empty_cache()
    return np.concatenate(idx_l, 0), np.concatenate(sc_l, 0)


@torch.inference_mode()
def compute_topk_rerank_scores(
    q_coarse: np.ndarray,
    g_coarse: np.ndarray,
    q_s2: dict,
    g_s2: dict,
    dev: torch.device,
    top_k: int = 50,
    chunk: int = 256,
):
    gc = torch.from_numpy(g_coarse).to(dev, dtype=torch.float16)
    gv = torch.from_numpy(g_s2["z_vol"]).to(dev, dtype=torch.float16)
    gd = torch.from_numpy(g_s2["z_detail"]).to(dev, dtype=torch.float16)
    gm = torch.from_numpy(g_s2["det_mask"]).to(dev, dtype=torch.float16)
    k = min(top_k, gc.size(0))

    ti_l, ss_l, sv_l, sd_l = [], [], [], []
    for i in range(0, len(q_coarse), chunk):
        qc = torch.from_numpy(q_coarse[i : i + chunk]).to(dev, dtype=torch.float16)
        qv = torch.from_numpy(q_s2["z_vol"][i : i + chunk]).to(dev, dtype=torch.float16)
        qd = torch.from_numpy(q_s2["z_detail"][i : i + chunk]).to(dev, dtype=torch.float16)
        qm = torch.from_numpy(q_s2["det_mask"][i : i + chunk]).to(dev, dtype=torch.float16)

        top_ss, top_idx = torch.topk(torch.matmul(qc, gc.T), k=k, dim=1)
        cand_v = gv[top_idx]
        sv = (cand_v * qv.unsqueeze(1)).sum(dim=-1).float()
        cand_d = gd[top_idx]
        cand_m = gm[top_idx]
        sim_d = torch.einsum("cpw,ckqw->ckpq", qd, cand_d)
        sim_d = sim_d.masked_fill(cand_m.unsqueeze(2) <= 0.5, -1e4)
        max_d = sim_d.max(dim=-1).values
        sd = (max_d.float() * qm.float().unsqueeze(1)).sum(dim=-1) / qm.float().sum(dim=-1, keepdim=True).clamp(min=1.0)

        ti_l.append(top_idx.cpu().numpy().astype(np.int32))
        ss_l.append(top_ss.float().cpu().numpy().astype(np.float32))
        sv_l.append(sv.cpu().numpy().astype(np.float32))
        sd_l.append(sd.cpu().numpy().astype(np.float32))

    del gc, gv, gd, gm
    torch.cuda.empty_cache()
    return (
        np.concatenate(ti_l, 0),
        np.concatenate(ss_l, 0),
        np.concatenate(sv_l, 0),
        np.concatenate(sd_l, 0),
    )


def apply_gate(ss_k: np.ndarray, sv_k: np.ndarray, sd_k: np.ndarray, w1: float, w2: float, tau: float, beta: float, gamma: float):
    ds = ss_k[:, 0] - (ss_k[:, 1] if ss_k.shape[1] > 1 else ss_k[:, 0])
    eta = 1.0 / (1.0 + np.exp(-np.clip((tau - ds) / max(beta, 1e-4), -20.0, 20.0)))
    blend = gamma * eta[:, None]
    fin = (1.0 - blend) * ss_k + blend * (w1 * sv_k + w2 * sd_k)
    return fin, float(eta.mean())


def tune_gate_on_dev(top_idx, ss_k, sv_k, sd_k, q_sku_arr, g_sku_arr, fixed_gamma: float | None = None):
    best_acc = -1.0
    gammas = (fixed_gamma,) if fixed_gamma is not None else (0.15, 0.30, 0.50, 0.75, 1.00)
    best_cfg = {"w1": 0.40, "w2": 0.60, "tau": 0.06, "beta": 0.06, "gamma": gammas[0]}
    for w1 in (0.15, 0.25, 0.40, 0.55, 0.70):
        w2 = round(1.0 - w1, 2)
        for tau in (0.03, 0.06, 0.10, 0.16, 0.24):
            for beta in (0.03, 0.06):
                for gamma in gammas:
                    fin, eta_m = apply_gate(ss_k, sv_k, sd_k, w1, w2, tau, beta, gamma)
                    top1_gi = top_idx[np.arange(len(q_sku_arr)), np.argmax(fin, axis=1)]
                    acc = float(np.mean(g_sku_arr[top1_gi] == q_sku_arr))
                    if acc > best_acc:
                        best_acc = acc
                        best_cfg = {
                            "w1": w1, "w2": w2, "tau": tau, "beta": beta, "gamma": gamma,
                            "mean_eta_dev": round(eta_m, 4), "dev_r1": round(acc * 100.0, 2),
                        }
    return best_cfg


def compute_intra_cluster_hits(q_emb: np.ndarray, g_emb: np.ndarray, q_ids: list[str], g_ids: list[str], sku_meta: dict) -> np.ndarray:
    """For each twin query, return 1.0 if exact SKU wins within its own twin cluster, else 0.0 (NaN for Easy)."""
    g_row_by_sku = {s: i for i, s in enumerate(g_ids)}
    cl_members: dict[str, list[int]] = {}
    for s, gi in g_row_by_sku.items():
        cid = sku_meta[s]["cluster_id"]
        if sku_meta[s]["cluster_type"] != "Easy":
            cl_members.setdefault(cid, []).append(gi)

    out = np.full(len(q_ids), np.nan, dtype=np.float32)
    qf = q_emb.astype(np.float32)
    gf = g_emb.astype(np.float32)
    for i, s in enumerate(q_ids):
        m = sku_meta[s]
        if m["cluster_type"] == "Easy":
            continue
        rows = cl_members.get(m["cluster_id"], [])
        if len(rows) < 2:
            continue
        sims = gf[rows] @ qf[i]
        pred_s = g_ids[rows[int(np.argmax(sims))]]
        out[i] = 1.0 if pred_s == s else 0.0
    return out


def compute_intra_cluster_hits_gated(
    q_s1_or_s: np.ndarray,
    g_s1_or_s: np.ndarray,
    q_s2: dict,
    g_s2: dict,
    q_ids: list[str],
    g_ids: list[str],
    sku_meta: dict,
    cfg: dict,
) -> np.ndarray:
    g_row_by_sku = {s: i for i, s in enumerate(g_ids)}
    cl_members: dict[str, list[int]] = {}
    for s, gi in g_row_by_sku.items():
        cid = sku_meta[s]["cluster_id"]
        if sku_meta[s]["cluster_type"] != "Easy":
            cl_members.setdefault(cid, []).append(gi)

    out = np.full(len(q_ids), np.nan, dtype=np.float32)
    qc = q_s1_or_s.astype(np.float32)
    gc = g_s1_or_s.astype(np.float32)
    qv = q_s2["z_vol"].astype(np.float32)
    gv = g_s2["z_vol"].astype(np.float32)
    qd = q_s2["z_detail"].astype(np.float32)
    gd = g_s2["z_detail"].astype(np.float32)
    qm = q_s2["det_mask"].astype(np.float32)
    gm = g_s2["det_mask"].astype(np.float32)

    for i, s in enumerate(q_ids):
        m = sku_meta[s]
        if m["cluster_type"] == "Easy":
            continue
        rows = cl_members.get(m["cluster_id"], [])
        if len(rows) < 2:
            continue
        ss = gc[rows] @ qc[i]
        order = np.argsort(-ss)
        ss_ord = ss[order][None, :]
        r_ord = [rows[int(j)] for j in order]
        sv = (gv[r_ord] @ qv[i])[None, :]
        # MaxSim detail
        sd_list = []
        qm_sum = max(1.0, float(qm[i].sum()))
        for gi in r_ord:
            sim_d = qd[i] @ gd[gi].T  # (64, 64)
            sim_d[:, gm[gi] <= 0.5] = -1e4
            sd_list.append(float((sim_d.max(axis=1) * qm[i]).sum() / qm_sum))
        sd = np.array(sd_list, dtype=np.float32)[None, :]
        fin, _ = apply_gate(ss_ord, sv, sd, cfg["w1"], cfg["w2"], cfg["tau"], cfg["beta"], cfg["gamma"])
        pred_s = g_ids[r_ord[int(np.argmax(fin[0]))]]
        out[i] = 1.0 if pred_s == s else 0.0
    return out


def summarize_ranking(
    top_idx_ordered: np.ndarray,
    q_ids: list[str],
    g_ids: list[str],
    sku_meta: dict,
    intra_hits: np.ndarray | None = None,
    coarse_top1_gi: np.ndarray | None = None,
) -> tuple[dict, np.ndarray]:
    """Compute full diagnostics + return binary Top-1 hit array (uint8) for McNemar/Bootstrap."""
    g_sku_map = {s: i for i, s in enumerate(g_ids)}
    g_cl_map = {c: i for i, c in enumerate(sorted({sku_meta[s]["cluster_id"] for s in g_ids}))}
    g_sku_arr = np.array([g_sku_map[s] for s in g_ids], dtype=np.int32)
    g_cl_arr = np.array([g_cl_map[sku_meta[s]["cluster_id"]] for s in g_ids], dtype=np.int32)

    q_sku_arr = np.array([g_sku_map[s] for s in q_ids], dtype=np.int32)
    q_cl_arr = np.array([g_cl_map[sku_meta[s]["cluster_id"]] for s in q_ids], dtype=np.int32)
    q_ctype = np.array([sku_meta[s]["cluster_type"] for s in q_ids])
    q_vsub = np.array([sku_meta[s]["vol_subtype"] for s in q_ids])

    pred_skus = g_sku_arr[top_idx_ordered]
    pred_top1_gi = top_idx_ordered[:, 0]
    pred_top1_cl = g_cl_arr[pred_top1_gi]

    hit1 = (pred_skus[:, 0] == q_sku_arr).astype(np.float32)
    k5 = min(5, pred_skus.shape[1])
    hit5 = (pred_skus[:, :k5] == q_sku_arr[:, None]).any(axis=1).astype(np.float32)
    tsr = ((pred_skus[:, 0] != q_sku_arr) & (pred_top1_cl == q_cl_arr)).astype(np.float32)

    # mAP@K (since each SKU has exactly 1 Gallery anchor, AP = 1/rank if present in Top-K else 0)
    matches = (pred_skus == q_sku_arr[:, None])
    has_match = matches.any(axis=1)
    first_rank = np.argmax(matches, axis=1) + 1
    ap = np.where(has_match, 1.0 / first_rank, 0.0).astype(np.float32)

    # CFPR: fraction of queries where coarse Top-1 was in GT cluster and reranker moved Top-1 to a WRONG cluster
    cfpr_arr = None
    if coarse_top1_gi is not None:
        coarse_in_cl = (g_cl_arr[coarse_top1_gi] == q_cl_arr)
        rerank_out_cl = (pred_top1_cl != q_cl_arr)
        cfpr_arr = (coarse_in_cl & rerank_out_cl).astype(np.float32)

    # Macro SKU-weighted R@1
    sku_accs = []
    for sq in np.unique(q_sku_arr):
        m = q_sku_arr == sq
        sku_accs.append(float(hit1[m].mean()))
    macro_r1 = float(np.mean(sku_accs) * 100.0) if sku_accs else 0.0

    def _pack(mask: np.ndarray):
        n = int(mask.sum())
        if n == 0:
            return {"n": 0, "R@1": 0.0, "R@5": 0.0, "gap_r5_r1": 0.0, "mAP@50": 0.0, "TSR": 0.0}
        r1 = float(hit1[mask].mean() * 100.0)
        r5 = float(hit5[mask].mean() * 100.0)
        d = {
            "n": n,
            "R@1": round(r1, 2),
            "R@5": round(r5, 2),
            "gap_r5_r1": round(r5 - r1, 2),
            "mAP@50": round(float(ap[mask].mean() * 100.0), 2),
            "TSR": round(float(tsr[mask].mean() * 100.0), 2),
        }
        if intra_hits is not None:
            valid = mask & (~np.isnan(intra_hits))
            if valid.any():
                d["intra_cluster_R@1"] = round(float(intra_hits[valid].mean() * 100.0), 2)
                d["intra_cluster_n"] = int(valid.sum())
        if cfpr_arr is not None:
            d["CFPR"] = round(float(cfpr_arr[mask].mean() * 100.0), 2)
        return d

    am = np.ones(len(q_ids), dtype=bool)
    res = {
        "overall": {**_pack(am), "macro_R@1": round(macro_r1, 2)},
        "volume": _pack(q_ctype == "Volume-Confused"),
        "flavor": _pack(q_ctype == "Flavor-Confused"),
        "easy": _pack(q_ctype == "Easy"),
        "type_ar": _pack(q_vsub == "type_ar"),
        "type_scale": _pack(q_vsub == "type_scale"),
        "type_microtext": _pack(q_vsub == "type_microtext"),
    }
    return res, hit1.astype(np.uint8)


def mcnemar_and_bootstrap(hits_a: np.ndarray, hits_b: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    """Compare model A vs model B on identical paired binary Top-1 hits."""
    a = hits_a.astype(np.int32)
    b = hits_b.astype(np.int32)
    n01 = int(((a == 0) & (b == 1)).sum())  # B wins
    n10 = int(((a == 1) & (b == 0)).sum())  # A wins
    disc = n10 + n01
    if disc == 0:
        pval = 1.0
        method = "exact"
    elif disc < 25:
        pval = float(binomtest(min(n10, n01), disc, 0.5).pvalue)
        method = "exact"
    else:
        chi2 = ((abs(n10 - n01) - 1.0) ** 2) / disc
        pval = float(chi2_dist.sf(chi2, df=1))
        method = "chi2_cc"

    diff = (a - b).astype(np.float32) * 100.0
    delta_pp = float(diff.mean())
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "delta_pp_a_minus_b": round(delta_pp, 2),
        "ci95_lo": round(float(lo), 2),
        "ci95_hi": round(float(hi), 2),
        "a_wins": n10,
        "b_wins": n01,
        "mcnemar_p": float(pval),
        "mcnemar_method": method,
    }


# --- Defense 1: Cascade OCR Control & HNSW+Rerank Latency / Memory ---

def run_defense1_ocr_and_latency(
    data_dir: Path,
    bench: dict,
    s1_g: np.ndarray,
    s2_g: dict,
    s1_q_sample: np.ndarray,
    s2_q_sample: dict,
    dev0: torch.device,
    seed: int = 42,
) -> tuple[dict, list[dict]]:
    print("\n=== [Defense 1] Cascade RapidOCR Control & HNSW+GPU-FP16 Latency/Memory ===", flush=True)
    sku_meta = bench["sku_meta"]
    queries = bench["queries"]
    unseen_qi = bench["splits"]["unseen_twin"]["query_indices"]
    rng = random.Random(seed)

    # Stratified sample up to 300 unseen_twin Volume queries (prioritize SKUs with numeric gt_spec_numbers)
    by_sub: dict[str, list[int]] = {"type_ar": [], "type_scale": [], "type_microtext": []}
    for qi in unseen_qi:
        sm = sku_meta[queries[qi]["sku_id"]]
        if sm["cluster_type"] == "Volume-Confused":
            by_sub.setdefault(sm["vol_subtype"], []).append(qi)

    ocr_qi: list[int] = []
    for st in ("type_ar", "type_scale", "type_microtext"):
        pool = by_sub.get(st, [])
        with_num = [qi for qi in pool if sku_meta[queries[qi]["sku_id"]]["gt_spec_numbers"]]
        no_num = [qi for qi in pool if not sku_meta[queries[qi]["sku_id"]]["gt_spec_numbers"]]
        rng.shuffle(with_num)
        rng.shuffle(no_num)
        ordered = with_num + no_num
        ocr_qi.extend(ordered[:100])
    # Top up to 300 if any subtype had < 100
    if len(ocr_qi) < 300:
        used = set(ocr_qi)
        extra = [qi for st in by_sub for qi in by_sub[st] if qi not in used]
        rng.shuffle(extra)
        ocr_qi.extend(extra[: 300 - len(ocr_qi)])

    ocr = RapidOCR()
    times_ms = []
    n_any_digit = 0
    n_with_gt = 0
    n_gt_hit = 0
    mt_with_gt = 0
    mt_gt_hit = 0
    mt_any_digit = 0
    mt_total = 0
    detected_spec_records: list[dict] = []

    for qi in ocr_qi:
        rec = queries[qi]
        sm = sku_meta[rec["sku_id"]]
        with Image.open(data_dir / rec["rel_path"]) as raw:
            im = raw.convert("RGB")
        arr = np.asarray(im)
        t0 = time.perf_counter()
        res, _ = ocr(arr)
        dt = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt)

        all_text = ""
        spec_boxes = []
        h, w = arr.shape[:2]
        if res:
            for item in res:
                pts, txt, _conf = item[0], str(item[1]), float(item[2])
                all_text += " " + txt
                if _NUM_UNIT_RE.search(txt):
                    xs = [p[0] for p in pts]
                    ys = [p[1] for p in pts]
                    spec_boxes.append(clamp_box(min(xs), min(ys), max(xs), max(ys), w, h, pad=4))

        has_digit = bool(re.search(r"\d", all_text))
        if has_digit:
            n_any_digit += 1
        if sm["vol_subtype"] == "type_microtext":
            mt_total += 1
            if has_digit:
                mt_any_digit += 1

        gt_nums = sm["gt_spec_numbers"]
        if gt_nums:
            n_with_gt += 1
            nums_found = set(re.findall(r"\d+(?:\.\d+)?", all_text))
            hit = any(g in nums_found for g in gt_nums)
            if hit:
                n_gt_hit += 1
            if sm["vol_subtype"] == "type_microtext":
                mt_with_gt += 1
                if hit:
                    mt_gt_hit += 1

        if spec_boxes and len(detected_spec_records) < 200:
            detected_spec_records.append({"qi": qi, "rec": rec, "spec_boxes": spec_boxes})

    # Benchmark FAISS HNSW-1024 + GPU FP16 Top-50 Stage-2 rerank on actual RP2K gallery
    g_f32 = s1_g.astype(np.float32)
    index = faiss.IndexHNSWFlat(g_f32.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 200
    index.hnsw.efSearch = 128
    index.add(g_f32)

    gv = torch.from_numpy(s2_g["z_vol"]).to(dev0, dtype=torch.float16)
    gd = torch.from_numpy(s2_g["z_detail"]).to(dev0, dtype=torch.float16)
    gm = torch.from_numpy(s2_g["det_mask"]).to(dev0, dtype=torch.float16)

    n_lat = min(300, len(s1_q_sample))
    q_f32 = s1_q_sample[:n_lat].astype(np.float32)
    qv_t = torch.from_numpy(s2_q_sample["z_vol"][:n_lat]).to(dev0, dtype=torch.float16)
    qd_t = torch.from_numpy(s2_q_sample["z_detail"][:n_lat]).to(dev0, dtype=torch.float16)
    qm_t = torch.from_numpy(s2_q_sample["det_mask"][:n_lat]).to(dev0, dtype=torch.float16)

    # Warmup
    with torch.inference_mode():
        for i in range(10):
            _, ti_np = index.search(q_f32[i : i + 1], 50)
            ti = torch.from_numpy(ti_np[0]).to(dev0, dtype=torch.long)
            _ = (gv[ti] * qv_t[i].unsqueeze(0)).sum(-1)
            sim_d = torch.einsum("pw,kqw->kpq", qd_t[i], gd[ti])
            _ = sim_d.max(dim=-1).values.mean(-1)
        torch.cuda.synchronize(dev0)

        hnsw_ms, rerank_ms, total_ms = [], [], []
        for i in range(n_lat):
            t0 = time.perf_counter()
            _, ti_np = index.search(q_f32[i : i + 1], 50)
            t1 = time.perf_counter()
            ti = torch.from_numpy(ti_np[0]).to(dev0, dtype=torch.long)
            sv = (gv[ti] * qv_t[i].unsqueeze(0)).sum(-1)
            sim_d = torch.einsum("pw,kqw->kpq", qd_t[i], gd[ti])
            sim_d = sim_d.masked_fill(gm[ti].unsqueeze(1) <= 0.5, -1e4)
            sd = (sim_d.max(dim=-1).values.float() * qm_t[i].float().unsqueeze(0)).sum(-1) / qm_t[i].float().sum().clamp(min=1.0)
            _ = 0.25 * sv + 0.75 * sd
            torch.cuda.synchronize(dev0)
            t2 = time.perf_counter()
            hnsw_ms.append((t1 - t0) * 1000.0)
            rerank_ms.append((t2 - t1) * 1000.0)
            total_ms.append((t2 - t0) * 1000.0)

    del gv, gd, gm
    torch.cuda.empty_cache()

    n_gal = len(s1_g)
    mem_1024_fp16_mb = n_gal * 1024 * 2 / (1024 ** 2)
    mem_colbert_fp16_mb = n_gal * 64 * 128 * 2 / (1024 ** 2)
    mem_1024_56k_mb = 56516 * 1024 * 2 / (1024 ** 2)
    mem_colbert_56k_mb = 56516 * 64 * 128 * 2 / (1024 ** 2)

    out = {
        "rapidocr_cpu": {
            "n_queries": len(ocr_qi),
            "n_with_gt_spec_num": n_with_gt,
            "any_digit_rate_pct": round(100.0 * n_any_digit / max(1, len(ocr_qi)), 2),
            "exact_spec_recall_pct": round(100.0 * n_gt_hit / max(1, n_with_gt), 2),
            "microtext_n": mt_total,
            "microtext_any_digit_pct": round(100.0 * mt_any_digit / max(1, mt_total), 2),
            "microtext_with_gt_spec_num": mt_with_gt,
            "microtext_exact_spec_recall_pct": round(100.0 * mt_gt_hit / max(1, mt_with_gt), 2),
            "latency_p50_ms": round(float(np.percentile(times_ms, 50)), 2),
            "latency_p95_ms": round(float(np.percentile(times_ms, 95)), 2),
            "latency_p99_ms": round(float(np.percentile(times_ms, 99)), 2),
            "n_detected_spec_box_queries": len(detected_spec_records),
        },
        "voldec_two_stage_retrieval": {
            "gallery_size": n_gal,
            "top_k": 50,
            "hnsw_p50_ms": round(float(np.percentile(hnsw_ms, 50)), 3),
            "hnsw_p99_ms": round(float(np.percentile(hnsw_ms, 99)), 3),
            "gpu_fp16_rerank_p50_ms": round(float(np.percentile(rerank_ms, 50)), 3),
            "gpu_fp16_rerank_p99_ms": round(float(np.percentile(rerank_ms, 99)), 3),
            "total_p50_ms": round(float(np.percentile(total_ms, 50)), 3),
            "total_p99_ms": round(float(np.percentile(total_ms, 99)), 3),
            "speedup_vs_ocr_p50": round(float(np.percentile(times_ms, 50)) / max(1e-3, float(np.percentile(total_ms, 50))), 1),
        },
        "index_memory_fp16": {
            "rp2k_single_vec_1024_mb": round(mem_1024_fp16_mb, 2),
            "rp2k_colbert_64x128_mb": round(mem_colbert_fp16_mb, 2),
            "memory_savings_pct": round(100.0 * (1.0 - mem_1024_fp16_mb / mem_colbert_fp16_mb), 2),
            "ref_56k_single_vec_1024_mb": round(mem_1024_56k_mb, 1),
            "ref_56k_colbert_64x128_mb": round(mem_colbert_56k_mb, 1),
        },
    }
    print(f"  RapidOCR: exact_spec={out['rapidocr_cpu']['exact_spec_recall_pct']}% (MT={out['rapidocr_cpu']['microtext_exact_spec_recall_pct']}%), P50={out['rapidocr_cpu']['latency_p50_ms']}ms P99={out['rapidocr_cpu']['latency_p99_ms']}ms", flush=True)
    print(f"  VolDec HNSW+FP16: P50={out['voldec_two_stage_retrieval']['total_p50_ms']}ms P99={out['voldec_two_stage_retrieval']['total_p99_ms']}ms ({out['voldec_two_stage_retrieval']['speedup_vs_ocr_p50']}x faster), mem savings={out['index_memory_fp16']['memory_savings_pct']}%", flush=True)
    return out, detected_spec_records


def _maxsim_pair(qd: np.ndarray, gd: np.ndarray, qm: np.ndarray, gm: np.ndarray) -> np.ndarray:
    """Pairwise positive MaxSim scores for N queries vs their matched N gallery anchors."""
    out = np.zeros(len(qd), dtype=np.float32)
    for i in range(len(qd)):
        sim = qd[i].astype(np.float32) @ gd[i].astype(np.float32).T
        sim[:, gm[i] <= 0.5] = -1e4
        denom = max(1.0, float(qm[i].sum()))
        out[i] = float((sim.max(axis=1) * qm[i].astype(np.float32)).sum() / denom)
    return out


def _eval_erased_condition(
    model_name: str,
    imgs_orig: list[Image.Image],
    imgs_erased: list[Image.Image],
    imgs_ctrl: list[Image.Image],
    gt_g_idx: np.ndarray,
    full_g_emb,
    forward_single_fn,
    model,
    dev: torch.device,
    mode: str | None = None,
    mean=None,
    std=None,
    is_v4: bool = False,
    s2_cfg: dict | None = None,
) -> dict:
    recs_dummy = []
    if not is_v4:
        def _enc(ims):
            ds = RP2KSingleVecDataset(Path("."), recs_dummy, mode=mode, mean=mean, std=std, override_images=ims)
            return _extract_2gpu_single([model], [dev], ds, 64, forward_single_fn, num_workers=0)

        e0 = _enc(imgs_orig).astype(np.float32)
        ee = _enc(imgs_erased).astype(np.float32)
        ec = _enc(imgs_ctrl).astype(np.float32)
        gf = full_g_emb.astype(np.float32)
        sim0 = (e0 * gf[gt_g_idx]).sum(1)
        sime = (ee * gf[gt_g_idx]).sum(1)
        simc = (ec * gf[gt_g_idx]).sum(1)
        r1_0 = float((np.argmax(e0 @ gf.T, axis=1) == gt_g_idx).mean() * 100.0)
        r1_e = float((np.argmax(ee @ gf.T, axis=1) == gt_g_idx).mean() * 100.0)
        r1_c = float((np.argmax(ec @ gf.T, axis=1) == gt_g_idx).mean() * 100.0)
        return {
            model_name: {
                "n": len(imgs_orig),
                "orig_pos_sim": round(float(sim0.mean()), 5),
                "erased_pos_sim": round(float(sime.mean()), 5),
                "delta_pos_sim_erased": round(float((sime - sim0).mean()), 5),
                "abs_delta_pos_sim_erased": round(float(np.abs(sime - sim0).mean()), 5),
                "delta_pos_sim_random_ctrl": round(float((simc - sim0).mean()), 5),
                "abs_delta_pos_sim_random_ctrl": round(float(np.abs(simc - sim0).mean()), 5),
                "orig_r1": round(r1_0, 2),
                "erased_r1": round(r1_e, 2),
                "delta_r1_erased_pp": round(r1_e - r1_0, 2),
                "random_ctrl_r1": round(r1_c, 2),
                "delta_r1_random_ctrl_pp": round(r1_c - r1_0, 2),
            }
        }

    def _enc4(ims):
        ds = RP2KV4Dataset(Path("."), recs_dummy, override_images=ims)
        return _extract_2gpu_v4([model], [dev], ds, 32, num_workers=0)

    f0, fe, fc = _enc4(imgs_orig), _enc4(imgs_erased), _enc4(imgs_ctrl)
    out = {}
    for br in ("z_series", "z_vol"):
        gf = full_g_emb[br].astype(np.float32)
        s0 = (f0[br].astype(np.float32) * gf[gt_g_idx]).sum(1)
        se = (fe[br].astype(np.float32) * gf[gt_g_idx]).sum(1)
        sc = (fc[br].astype(np.float32) * gf[gt_g_idx]).sum(1)
        r0 = float((np.argmax(f0[br].astype(np.float32) @ gf.T, axis=1) == gt_g_idx).mean() * 100.0)
        re_ = float((np.argmax(fe[br].astype(np.float32) @ gf.T, axis=1) == gt_g_idx).mean() * 100.0)
        rc = float((np.argmax(fc[br].astype(np.float32) @ gf.T, axis=1) == gt_g_idx).mean() * 100.0)
        out[f"stage2_{br}"] = {
            "n": len(imgs_orig),
            "orig_pos_sim": round(float(s0.mean()), 5),
            "erased_pos_sim": round(float(se.mean()), 5),
            "delta_pos_sim_erased": round(float((se - s0).mean()), 5),
            "abs_delta_pos_sim_erased": round(float(np.abs(se - s0).mean()), 5),
            "delta_pos_sim_random_ctrl": round(float((sc - s0).mean()), 5),
            "abs_delta_pos_sim_random_ctrl": round(float(np.abs(sc - s0).mean()), 5),
            "orig_r1": round(r0, 2),
            "erased_r1": round(re_, 2),
            "delta_r1_erased_pp": round(re_ - r0, 2),
            "random_ctrl_r1": round(rc, 2),
            "delta_r1_random_ctrl_pp": round(rc - r0, 2),
        }

    # z_detail positive MaxSim
    gd_gt = full_g_emb["z_detail"][gt_g_idx]
    gm_gt = full_g_emb["det_mask"][gt_g_idx]
    sd0 = _maxsim_pair(f0["z_detail"], gd_gt, f0["det_mask"], gm_gt)
    sde = _maxsim_pair(fe["z_detail"], gd_gt, fe["det_mask"], gm_gt)
    sdc = _maxsim_pair(fc["z_detail"], gd_gt, fc["det_mask"], gm_gt)
    out["stage2_z_detail"] = {
        "n": len(imgs_orig),
        "orig_pos_sim": round(float(sd0.mean()), 5),
        "erased_pos_sim": round(float(sde.mean()), 5),
        "delta_pos_sim_erased": round(float((sde - sd0).mean()), 5),
        "abs_delta_pos_sim_erased": round(float(np.abs(sde - sd0).mean()), 5),
        "delta_pos_sim_random_ctrl": round(float((sdc - sd0).mean()), 5),
        "abs_delta_pos_sim_random_ctrl": round(float(np.abs(sdc - sd0).mean()), 5),
    }

    # Gated R@1
    if s2_cfg is not None:
        r_vals = {}
        for tag, fq in (("orig", f0), ("erased", fe), ("ctrl", fc)):
            ti, ss_k, sv_k, sd_k = compute_topk_rerank_scores(fq["z_series"], full_g_emb["z_series"], fq, full_g_emb, dev, top_k=50, chunk=64)
            fin, _ = apply_gate(ss_k, sv_k, sd_k, s2_cfg["w1"], s2_cfg["w2"], s2_cfg["tau"], s2_cfg["beta"], s2_cfg["gamma"])
            pred = ti[np.arange(len(gt_g_idx)), np.argmax(fin, axis=1)]
            r_vals[tag] = float((pred == gt_g_idx).mean() * 100.0)
        out["stage2_gated_default"] = {
            "n": len(imgs_orig),
            "orig_r1": round(r_vals["orig"], 2),
            "erased_r1": round(r_vals["erased"], 2),
            "delta_r1_erased_pp": round(r_vals["erased"] - r_vals["orig"], 2),
            "random_ctrl_r1": round(r_vals["ctrl"], 2),
            "delta_r1_random_ctrl_pp": round(r_vals["ctrl"] - r_vals["orig"], 2),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--splits-json", type=Path, default=Path("/datadrive/haoyu/VolDec/data/public_twin/rp2k_splits.json"))
    ap.add_argument("--dinov3-dir", type=Path, default=Path("/datadrive/haoyu/VolDec/models/dinov3-vitl16-pretrain"))
    ap.add_argument("--siglip-dir", type=Path, default=Path("/datadrive/haoyu/VolDec/models/siglip2-large-patch16-384"))
    ap.add_argument("--cat2real-dir", type=Path, default=Path("/datadrive/haoyu/VolDec/models/Cat2Real-DINOv3-384"))
    ap.add_argument("--stage1-ckpt", type=Path, default=Path("/datadrive/haoyu/VolDec/results/omnisku120k/checkpoints/stage1_best.pt"))
    ap.add_argument("--stage2-ckpt", type=Path, default=Path("/datadrive/haoyu/VolDec/results/omnisku120k/checkpoints/stage2_best.pt"))
    ap.add_argument("--out-json", type=Path, default=Path("/datadrive/haoyu/VolDec/results/public_twin/rp2k_eval_results.json"))
    ap.add_argument("--bs-single", type=int, default=64)
    ap.add_argument("--bs-v4", type=int, default=32)
    args = ap.parse_args()

    t_all = time.time()
    devices = [torch.device(f"cuda:{i}") for i in range(min(2, torch.cuda.device_count()))]
    dev0 = devices[0]
    print(f"[RP2K Eval] devices={devices}, bs_single={args.bs_single}, bs_v4={args.bs_v4}", flush=True)

    bench = json.loads(args.splits_json.read_text(encoding="utf-8"))
    sku_meta = bench["sku_meta"]
    gallery = bench["gallery"]
    queries = bench["queries"]
    splits = bench["splits"]

    g_ids = [g["sku_id"] for g in gallery]
    g_sku_to_row = {s: i for i, s in enumerate(g_ids)}
    all_q_ids = [q["sku_id"] for q in queries]

    # Define 7 eval views: (view_name, query_indices, gallery_skus)
    eval_views = [
        ("overall_full_gal", splits["overall"]["query_indices"], splits["overall"]["gallery_skus"]),
        ("twin_only_full_gal", splits["twin_only"]["query_indices"], splits["overall"]["gallery_skus"]),
        ("twin_only_split_gal", splits["twin_only"]["query_indices"], splits["twin_only"]["gallery_skus"]),
        ("unseen_twin_full_gal", splits["unseen_twin"]["query_indices"], splits["overall"]["gallery_skus"]),
        ("unseen_twin_split_gal", splits["unseen_twin"]["query_indices"], splits["unseen_twin"]["gallery_skus"]),
        ("one_shot_coldstart", splits["one_shot_coldstart"]["query_indices"], splits["one_shot_coldstart"]["gallery_skus"]),
        ("severe_degradation", splits["severe_degradation"]["query_indices"], splits["severe_degradation"]["gallery_skus"]),
    ]

    dev_qi = np.array(splits["dev_calib"]["query_indices"], dtype=np.int64)
    dev_g_skus = splits["dev_calib"]["gallery_skus"]
    dev_g_rows = np.array([g_sku_to_row[s] for s in dev_g_skus], dtype=np.int64)
    dev_q_ids = [all_q_ids[i] for i in dev_qi]
    dev_sku_map = {s: i for i, s in enumerate(dev_g_skus)}
    dev_q_sku_arr = np.array([dev_sku_map[s] for s in dev_q_ids], dtype=np.int32)
    dev_g_sku_arr = np.arange(len(dev_g_skus), dtype=np.int32)

    # Fixed 200 unseen_twin Volume queries for ±20% anisotropic stretch stress
    rng = random.Random(42)
    unseen_vol_qi = [qi for qi in splits["unseen_twin"]["query_indices"] if sku_meta[queries[qi]["sku_id"]]["cluster_type"] == "Volume-Confused"]
    rng.shuffle(unseen_vol_qi)
    stretch_qi = unseen_vol_qi[:200]
    stretch_recs = [queries[qi] for qi in stretch_qi]
    stretch_gt_g_idx = np.array([g_sku_to_row[queries[qi]["sku_id"]] for qi in stretch_qi], dtype=np.int64)

    results: dict = {
        "meta": {
            "benchmark_meta": bench["meta"],
            "n_stretch_queries": len(stretch_qi),
            "tight_white_used": False,
        },
        "models": {},
        "significance": {},
        "defense1_ocr_and_efficiency": {},
        "defense2_stretch_stress": {},
        "defense2_ocr_erasure_causal": {},
    }
    hits_store: dict[str, dict[str, np.ndarray]] = {vn: {} for vn, _, _ in eval_views}

    def _eval_single_model_all_views(model_key: str, q_all: np.ndarray, g_all: np.ndarray):
        results["models"][model_key] = {}
        # Precompute intra-cluster hits once for all queries against full gallery
        intra_all = compute_intra_cluster_hits(q_all, g_all, all_q_ids, g_ids, sku_meta)
        for vn, qi_list, g_skus in eval_views:
            qi = np.array(qi_list, dtype=np.int64)
            gr = np.array([g_sku_to_row[s] for s in g_skus], dtype=np.int64)
            qv = q_all[qi]
            gv = g_all[gr]
            qids_v = [all_q_ids[i] for i in qi_list]
            ti, _ = compute_topk_single(qv, gv, dev0, top_k=50)
            m, h1 = summarize_ranking(ti, qids_v, g_skus, sku_meta, intra_hits=intra_all[qi])
            results["models"][model_key][vn] = m
            hits_store[vn][model_key] = h1
        ov = results["models"][model_key]["overall_full_gal"]["overall"]
        un = results["models"][model_key]["unseen_twin_full_gal"]
        print(
            f"  [{model_key}] Overall R@1={ov['R@1']:.2f}% R@5={ov['R@5']:.2f}% mAP={ov['mAP@50']:.2f}% | "
            f"UnseenTwin(full) R@1={un['overall']['R@1']:.2f}% Vol={un['volume']['R@1']:.2f}% Flv={un['flavor']['R@1']:.2f}% "
            f"Intra={un['overall'].get('intra_cluster_R@1', 0):.2f}% TSR={un['overall']['TSR']:.2f}%",
            flush=True,
        )

    def _run_stretch_single(model_key: str, models: list, mode: str, mean, std, fwd_fn, g_all: np.ndarray):
        gf = g_all.astype(np.float32)
        sims, r1s = [], []
        for f in (-0.20, 0.0, 0.20):
            ds = RP2KSingleVecDataset(args.data_dir, stretch_recs, mode=mode, mean=mean, std=std, stretch=f)
            qe = _extract_2gpu_single(models, devices, ds, args.bs_single, fwd_fn, num_workers=4).astype(np.float32)
            sims.append(float((qe * gf[stretch_gt_g_idx]).sum(1).mean()))
            r1s.append(float((np.argmax(qe @ gf.T, axis=1) == stretch_gt_g_idx).mean() * 100.0))
        results["defense2_stretch_stress"][model_key] = {
            "stretch_m20_0_p20_sim": [round(v, 5) for v in sims],
            "stretch_m20_0_p20_r1": [round(v, 2) for v in r1s],
            "max_abs_delta_sim": round(max(abs(sims[0] - sims[1]), abs(sims[2] - sims[1])), 5),
        }

    # --- 1. Vanilla DINOv3-L/16-384 (LB-128, STRICT CLS) ---
    print("\n=== [1/5] Vanilla DINOv3-L/16-384 (LB-128, strict CLS) ===", flush=True)
    t0 = time.time()
    dino_models = [load_vanilla_dinov3_strict_cls(args.dinov3_dir, d) for d in devices]
    g_dino = _extract_2gpu_single(dino_models, devices, RP2KSingleVecDataset(args.data_dir, gallery, "lb128", IMAGENET_MEAN, IMAGENET_STD), args.bs_single, fwd_dinov3_cls)
    q_dino = _extract_2gpu_single(dino_models, devices, RP2KSingleVecDataset(args.data_dir, queries, "lb128", IMAGENET_MEAN, IMAGENET_STD), args.bs_single, fwd_dinov3_cls)
    _eval_single_model_all_views("dinov3_l16_384_lb128_cls", q_dino, g_dino)
    print(f"  done in {time.time() - t0:.1f}s", flush=True)
    del dino_models, g_dino, q_dino
    torch.cuda.empty_cache()

    # --- 2. Vanilla SigLIP 2-Large-384 (LB-128) ---
    print("\n=== [2/5] Vanilla SigLIP 2-Large-384 (LB-128) ===", flush=True)
    t0 = time.time()
    sig_models = [SiglipVisionModel.from_pretrained(str(args.siglip_dir), local_files_only=True, attn_implementation="sdpa").to(d).eval() for d in devices]
    g_sig = _extract_2gpu_single(sig_models, devices, RP2KSingleVecDataset(args.data_dir, gallery, "lb128", SIGLIP_MEAN, SIGLIP_STD), args.bs_single, fwd_siglip)
    q_sig = _extract_2gpu_single(sig_models, devices, RP2KSingleVecDataset(args.data_dir, queries, "lb128", SIGLIP_MEAN, SIGLIP_STD), args.bs_single, fwd_siglip)
    _eval_single_model_all_views("siglip2_l384_lb128", q_sig, g_sig)
    print(f"  done in {time.time() - t0:.1f}s", flush=True)
    del sig_models, g_sig, q_sig
    torch.cuda.empty_cache()

    # --- 3. Cat2Real-DINOv3-384 (Resize & LB-W255) ---
    print("\n=== [3/5] Cat2Real-DINOv3-384 (Resize & LB-W255) ===", flush=True)
    c2r_models = [AutoModel.from_pretrained(str(args.cat2real_dir), local_files_only=True).to(d).eval() for d in devices]
    c2r_lb_g_saved = None
    for mode, mkey in (("resize", "cat2real_dinov3_resize"), ("lb_w255", "cat2real_dinov3_lb_w255")):
        t0 = time.time()
        g_c2r = _extract_2gpu_single(c2r_models, devices, RP2KSingleVecDataset(args.data_dir, gallery, mode, IMAGENET_MEAN, IMAGENET_STD), args.bs_single, fwd_cat2real_cls)
        q_c2r = _extract_2gpu_single(c2r_models, devices, RP2KSingleVecDataset(args.data_dir, queries, mode, IMAGENET_MEAN, IMAGENET_STD), args.bs_single, fwd_cat2real_cls)
        _eval_single_model_all_views(mkey, q_c2r, g_c2r)
        _run_stretch_single(mkey, c2r_models, mode, IMAGENET_MEAN, IMAGENET_STD, fwd_cat2real_cls, g_c2r)
        if mode == "lb_w255":
            c2r_lb_g_saved = g_c2r
        del q_c2r
        if mode != "lb_w255":
            del g_c2r
        print(f"  [{mkey}] done in {time.time() - t0:.1f}s", flush=True)
    c2r_model_for_erasure = c2r_models[0]
    for m in c2r_models[1:]:
        del m
    torch.cuda.empty_cache()

    # --- 4. OmniSKU Stage 1 Best (LB-128) ---
    print("\n=== [4/5] OmniSKU-120K Stage 1 Best (LB-128) ===", flush=True)
    t0 = time.time()
    ck1 = torch.load(str(args.stage1_ckpt), map_location="cpu", weights_only=False)
    s1_models = []
    for d in devices:
        m = SiglipVisionModel.from_pretrained(str(args.siglip_dir), local_files_only=True, attn_implementation="sdpa")
        m.load_state_dict(ck1["unfrozen_backbone"], strict=False)
        s1_models.append(m.to(d).eval())
    s1_g = _extract_2gpu_single(s1_models, devices, RP2KSingleVecDataset(args.data_dir, gallery, "lb128", SIGLIP_MEAN, SIGLIP_STD), args.bs_single, fwd_siglip)
    s1_q = _extract_2gpu_single(s1_models, devices, RP2KSingleVecDataset(args.data_dir, queries, "lb128", SIGLIP_MEAN, SIGLIP_STD), args.bs_single, fwd_siglip)
    _eval_single_model_all_views("omnisku_stage1_lb128", s1_q, s1_g)
    _run_stretch_single("omnisku_stage1_lb128", s1_models, "lb128", SIGLIP_MEAN, SIGLIP_STD, fwd_siglip, s1_g)
    s1_model_for_erasure = s1_models[0]
    for m in s1_models[1:]:
        del m
    del ck1
    torch.cuda.empty_cache()
    print(f"  done in {time.time() - t0:.1f}s", flush=True)

    # --- 5. OmniSKU Stage 2 VolDec-V4 CF-Lite + Hybrid (Stage 1 + Stage 2) ---
    print("\n=== [5/5] OmniSKU-120K Stage 2 VolDec-V4 + Hybrid (S1+S2) ===", flush=True)
    t0 = time.time()
    s2_models = [load_stage2_encoder(str(args.siglip_dir), args.stage1_ckpt, args.stage2_ckpt, d)[0] for d in devices]
    s2_g = _extract_2gpu_v4(s2_models, devices, RP2KV4Dataset(args.data_dir, gallery), args.bs_v4)
    s2_q = _extract_2gpu_v4(s2_models, devices, RP2KV4Dataset(args.data_dir, queries), args.bs_v4)
    print(f"  Stage 2 encoding done in {time.time() - t0:.1f}s", flush=True)

    # Single-branch evaluations
    _eval_single_model_all_views("stage2_z_series", s2_q["z_series"], s2_g["z_series"])
    _eval_single_model_all_views("stage2_z_vol", s2_q["z_vol"], s2_g["z_vol"])

    # Stretch stress for Stage 2 z_series & z_vol
    s2_gf_s = s2_g["z_series"].astype(np.float32)
    s2_gf_v = s2_g["z_vol"].astype(np.float32)
    sims_ser, r1_ser, sims_vol, r1_vol = [], [], [], []
    for f in (-0.20, 0.0, 0.20):
        fq = _extract_2gpu_v4(s2_models, devices, RP2KV4Dataset(args.data_dir, stretch_recs, stretch=f), args.bs_v4, num_workers=4)
        qs = fq["z_series"].astype(np.float32)
        qv = fq["z_vol"].astype(np.float32)
        sims_ser.append(float((qs * s2_gf_s[stretch_gt_g_idx]).sum(1).mean()))
        r1_ser.append(float((np.argmax(qs @ s2_gf_s.T, axis=1) == stretch_gt_g_idx).mean() * 100.0))
        sims_vol.append(float((qv * s2_gf_v[stretch_gt_g_idx]).sum(1).mean()))
        r1_vol.append(float((np.argmax(qv @ s2_gf_v.T, axis=1) == stretch_gt_g_idx).mean() * 100.0))
    results["defense2_stretch_stress"]["stage2_z_series"] = {
        "stretch_m20_0_p20_sim": [round(v, 5) for v in sims_ser],
        "stretch_m20_0_p20_r1": [round(v, 2) for v in r1_ser],
        "max_abs_delta_sim": round(max(abs(sims_ser[0] - sims_ser[1]), abs(sims_ser[2] - sims_ser[1])), 5),
    }
    results["defense2_stretch_stress"]["stage2_z_vol"] = {
        "stretch_m20_0_p20_sim": [round(v, 5) for v in sims_vol],
        "stretch_m20_0_p20_r1": [round(v, 2) for v in r1_vol],
        "max_abs_delta_sim": round(max(abs(sims_vol[0] - sims_vol[1]), abs(sims_vol[2] - sims_vol[1])), 5),
    }
    ref_delta = max(1e-6, results["defense2_stretch_stress"]["cat2real_dinov3_resize"]["max_abs_delta_sim"])
    for mk, mv in results["defense2_stretch_stress"].items():
        mv["sensitivity_ratio_vs_cat2real_resize"] = round(mv["max_abs_delta_sim"] / ref_delta, 2)

    s2_model_for_erasure = s2_models[0]
    for m in s2_models[1:]:
        del m
    torch.cuda.empty_cache()

    # Tune gates STRICTLY on dev_calib split (zero test leakage!)
    def _sl_v4(d: dict, rows: np.ndarray) -> dict:
        return {k: v[rows] for k, v in d.items()}

    s2_default_cfg = {"w1": 0.40, "w2": 0.60, "tau": 0.06, "beta": 0.06, "gamma": 1.00}
    hyb_default_cfg = {"w1": 0.25, "w2": 0.75, "tau": 0.03, "beta": 0.06, "gamma": 0.30}

    ti_d2, ss_d2, sv_d2, sd_d2 = compute_topk_rerank_scores(
        s2_q["z_series"][dev_qi], s2_g["z_series"][dev_g_rows], _sl_v4(s2_q, dev_qi), _sl_v4(s2_g, dev_g_rows), dev0, top_k=50
    )
    s2_dev_cfg = tune_gate_on_dev(ti_d2, ss_d2, sv_d2, sd_d2, dev_q_sku_arr, dev_g_sku_arr, fixed_gamma=1.00)

    ti_dh, ss_dh, sv_dh, sd_dh = compute_topk_rerank_scores(
        s1_q[dev_qi], s1_g[dev_g_rows], _sl_v4(s2_q, dev_qi), _sl_v4(s2_g, dev_g_rows), dev0, top_k=50
    )
    hyb_dev_cfg = tune_gate_on_dev(ti_dh, ss_dh, sv_dh, sd_dh, dev_q_sku_arr, dev_g_sku_arr, fixed_gamma=None)

    results["meta"]["gate_configs"] = {
        "stage2_default": s2_default_cfg,
        "stage2_devcalib": s2_dev_cfg,
        "hybrid_default": hyb_default_cfg,
        "hybrid_devcalib": hyb_dev_cfg,
    }
    print(f"  Gate tuned on dev_calib (n={len(dev_qi)}): stage2={s2_dev_cfg}, hybrid={hyb_dev_cfg}", flush=True)

    # Evaluate gated rerankers across all 7 views
    def _eval_gated_all_views(model_key: str, q_coarse: np.ndarray, g_coarse: np.ndarray, cfg: dict):
        results["models"][model_key] = {}
        intra_all = compute_intra_cluster_hits_gated(q_coarse, g_coarse, s2_q, s2_g, all_q_ids, g_ids, sku_meta, cfg)
        for vn, qi_list, g_skus in eval_views:
            qi = np.array(qi_list, dtype=np.int64)
            gr = np.array([g_sku_to_row[s] for s in g_skus], dtype=np.int64)
            qids_v = [all_q_ids[i] for i in qi_list]
            ti, ss_k, sv_k, sd_k = compute_topk_rerank_scores(
                q_coarse[qi], g_coarse[gr], _sl_v4(s2_q, qi), _sl_v4(s2_g, gr), dev0, top_k=50
            )
            fin_k, eta_m = apply_gate(ss_k, sv_k, sd_k, cfg["w1"], cfg["w2"], cfg["tau"], cfg["beta"], cfg["gamma"])
            order = np.argsort(-fin_k, axis=1)
            ordered_gi = np.take_along_axis(ti, order, axis=1)
            coarse_top1 = ti[:, 0]
            m, h1 = summarize_ranking(ordered_gi, qids_v, g_skus, sku_meta, intra_hits=intra_all[qi], coarse_top1_gi=coarse_top1)
            m["mean_eta"] = round(eta_m, 4)
            results["models"][model_key][vn] = m
            hits_store[vn][model_key] = h1
        ov = results["models"][model_key]["overall_full_gal"]["overall"]
        un = results["models"][model_key]["unseen_twin_full_gal"]
        print(
            f"  [{model_key}] Overall R@1={ov['R@1']:.2f}% R@5={ov['R@5']:.2f}% CFPR={ov.get('CFPR', 0):.2f}% | "
            f"UnseenTwin(full) R@1={un['overall']['R@1']:.2f}% Vol={un['volume']['R@1']:.2f}% Flv={un['flavor']['R@1']:.2f}% "
            f"Intra={un['overall'].get('intra_cluster_R@1', 0):.2f}% TSR={un['overall']['TSR']:.2f}% CFPR={un['overall'].get('CFPR', 0):.2f}%",
            flush=True,
        )

    _eval_gated_all_views("stage2_gated_default", s2_q["z_series"], s2_g["z_series"], s2_default_cfg)
    _eval_gated_all_views("stage2_gated_devcalib", s2_q["z_series"], s2_g["z_series"], s2_dev_cfg)
    _eval_gated_all_views("hybrid_default", s1_q, s1_g, hyb_default_cfg)
    _eval_gated_all_views("hybrid_devcalib", s1_q, s1_g, hyb_dev_cfg)

    # --- Statistical Significance (McNemar + Paired Bootstrap 95% CI) ---
    pairs = [
        ("omnisku_stage1_lb128", "cat2real_dinov3_resize"),
        ("omnisku_stage1_lb128", "cat2real_dinov3_lb_w255"),
        ("hybrid_default", "cat2real_dinov3_lb_w255"),
        ("hybrid_devcalib", "cat2real_dinov3_lb_w255"),
        ("hybrid_default", "omnisku_stage1_lb128"),
        ("hybrid_devcalib", "omnisku_stage1_lb128"),
        ("stage2_gated_default", "stage2_z_series"),
        ("stage2_gated_devcalib", "stage2_z_series"),
    ]
    for vn in ("overall_full_gal", "twin_only_full_gal", "unseen_twin_full_gal", "unseen_twin_split_gal"):
        results["significance"][vn] = {}
        for ma, mb in pairs:
            if ma in hits_store[vn] and mb in hits_store[vn]:
                results["significance"][vn][f"{ma}_vs_{mb}"] = mcnemar_and_bootstrap(hits_store[vn][ma], hits_store[vn][mb])

    # --- Defense 1: RapidOCR Cascade Control & Latency / Memory ---
    d1_out, det_spec_recs = run_defense1_ocr_and_latency(
        args.data_dir, bench, s1_g, s2_g, s1_q[splits["unseen_twin"]["query_indices"][:300]], _sl_v4(s2_q, np.array(splits["unseen_twin"]["query_indices"][:300])), dev0
    )
    results["defense1_ocr_and_efficiency"] = d1_out

    # --- Defense 2: 4px Median-Color OCR Spec-Box Erasure Causal Audit ---
    print(f"\n=== [Defense 2] 4px OCR Spec-Box Erasure Causal Audit (n={len(det_spec_recs)}) ===", flush=True)
    if det_spec_recs:
        rng_c = random.Random(42)
        imgs_orig, imgs_erased, imgs_ctrl, er_gt = [], [], [], []
        for item in det_spec_recs:
            rec = item["rec"]
            with Image.open(args.data_dir / rec["rel_path"]) as raw:
                im = raw.convert("RGB")
            w, h = im.size
            sboxes = item["spec_boxes"]
            cboxes = sample_matched_random_boxes(w, h, sboxes, rng_c)
            imgs_orig.append(im)
            imgs_erased.append(erase_boxes(im, sboxes))
            imgs_ctrl.append(erase_boxes(im, cboxes))
            er_gt.append(g_sku_to_row[rec["sku_id"]])
        er_gt_arr = np.array(er_gt, dtype=np.int64)

        er_res = {}
        er_res.update(_eval_erased_condition("stage2", imgs_orig, imgs_erased, imgs_ctrl, er_gt_arr, s2_g, None, s2_model_for_erasure, dev0, is_v4=True, s2_cfg=s2_default_cfg))
        er_res.update(_eval_erased_condition("omnisku_stage1_lb128", imgs_orig, imgs_erased, imgs_ctrl, er_gt_arr, s1_g, fwd_siglip, s1_model_for_erasure, dev0, mode="lb128", mean=SIGLIP_MEAN, std=SIGLIP_STD))
        er_res.update(_eval_erased_condition("cat2real_dinov3_lb_w255", imgs_orig, imgs_erased, imgs_ctrl, er_gt_arr, c2r_lb_g_saved, fwd_cat2real_cls, c2r_model_for_erasure, dev0, mode="lb_w255", mean=IMAGENET_MEAN, std=IMAGENET_STD))
        results["defense2_ocr_erasure_causal"] = er_res
        for k, v in er_res.items():
            print(f"  [{k}] Δpos_sim(erased)={v.get('delta_pos_sim_erased', 'N/A')} Δpos_sim(rand)={v.get('delta_pos_sim_random_ctrl', 'N/A')} ΔR@1(erased)={v.get('delta_r1_erased_pp', 'N/A')}pp", flush=True)

    results["meta"]["total_elapsed_sec"] = round(time.time() - t_all, 1)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[RP2K Eval] DONE in {results['meta']['total_elapsed_sec']}s -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
