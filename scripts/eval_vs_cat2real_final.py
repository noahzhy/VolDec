"""Apples-to-apples full-56K head-to-head benchmark vs existing Cat2Real-DINOv3-384.

Compares on OmniSKU-120K zero-leakage test splits (both full 56,516 catalog & split catalogs):
  1. Cat2Real-DINOv3-384 (Resize)
  2. Cat2Real-DINOv3-384 (LB-W255)
  3. Zero-Shot SigLIP 2-Large-384 (LB-128)
  4. Stage 1 Best (stage1_best.pt, Ep 3, 1024-d single vector)
  5. Stage 2 VolDec-V4 CF-Lite Standalone (stage2_best.pt, Ep 12, dev-tuned gate)
  6. Hybrid: Stage 1 Top-50 Recall + Stage 2 (z_vol + z_detail) Gated Rerank
     (gate strictly tuned on a 5,000-query val_seen dev subset — zero test leakage!)

Also measures:
  - ±20% anisotropic stretch & 0%->12% perspective tilt (600 unseen Volume queries)
  - Single-GPU L20 BF16 inference latency (BS=1 & BS=32) and peak VRAM
"""

from __future__ import annotations

import argparse
import concurrent.futures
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
from transformers import AutoModel, SiglipVisionModel

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_omnisku120k_suite import (  # noqa: E402
    eval_single_vec_gpu,
    extract_single_vec_2gpu,
    extract_v4_2gpu,
    load_stage2_encoder,
    precompute_topk_candidates,
    score_topk_matrix,
)
from voldec.data.omnisku_index import (  # noqa: E402
    GRAY_FILL,
    TarShardReader,
    crop_content_box,
    load_omnisku_index,
)
from voldec.data.transforms import (  # noqa: E402
    apply_anisotropic_stretch,
    apply_perspective_tilt,
    letterbox_with_meta,
    tight_crop_catalog,
)


class Cat2RealDataset(Dataset):
    """DINOv3 Cat2Real preprocessing: Resize or LB-W255 + ImageNet norm."""

    def __init__(
        self,
        data_dir: Path,
        records: list[dict],
        mode: str = "resize",
        size: int = 384,
        stretch: float = 0.0,
        tilt: float = 0.0,
    ):
        assert mode in ("resize", "lb_w255")
        self.reader = TarShardReader(data_dir)
        self.records = records
        self.mode = mode
        self.size = size
        self.stretch = stretch
        self.tilt = tilt
        self.norm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        im_384 = self.reader.read_rec(r)
        body, _ = crop_content_box(im_384, r["content_box"])
        if r["is_catalog"]:
            body = tight_crop_catalog(body)
        else:
            if self.stretch != 0.0:
                body = apply_anisotropic_stretch(body, self.stretch)
            if self.tilt > 0.0:
                body = apply_perspective_tilt(body, self.tilt)

        if self.mode == "resize":
            out = body.resize((self.size, self.size), Image.BICUBIC)
        else:
            out, _, _ = letterbox_with_meta(
                body, size=self.size, fill=(255, 255, 255), patch_size=16, tight_white=False
            )
        return self.norm(out)


class SiglipStressDataset(Dataset):
    """SigLIP 2 LB-128 preprocessing with optional stretch/tilt for stress eval."""

    def __init__(self, data_dir: Path, records: list[dict], size: int = 384, stretch: float = 0.0, tilt: float = 0.0):
        self.reader = TarShardReader(data_dir)
        self.records = records
        self.size = size
        self.stretch = stretch
        self.tilt = tilt
        self.norm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        im_384 = self.reader.read_rec(r)
        if r["is_catalog"]:
            body, _ = crop_content_box(im_384, r["content_box"])
            body = tight_crop_catalog(body)
            out, _, _ = letterbox_with_meta(body, size=self.size, fill=GRAY_FILL, patch_size=16, tight_white=False)
            return self.norm(out)
        if self.stretch == 0.0 and self.tilt == 0.0:
            return self.norm(im_384)
        body, _ = crop_content_box(im_384, r["content_box"])
        if self.stretch != 0.0:
            body = apply_anisotropic_stretch(body, self.stretch)
        if self.tilt > 0.0:
            body = apply_perspective_tilt(body, self.tilt)
        out, _, _ = letterbox_with_meta(body, size=self.size, fill=GRAY_FILL, patch_size=16, tight_white=False)
        return self.norm(out)


def _extract_batched_2gpu(models: list, devices: list[torch.device], ds: Dataset, batch_size: int, forward_fn) -> np.ndarray:
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True)

    @torch.inference_mode()
    def _run(model, dev, xb):
        return forward_fn(model, dev, xb)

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


def cat2real_forward(model, dev, xb):
    xb = xb.to(dev, non_blocking=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(pixel_values=xb)
        p = out.pooler_output if out.pooler_output is not None else out.last_hidden_state[:, 0]
        p = F.normalize(p.float(), dim=-1)
    return p.to(torch.float16).cpu().numpy()


def siglip_forward(model, dev, xb):
    xb = xb.to(dev, non_blocking=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        p = F.normalize(model(pixel_values=xb).pooler_output.float(), dim=-1)
    return p.to(torch.float16).cpu().numpy()


def _eval_all_6_single(q_un, q_co, sup, q_os, g_full, g_full_ids, id_to_row, unseen_cat_ids, cold_cat_ids, os_cat_ids, unseen_q_ids, cold_q_ids, os_q_ids, os_sup_ids, sku_meta, dev0):
    un_rows = [id_to_row[s] for s in unseen_cat_ids]
    co_rows = [id_to_row[s] for s in cold_cat_ids]
    os_rows = [id_to_row[s] for s in os_cat_ids]
    g_1s_full = np.concatenate([g_full, sup], 0)
    g_1s_full_ids = g_full_ids + os_sup_ids
    g_1s_split = np.concatenate([g_full[os_rows], sup], 0)
    g_1s_split_ids = os_cat_ids + os_sup_ids
    return {
        "test_unseen_full_gal": eval_single_vec_gpu(q_un, g_full, unseen_q_ids, g_full_ids, sku_meta, dev0),
        "test_unseen_split_gal": eval_single_vec_gpu(q_un, g_full[un_rows], unseen_q_ids, unseen_cat_ids, sku_meta, dev0),
        "test_coldstart_full_gal": eval_single_vec_gpu(q_co, g_full, cold_q_ids, g_full_ids, sku_meta, dev0),
        "test_coldstart_split_gal": eval_single_vec_gpu(q_co, g_full[co_rows], cold_q_ids, cold_cat_ids, sku_meta, dev0),
        "test_1shot_full_gal": eval_single_vec_gpu(q_os, g_1s_full, os_q_ids, g_1s_full_ids, sku_meta, dev0),
        "test_1shot_split_gal": eval_single_vec_gpu(q_os, g_1s_split, os_q_ids, g_1s_split_ids, sku_meta, dev0),
    }


@torch.inference_mode()
def precompute_hybrid_topk(q_s1: np.ndarray, g_s1: np.ndarray, q_s2: dict, g_s2: dict, dev: torch.device, top_k: int = 50, chunk: int = 256):
    """Shortlist Top-K using Stage 1 (1024-d) and compute Stage 2 z_vol / z_detail scores ONLY on those K candidates."""
    gs = torch.from_numpy(g_s1).to(dev, dtype=torch.float16)
    gv = torch.from_numpy(g_s2["z_vol"]).to(dev, dtype=torch.float16)
    gd = torch.from_numpy(g_s2["z_detail"]).to(dev, dtype=torch.float16)
    gm = torch.from_numpy(g_s2["det_mask"]).to(dev, dtype=torch.float16)
    k = min(top_k, gs.size(0))

    ti_l, ss_l, sv_l, sd_l = [], [], [], []
    for i in range(0, len(q_s1), chunk):
        qs = torch.from_numpy(q_s1[i : i + chunk]).to(dev, dtype=torch.float16)
        qv = torch.from_numpy(q_s2["z_vol"][i : i + chunk]).to(dev, dtype=torch.float16)
        qd = torch.from_numpy(q_s2["z_detail"][i : i + chunk]).to(dev, dtype=torch.float16)
        qm = torch.from_numpy(q_s2["det_mask"][i : i + chunk]).to(dev, dtype=torch.float16)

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


def apply_hybrid_gate(ss_k, sv_k, sd_k, w1, w2, tau, beta, gamma):
    ds = ss_k[:, 0] - (ss_k[:, 1] if ss_k.shape[1] > 1 else ss_k[:, 0])
    eta = 1.0 / (1.0 + np.exp(-np.clip((tau - ds) / max(beta, 1e-4), -20.0, 20.0)))
    blend = gamma * eta[:, None]
    return (1.0 - blend) * ss_k + blend * (w1 * sv_k + w2 * sd_k), float(eta.mean())


def tune_hybrid_gate_on_dev(top_idx, ss_k, sv_k, sd_k, q_ids, g_ids, sku_meta):
    sku_map = {s: i for i, s in enumerate(sorted(set(g_ids) | set(q_ids)))}
    g_arr = np.array([sku_map[s] for s in g_ids], dtype=np.int32)
    q_arr = np.array([sku_map[s] for s in q_ids], dtype=np.int32)
    best_acc = -1.0
    best_cfg = {"w1": 0.4, "w2": 0.6, "tau": 0.06, "beta": 0.06, "gamma": 0.5, "top_k": int(ss_k.shape[1])}
    for w1 in (0.15, 0.25, 0.40, 0.55, 0.70):
        w2 = round(1.0 - w1, 2)
        for tau in (0.03, 0.06, 0.10, 0.16, 0.24):
            for beta in (0.03, 0.06):
                for gamma in (0.15, 0.30, 0.50, 0.75, 1.00):
                    fin, _ = apply_hybrid_gate(ss_k, sv_k, sd_k, w1, w2, tau, beta, gamma)
                    top1_gi = top_idx[np.arange(len(q_ids)), np.argmax(fin, axis=1)]
                    acc = float(np.mean(g_arr[top1_gi] == q_arr))
                    if acc > best_acc:
                        best_acc = acc
                        best_cfg = {
                            "w1": w1, "w2": w2, "tau": tau, "beta": beta, "gamma": gamma,
                            "top_k": int(ss_k.shape[1]), "dev_r1": round(acc * 100.0, 2),
                        }
    return best_cfg


def bench_single_gpu_latency(fn, x_bs1, x_bs32, dev: torch.device) -> dict:
    torch.cuda.reset_peak_memory_stats(dev)
    with torch.inference_mode():
        for _ in range(10):
            fn(x_bs1)
        torch.cuda.synchronize(dev)
        ts = []
        for _ in range(50):
            t0 = time.perf_counter()
            fn(x_bs1)
            torch.cuda.synchronize(dev)
            ts.append((time.perf_counter() - t0) * 1000.0)
        bs1_ms = float(np.median(ts))

        for _ in range(5):
            fn(x_bs32)
        torch.cuda.synchronize(dev)
        ts32 = []
        for _ in range(20):
            t0 = time.perf_counter()
            fn(x_bs32)
            torch.cuda.synchronize(dev)
            ts32.append((time.perf_counter() - t0) * 1000.0)
        bs32_b = float(np.median(ts32))
    vram_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
    return {
        "bs1_ms_per_img": round(bs1_ms, 2),
        "bs32_ms_per_batch": round(bs32_b, 2),
        "bs32_ms_per_img": round(bs32_b / 32.0, 2),
        "bs32_img_per_sec": round(32000.0 / bs32_b, 1),
        "peak_vram_gb_bs32": round(vram_gb, 2),
    }


def _short(m: dict) -> str:
    return (
        f"Ov={m['overall']['R@1']:.2f}% Vol={m['volume']['R@1']:.2f}% "
        f"(AR={m['type_ar']['R@1']:.2f}% SC={m['type_scale']['R@1']:.2f}% MT={m['type_microtext']['R@1']:.2f}%) "
        f"Flv={m['flavor']['R@1']:.2f}% TSR={m['overall']['TSR']:.2f}%"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path("/datadrive/haoyu/VolDec/data/omnisku120k"))
    ap.add_argument("--cat2real-dir", type=Path, default=Path("/datadrive/haoyu/VolDec/models/Cat2Real-DINOv3-384"))
    ap.add_argument("--siglip-dir", default="/datadrive/haoyu/VolDec/models/siglip2-large-patch16-384")
    ap.add_argument("--stage1-ckpt", type=Path, default=Path("/datadrive/haoyu/VolDec/results/omnisku120k/checkpoints/stage1_best.pt"))
    ap.add_argument("--stage2-ckpt", type=Path, default=Path("/datadrive/haoyu/VolDec/results/omnisku120k/checkpoints/stage2_best.pt"))
    ap.add_argument("--eval-suite-json", type=Path, default=Path("/datadrive/haoyu/VolDec/results/omnisku120k/metrics/omnisku120k_eval_suite.json"))
    ap.add_argument("--out-json", type=Path, default=Path("/datadrive/haoyu/VolDec/results/omnisku120k/metrics/vs_cat2real_final.json"))
    args = ap.parse_args()

    t_all = time.time()
    devices = [torch.device(f"cuda:{i}") for i in range(min(2, torch.cuda.device_count()))]
    dev0 = devices[0]
    print(f"[vs-Cat2Real] devices={devices}", flush=True)

    idx = load_omnisku_index(args.data_dir)
    sku_meta = idx.build_sku_meta_map()
    all_cat_map = idx.get_all_catalog_map()
    s1_cat_map = idx.get_stage1_catalog_map()

    # Hard zero-leakage assertion
    assert idx.sorted_train_set.isdisjoint(idx.test_unseen_skus | idx.test_coldstart_skus)

    full_cat_recs = [all_cat_map[s] for s in sorted(all_cat_map.keys())]
    full_cat_ids = [r["sku_id"] for r in full_cat_recs]
    id_to_row = {s: i for i, s in enumerate(full_cat_ids)}

    seen_cat_ids = sorted(s1_cat_map.keys())
    unseen_cat_ids = sorted(idx.test_unseen_skus)
    cold_cat_ids = sorted(idx.test_coldstart_skus)
    os_cat_ids = sorted(idx.test_1shot.keys())

    unseen_recs = list(idx.splits["test_unseen_clusters"])
    cold_recs = list(idx.splits["test_coldstart"])
    val_seen_recs = list(idx.splits["val_seen"])
    val_dev_recs = random.Random(42).sample(val_seen_recs, min(5000, len(val_seen_recs)))

    cs_by_key = {r["sample_key"]: r for r in cold_recs}
    cold_key_to_i = {r["sample_key"]: i for i, r in enumerate(cold_recs)}
    os_sup_idx = [cold_key_to_i[idx.test_1shot[s]["support"]["sample_key"]] for s in os_cat_ids]
    os_qry_idx = [cold_key_to_i[idx.test_1shot[s]["query"]["sample_key"]] for s in os_cat_ids]
    os_sup_ids = [cold_recs[i]["sku_id"] for i in os_sup_idx]
    os_qry_ids = [cold_recs[i]["sku_id"] for i in os_qry_idx]
    unseen_q_ids = [r["sku_id"] for r in unseen_recs]
    cold_q_ids = [r["sku_id"] for r in cold_recs]
    val_dev_q_ids = [r["sku_id"] for r in val_dev_recs]

    # Exact 600 unseen Volume queries for geometry stress
    unseen_cat_set = set(unseen_cat_ids)
    q_vol_stress = [r for r in unseen_recs if r["cluster_type"] == "Volume-Confused" and r["sku_id"] in unseen_cat_set][:600]
    stress_cat_rows = [id_to_row[s] for s in unseen_cat_ids]
    stress_s2i = {s: i for i, s in enumerate(unseen_cat_ids)}
    stress_gt = np.array([stress_s2i[r["sku_id"]] for r in q_vol_stress], dtype=np.int64)

    all_out: dict = {
        "meta": {
            "n_full_catalog": len(full_cat_ids),
            "n_unseen_queries": len(unseen_recs),
            "n_unseen_catalog": len(unseen_cat_ids),
            "n_coldstart_queries": len(cold_recs),
            "n_coldstart_catalog": len(cold_cat_ids),
            "n_1shot_queries": len(os_qry_idx),
            "n_val_dev_queries": len(val_dev_recs),
            "n_stress_queries": len(q_vol_stress),
            "zero_train_test_overlap": True,
        },
        "models": {},
        "geometry_stress": {},
        "latency_single_gpu": {},
    }

    # --- 1. Cat2Real-DINOv3-384 (Resize & LB-W255) ---
    print("\n=== [1/4] Encoding Cat2Real-DINOv3-384 (Resize & LB-W255) ===", flush=True)
    c2r_models = [AutoModel.from_pretrained(str(args.cat2real_dir), local_files_only=True).to(d).eval() for d in devices]
    for mode in ("resize", "lb_w255"):
        t0 = time.time()
        g_full = _extract_batched_2gpu(c2r_models, devices, Cat2RealDataset(args.data_dir, full_cat_recs, mode=mode), 128, cat2real_forward)
        q_un = _extract_batched_2gpu(c2r_models, devices, Cat2RealDataset(args.data_dir, unseen_recs, mode=mode), 128, cat2real_forward)
        q_co = _extract_batched_2gpu(c2r_models, devices, Cat2RealDataset(args.data_dir, cold_recs, mode=mode), 128, cat2real_forward)
        key = f"cat2real_{mode}"
        all_out["models"][key] = _eval_all_6_single(
            q_un, q_co, q_co[os_sup_idx], q_co[os_qry_idx],
            g_full, full_cat_ids, id_to_row, unseen_cat_ids, cold_cat_ids, os_cat_ids,
            unseen_q_ids, cold_q_ids, os_qry_ids, os_sup_ids, sku_meta, dev0,
        )
        print(f"  [{key}] ({time.time()-t0:.1f}s) unseen_56k: {_short(all_out['models'][key]['test_unseen_full_gal'])}", flush=True)
        print(f"  [{key}] cold_56k:   {_short(all_out['models'][key]['test_coldstart_full_gal'])}", flush=True)
        print(f"  [{key}] 1shot_56k:  {_short(all_out['models'][key]['test_1shot_full_gal'])}", flush=True)

        # Geometry stress (stretch ±20% & tilt 12%)
        g_st = g_full[stress_cat_rows].astype(np.float32)
        sims_s, r1s_s = [], []
        for f in (-0.2, 0.0, 0.2):
            qe = _extract_batched_2gpu(c2r_models, devices, Cat2RealDataset(args.data_dir, q_vol_stress, mode=mode, stretch=f), 128, cat2real_forward).astype(np.float32)
            sims_s.append(float((qe * g_st[stress_gt]).sum(1).mean()))
            r1s_s.append(float((np.argmax(qe @ g_st.T, axis=1) == stress_gt).mean() * 100.0))
        qe_t12 = _extract_batched_2gpu(c2r_models, devices, Cat2RealDataset(args.data_dir, q_vol_stress, mode=mode, tilt=0.12), 128, cat2real_forward).astype(np.float32)
        t12_r1 = float((np.argmax(qe_t12 @ g_st.T, axis=1) == stress_gt).mean() * 100.0)
        all_out["geometry_stress"][key] = {
            "stretch_m20_0_p20_sim": [round(v, 5) for v in sims_s],
            "stretch_m20_0_p20_r1": [round(v, 2) for v in r1s_s],
            "stretch_max_abs_delta_sim": round(max(abs(sims_s[0] - sims_s[1]), abs(sims_s[2] - sims_s[1])), 5),
            "tilt_0_r1": round(r1s_s[1], 2),
            "tilt_12_r1": round(t12_r1, 2),
            "tilt_12_drop_pp": round(r1s_s[1] - t12_r1, 2),
        }

    # Latency benchmark for Cat2Real
    x1 = torch.randn(1, 3, 384, 384, device=dev0)
    x32 = torch.randn(32, 3, 384, 384, device=dev0)
    all_out["latency_single_gpu"]["cat2real_dinov3_384"] = bench_single_gpu_latency(
        lambda x: c2r_models[0](pixel_values=x) if False else _amp_fwd(c2r_models[0], x), x1, x32, dev0
    )
    del c2r_models
    torch.cuda.empty_cache()

    # --- 2. Zero-Shot SigLIP 2-Large-384 (encode split_gal + full_gal) ---
    print("\n=== [2/4] Encoding Zero-Shot SigLIP 2-Large-384 ===", flush=True)
    zs_g_full = extract_single_vec_2gpu(args.siglip_dir, None, args.data_dir, full_cat_recs, devices, 128)
    zs_q_un = extract_single_vec_2gpu(args.siglip_dir, None, args.data_dir, unseen_recs, devices, 128)
    zs_q_co = extract_single_vec_2gpu(args.siglip_dir, None, args.data_dir, cold_recs, devices, 128)
    all_out["models"]["zeroshot_siglip2"] = _eval_all_6_single(
        zs_q_un, zs_q_co, zs_q_co[os_sup_idx], zs_q_co[os_qry_idx],
        zs_g_full, full_cat_ids, id_to_row, unseen_cat_ids, cold_cat_ids, os_cat_ids,
        unseen_q_ids, cold_q_ids, os_qry_ids, os_sup_ids, sku_meta, dev0,
    )
    del zs_g_full, zs_q_un, zs_q_co

    # --- 3. Stage 1 Best (stage1_best.pt) ---
    print("\n=== [3/4] Encoding Stage 1 Best (stage1_best.pt) ===", flush=True)
    s1_models = []
    ck1 = torch.load(str(args.stage1_ckpt), map_location="cpu", weights_only=False)
    for d in devices:
        m = SiglipVisionModel.from_pretrained(args.siglip_dir, local_files_only=True, attn_implementation="sdpa")
        m.load_state_dict(ck1["unfrozen_backbone"], strict=False)
        s1_models.append(m.to(d).eval())

    s1_g_full = _extract_batched_2gpu(s1_models, devices, SiglipStressDataset(args.data_dir, full_cat_recs), 128, siglip_forward)
    s1_q_un = _extract_batched_2gpu(s1_models, devices, SiglipStressDataset(args.data_dir, unseen_recs), 128, siglip_forward)
    s1_q_co = _extract_batched_2gpu(s1_models, devices, SiglipStressDataset(args.data_dir, cold_recs), 128, siglip_forward)
    s1_q_dev = _extract_batched_2gpu(s1_models, devices, SiglipStressDataset(args.data_dir, val_dev_recs), 128, siglip_forward)

    all_out["models"]["stage1_best"] = _eval_all_6_single(
        s1_q_un, s1_q_co, s1_q_co[os_sup_idx], s1_q_co[os_qry_idx],
        s1_g_full, full_cat_ids, id_to_row, unseen_cat_ids, cold_cat_ids, os_cat_ids,
        unseen_q_ids, cold_q_ids, os_qry_ids, os_sup_ids, sku_meta, dev0,
    )
    print(f"  [stage1_best] unseen_56k: {_short(all_out['models']['stage1_best']['test_unseen_full_gal'])}", flush=True)
    print(f"  [stage1_best] cold_56k:   {_short(all_out['models']['stage1_best']['test_coldstart_full_gal'])}", flush=True)
    print(f"  [stage1_best] 1shot_56k:  {_short(all_out['models']['stage1_best']['test_1shot_full_gal'])}", flush=True)

    # Geometry stress for Stage 1
    g_st1 = s1_g_full[stress_cat_rows].astype(np.float32)
    sims_s1, r1s_s1 = [], []
    for f in (-0.2, 0.0, 0.2):
        qe = _extract_batched_2gpu(s1_models, devices, SiglipStressDataset(args.data_dir, q_vol_stress, stretch=f), 128, siglip_forward).astype(np.float32)
        sims_s1.append(float((qe * g_st1[stress_gt]).sum(1).mean()))
        r1s_s1.append(float((np.argmax(qe @ g_st1.T, axis=1) == stress_gt).mean() * 100.0))
    qe_t12 = _extract_batched_2gpu(s1_models, devices, SiglipStressDataset(args.data_dir, q_vol_stress, tilt=0.12), 128, siglip_forward).astype(np.float32)
    t12_r1 = float((np.argmax(qe_t12 @ g_st1.T, axis=1) == stress_gt).mean() * 100.0)
    all_out["geometry_stress"]["stage1_best"] = {
        "stretch_m20_0_p20_sim": [round(v, 5) for v in sims_s1],
        "stretch_m20_0_p20_r1": [round(v, 2) for v in r1s_s1],
        "stretch_max_abs_delta_sim": round(max(abs(sims_s1[0] - sims_s1[1]), abs(sims_s1[2] - sims_s1[1])), 5),
        "tilt_0_r1": round(r1s_s1[1], 2),
        "tilt_12_r1": round(t12_r1, 2),
        "tilt_12_drop_pp": round(r1s_s1[1] - t12_r1, 2),
    }
    all_out["latency_single_gpu"]["stage1_siglip2_l384"] = bench_single_gpu_latency(
        lambda x: _amp_fwd(s1_models[0], x), x1, x32, dev0
    )
    del s1_models
    torch.cuda.empty_cache()

    # --- 4. Stage 2 Standalone + Hybrid (Stage 1 Top-50 + Stage 2 z_vol/z_detail) ---
    print("\n=== [4/4] Encoding Stage 2 (Ep 12) & Evaluating Standalone + Hybrid ===", flush=True)
    s2_models = [load_stage2_encoder(args.siglip_dir, args.stage1_ckpt, args.stage2_ckpt, d)[0] for d in devices]
    s2_g_full = extract_v4_2gpu(s2_models, devices, args.data_dir, full_cat_recs, batch_size=64)
    s2_q_un = extract_v4_2gpu(s2_models, devices, args.data_dir, unseen_recs, batch_size=64)
    s2_q_co = extract_v4_2gpu(s2_models, devices, args.data_dir, cold_recs, batch_size=64)
    s2_q_dev = extract_v4_2gpu(s2_models, devices, args.data_dir, val_dev_recs, batch_size=64)

    def _sl(d, ids):
        rows = np.array([id_to_row[s] for s in ids], dtype=np.int64)
        return {k: v[rows] for k, v in d.items()}

    def _cat(a, b):
        return {k: np.concatenate([a[k], b[k]], 0) for k in a}

    def _slq(d, idxs):
        arr = np.array(idxs, dtype=np.int64)
        return {k: v[arr] for k, v in d.items()}

    s2_q_sup = _slq(s2_q_co, os_sup_idx)
    s2_q_os = _slq(s2_q_co, os_qry_idx)

    # Standalone Stage 2 (exact gate from omnisku120k_eval_suite.json)
    suite = json.loads(args.eval_suite_json.read_text(encoding="utf-8"))
    s2_cfg = suite["reranker_cfg"]
    all_out["geometry_stress"]["stage2_z_vol"] = suite["geometry_stress"]
    all_out["latency_single_gpu"]["stage2_voldec_v4"] = suite["purity_and_latency"]["encoder_latency_single_gpu"]
    all_out["latency_single_gpu"]["retrieval_hnsw1024_gpu_fp16"] = suite["purity_and_latency"]["retrieval_hnsw1024_gpu_fp16"]

    all_out["models"]["stage2_standalone"] = {}
    for name, qf, gf, qids, gids in (
        ("test_unseen_full_gal", s2_q_un, s2_g_full, unseen_q_ids, full_cat_ids),
        ("test_unseen_split_gal", s2_q_un, _sl(s2_g_full, unseen_cat_ids), unseen_q_ids, unseen_cat_ids),
        ("test_coldstart_full_gal", s2_q_co, s2_g_full, cold_q_ids, full_cat_ids),
        ("test_coldstart_split_gal", s2_q_co, _sl(s2_g_full, cold_cat_ids), cold_q_ids, cold_cat_ids),
        ("test_1shot_full_gal", s2_q_os, _cat(s2_g_full, s2_q_sup), os_qry_ids, full_cat_ids + os_sup_ids),
        ("test_1shot_split_gal", s2_q_os, _cat(_sl(s2_g_full, os_cat_ids), s2_q_sup), os_qry_ids, os_cat_ids + os_sup_ids),
    ):
        ti, ss_k, sv_k, sd_k = precompute_topk_candidates(qf, gf, dev0, top_k=50)
        fin_k, _ = apply_hybrid_gate(ss_k, sv_k, sd_k, s2_cfg["w1"], s2_cfg["w2"], s2_cfg["tau"], s2_cfg["beta"], 1.0)
        all_out["models"]["stage2_standalone"][name] = score_topk_matrix(fin_k, ti, qids, gids, sku_meta)

    # Tune Hybrid gate strictly on 5,000 val_seen dev queries (ZERO test leakage!)
    seen_rows = np.array([id_to_row[s] for s in seen_cat_ids], dtype=np.int64)
    ti_d, ss_d, sv_d, sd_d = precompute_hybrid_topk(
        s1_q_dev, s1_g_full[seen_rows], s2_q_dev, _sl(s2_g_full, seen_cat_ids), dev0, top_k=50
    )
    hyb_cfg = tune_hybrid_gate_on_dev(ti_d, ss_d, sv_d, sd_d, val_dev_q_ids, seen_cat_ids, sku_meta)
    s1_dev_r1 = float(score_topk_matrix(ss_d, ti_d, val_dev_q_ids, seen_cat_ids, sku_meta)["overall"]["R@1"])
    all_out["hybrid_cfg"] = {**hyb_cfg, "s1_dev_r1": s1_dev_r1}
    print(f"  [Hybrid] Dev-tuned gate (val_seen n=5000): {all_out['hybrid_cfg']}", flush=True)

    all_out["models"]["hybrid_s1_s2"] = {}
    for name, qs1, gs1, qs2, gs2, qids, gids in (
        ("test_unseen_full_gal", s1_q_un, s1_g_full, s2_q_un, s2_g_full, unseen_q_ids, full_cat_ids),
        ("test_unseen_split_gal", s1_q_un, s1_g_full[[id_to_row[s] for s in unseen_cat_ids]], s2_q_un, _sl(s2_g_full, unseen_cat_ids), unseen_q_ids, unseen_cat_ids),
        ("test_coldstart_full_gal", s1_q_co, s1_g_full, s2_q_co, s2_g_full, cold_q_ids, full_cat_ids),
        ("test_coldstart_split_gal", s1_q_co, s1_g_full[[id_to_row[s] for s in cold_cat_ids]], s2_q_co, _sl(s2_g_full, cold_cat_ids), cold_q_ids, cold_cat_ids),
        ("test_1shot_full_gal", s1_q_co[os_qry_idx], np.concatenate([s1_g_full, s1_q_co[os_sup_idx]], 0), s2_q_os, _cat(s2_g_full, s2_q_sup), os_qry_ids, full_cat_ids + os_sup_ids),
        ("test_1shot_split_gal", s1_q_co[os_qry_idx], np.concatenate([s1_g_full[[id_to_row[s] for s in os_cat_ids]], s1_q_co[os_sup_idx]], 0), s2_q_os, _cat(_sl(s2_g_full, os_cat_ids), s2_q_sup), os_qry_ids, os_cat_ids + os_sup_ids),
    ):
        ti, ss_k, sv_k, sd_k = precompute_hybrid_topk(qs1, gs1, qs2, gs2, dev0, top_k=50)
        fin_k, eta_m = apply_hybrid_gate(ss_k, sv_k, sd_k, hyb_cfg["w1"], hyb_cfg["w2"], hyb_cfg["tau"], hyb_cfg["beta"], hyb_cfg["gamma"])
        all_out["models"]["hybrid_s1_s2"][name] = score_topk_matrix(fin_k, ti, qids, gids, sku_meta)
        all_out["models"]["hybrid_s1_s2"][name]["mean_eta"] = round(eta_m, 4)

    for sp in ("test_unseen_full_gal", "test_coldstart_full_gal", "test_1shot_full_gal"):
        print(f"  [hybrid_s1_s2] {sp}: {_short(all_out['models']['hybrid_s1_s2'][sp])}", flush=True)

    all_out["meta"]["total_elapsed_sec"] = round(time.time() - t_all, 1)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(all_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[vs-Cat2Real] DONE in {all_out['meta']['total_elapsed_sec']}s -> {args.out_json}", flush=True)


def _amp_fwd(model, x):
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        return model(pixel_values=x)


if __name__ == "__main__":
    main()
