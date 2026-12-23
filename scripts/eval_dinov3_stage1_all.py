"""Unified Dual-Benchmark Evaluation for Stage 1 DINOv3-L/16-384 (OmniSKU-120K + RP2K).

Evaluates `stage1_dinov3_best.pt` (strict CLS token, ImageNet norm, LB-128) on:
  1. OmniSKU-120K zero-leakage test splits (full 56,516 catalog & split catalogs):
     - test_unseen_{full,split}_gal
     - test_coldstart_{full,split}_gal
     - test_1shot_{full,split}_gal
     - ±20% anisotropic stretch & 12% perspective tilt (same 600 unseen Volume queries)
     - Single-GPU L20 BF16 BS=1 / BS=32 latency + peak VRAM
  2. RP2K Twin-Benchmark (zero-shot cross-dataset, tight_white=False everywhere):
     - All 7 views (overall, twin_only full/split, unseen_twin full/split, 1-shot, severe_deg)
     - ±20% anisotropic stretch stress (same 200 unseen_twin Volume queries)
     - Exact McNemar's test + Paired Bootstrap 95% CI vs Cat2Real-DINOv3-384 (LB-W255)
       and vs OmniSKU Stage 1 (SigLIP 2-L-384)
  3. Writes JSON + auto-generated side-by-side Markdown report:
     - results/omnisku120k_dinov3/metrics/dinov3_stage1_dual_eval.json
     - results/DINOV3_STAGE1_BENCHMARK_REPORT.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import transforms
from transformers import AutoModel, SiglipVisionModel

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmark.eval_rp2k_twin_bench import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    SIGLIP_MEAN,
    SIGLIP_STD,
    RP2KSingleVecDataset,
    _extract_2gpu_single,
    compute_intra_cluster_hits,
    compute_topk_single,
    fwd_cat2real_cls,
    fwd_dinov3_cls,
    fwd_siglip,
    mcnemar_and_bootstrap,
    summarize_ranking,
)
from scripts.eval_omnisku120k_suite import eval_single_vec_gpu  # noqa: E402
from scripts.eval_vs_cat2real_final import bench_single_gpu_latency  # noqa: E402
from scripts.stage1_pretrain_dinov3_ddp import load_vanilla_dinov3  # noqa: E402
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


class DinoV3OmniDataset(Dataset):
    """Exact SiglipStressDataset parity with ImageNet norm for DINOv3-L/16-384."""

    def __init__(self, data_dir: Path, records: list[dict], size: int = 384, stretch: float = 0.0, tilt: float = 0.0):
        self.reader = TarShardReader(data_dir)
        self.records = records
        self.size = size
        self.stretch = stretch
        self.tilt = tilt
        self.norm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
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


def _fmt_row_omni(label: str, d: dict, key: str) -> str:
    m = d[key]
    return (
        f"| {label} | {m['overall']['R@1']:.2f}% | {m['overall']['R@5']:.2f}% | "
        f"{m['volume']['R@1']:.2f}% | {m['type_ar']['R@1']:.2f}% | {m['type_scale']['R@1']:.2f}% | "
        f"{m['type_microtext']['R@1']:.2f}% | {m['flavor']['R@1']:.2f}% | {m['overall']['TSR']:.2f}% |"
    )


def _fmt_row_rp2k(label: str, d: dict, view: str) -> str:
    m = d[view]
    ov = m["overall"]
    return (
        f"| {label} | {ov['R@1']:.2f}% | {ov['R@5']:.2f}% | {ov['mAP@50']:.2f}% | "
        f"{m['volume']['R@1']:.2f}% | {m['flavor']['R@1']:.2f}% | "
        f"{ov.get('intra_cluster_R@1', 0.0):.2f}% | {ov['TSR']:.2f}% |"
    )


def write_report(out_md: Path, dual: dict, omni_ref: dict, rp2k_ref: dict):
    o_new = dual["omnisku120k"]
    r_new = dual["rp2k"]["views"]
    lines = [
        "# OmniSKU-120K Stage 1 DINOv3-L/16-384 Dual-Benchmark Report",
        "",
        "> **Recipe**: Exact apples-to-apples migration of SigLIP 2 Stage 1 (`sorted_train_skus.json` dual-pairing + pre-packed `384×384` `LB-128` + `h12`-GradCache + Epoch 2–3 FAISS Top-50 hard-negative mining) onto vanilla untuned `DINOv3-L/16-384` (`CLS` token, ImageNet norm, last 12 blocks + `norm` unfrozen, 3 epochs, BF16).  ",
        "> **Source JSONs**: [dinov3_stage1_dual_eval.json](file:///datadrive/haoyu/VolDec/results/omnisku120k_dinov3/metrics/dinov3_stage1_dual_eval.json) · [vs_cat2real_final.json](file:///datadrive/haoyu/VolDec/results/omnisku120k/metrics/vs_cat2real_final.json) · [rp2k_eval_results.json](file:///datadrive/haoyu/VolDec/results/public_twin/rp2k_eval_results.json)",
        "",
        "---",
        "",
        "## 1. OmniSKU-120K Full-56K Catalog (`56,516` Anchors, Zero Leakage)",
        "",
    ]
    for sp, title in (
        ("test_unseen_full_gal", "### 1.1 `test_unseen_clusters` (Full 56,516 Gallery)"),
        ("test_coldstart_full_gal", "### 1.2 `test_coldstart` (Full 56,516 Gallery)"),
        ("test_1shot_full_gal", "### 1.3 `test_1shot` (Full 56,516 + 2,690 Support Gallery)"),
    ):
        lines.extend([
            title,
            "",
            "| Model | Ov R@1 | R@5 | Vol R@1 | AR | Scale | MicroText | Flavor | TSR ↓ |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            _fmt_row_omni("`Cat2Real-DINOv3-384` (Resize)", omni_ref["models"]["cat2real_resize"], sp),
            _fmt_row_omni("`Cat2Real-DINOv3-384` (LB-W255)", omni_ref["models"]["cat2real_lb_w255"], sp),
            _fmt_row_omni("`SigLIP 2-L-384` (vanilla)", omni_ref["models"]["zeroshot_siglip2"], sp),
            _fmt_row_omni("`OmniSKU S1 — SigLIP 2-L-384`", omni_ref["models"]["stage1_best"], sp),
            _fmt_row_omni("`OmniSKU Hybrid S1+S2 — SigLIP 2`", omni_ref["models"]["hybrid_s1_s2"], sp),
            _fmt_row_omni("**`OmniSKU S1 — DINOv3-L/16-384`**", o_new["splits"], sp),
            "",
        ])

    st_o = o_new["geometry_stress"]
    lat_o = o_new["latency_single_gpu"]
    lines.extend([
        "### 1.4 Geometry Stress (`600` Unseen Volume Queries) & Single-GPU L20 Latency",
        "",
        "| Model | `sim(-20% / 0% / +20%)` | `max|Δsim|` | `tilt 0->12%` Drop (pp) | `BS=1` (ms) | `BS=32` (img/s) | Peak VRAM |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        f"| `Cat2Real-DINOv3-384` (LB-W255) | {omni_ref['geometry_stress']['cat2real_lb_w255']['stretch_m20_0_p20_sim']} | {omni_ref['geometry_stress']['cat2real_lb_w255']['stretch_max_abs_delta_sim']:.5f} | {omni_ref['geometry_stress']['cat2real_lb_w255']['tilt_12_drop_pp']:.2f} | {omni_ref['latency_single_gpu']['cat2real_dinov3_384']['bs1_ms_per_img']:.2f} | {omni_ref['latency_single_gpu']['cat2real_dinov3_384']['bs32_img_per_sec']:.1f} | {omni_ref['latency_single_gpu']['cat2real_dinov3_384']['peak_vram_gb_bs32']:.2f} GB |",
        f"| `OmniSKU S1 — SigLIP 2-L-384` | {omni_ref['geometry_stress']['stage1_best']['stretch_m20_0_p20_sim']} | {omni_ref['geometry_stress']['stage1_best']['stretch_max_abs_delta_sim']:.5f} | {omni_ref['geometry_stress']['stage1_best']['tilt_12_drop_pp']:.2f} | {omni_ref['latency_single_gpu']['stage1_siglip2_l384']['bs1_ms_per_img']:.2f} | {omni_ref['latency_single_gpu']['stage1_siglip2_l384']['bs32_img_per_sec']:.1f} | {omni_ref['latency_single_gpu']['stage1_siglip2_l384']['peak_vram_gb_bs32']:.2f} GB |",
        f"| **`OmniSKU S1 — DINOv3-L/16-384`** | {st_o['stretch_m20_0_p20_sim']} | {st_o['stretch_max_abs_delta_sim']:.5f} | {st_o['tilt_12_drop_pp']:.2f} | {lat_o['bs1_ms_per_img']:.2f} | {lat_o['bs32_img_per_sec']:.1f} | {lat_o['peak_vram_gb_bs32']:.2f} GB |",
        "",
        "---",
        "",
        "## 2. RP2K Twin-Benchmark (Zero-Shot Cross-Dataset Transfer, `0` RP2K Training)",
        "",
    ])
    for vn, title in (
        ("overall_full_gal", "### 2.1 `Overall` (Full Gallery: `2,374` SKUs, `43,929` Queries)"),
        ("unseen_twin_full_gal", "### 2.2 `Cluster-Disjoint Unseen Twin` (Full Gallery, `13,922` Queries)"),
        ("unseen_twin_split_gal", "### 2.3 `Cluster-Disjoint Unseen Twin` (Split Gallery: `812` SKUs)"),
        ("severe_degradation", "### 2.4 `Severe Degradation` (Bottom 15% Sharpness + Contrast, `5,808` Queries)"),
    ):
        lines.extend([
            title,
            "",
            "| Model | R@1 | R@5 | mAP@50 | Vol R@1 | Flv R@1 | Intra R@1 | TSR ↓ |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            _fmt_row_rp2k("`DINOv3-L/16-384` (vanilla CLS)", rp2k_ref["models"]["dinov3_l16_384_lb128_cls"], vn),
            _fmt_row_rp2k("`Cat2Real-DINOv3-384` (Resize)", rp2k_ref["models"]["cat2real_dinov3_resize"], vn),
            _fmt_row_rp2k("`Cat2Real-DINOv3-384` (LB-W255)", rp2k_ref["models"]["cat2real_dinov3_lb_w255"], vn),
            _fmt_row_rp2k("`OmniSKU S1 — SigLIP 2-L-384`", rp2k_ref["models"]["omnisku_stage1_lb128"], vn),
            _fmt_row_rp2k("`OmniSKU Hybrid S1+S2 — SigLIP 2`", rp2k_ref["models"]["hybrid_devcalib"], vn),
            _fmt_row_rp2k("**`OmniSKU S1 — DINOv3-L/16-384`**", r_new, vn),
            "",
        ])

    lines.extend([
        "### 2.5 RP2K Statistical Significance (`McNemar` + Paired Bootstrap 95% CI, `B = 2,000`)",
        "",
        "| Split | Comparison | ΔR@1 (pp) | 95% CI (pp) | Wins (`A / B`) | McNemar `p` |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    for vn, comps in dual["rp2k"]["significance"].items():
        for ck, cv in comps.items():
            lines.append(
                f"| `{vn}` | `{ck}` | {cv['delta_pp_a_minus_b']:+.2f} | [{cv['ci95_lo']:+.2f}, {cv['ci95_hi']:+.2f}] | "
                f"{cv['a_wins']} / {cv['b_wins']} | `{cv['mcnemar_p']:.3e}` |"
            )

    st_r = dual["rp2k"]["stretch_stress"]
    lines.extend([
        "",
        f"**RP2K `±20%` Stretch (`n=200` Volume)**: `sim = {st_r['stretch_m20_0_p20_sim']}`, `R@1 = {st_r['stretch_m20_0_p20_r1']}`, `max|Δsim| = {st_r['max_abs_delta_sim']:.5f}`.",
        "",
        f"**Total Eval Time**: `{dual['meta']['total_elapsed_sec']}s`.",
        "",
    ])
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--omni-dir", type=Path, default=Path("/datadrive/haoyu/VolDec/data/omnisku120k"))
    ap.add_argument("--rp2k-dir", type=Path, required=True)
    ap.add_argument("--rp2k-splits", type=Path, default=Path("/datadrive/haoyu/VolDec/data/public_twin/rp2k_splits.json"))
    ap.add_argument("--dinov3-dir", type=Path, default=Path("/datadrive/haoyu/VolDec/models/dinov3-vitl16-pretrain"))
    ap.add_argument("--cat2real-dir", type=Path, default=Path("/datadrive/haoyu/VolDec/models/Cat2Real-DINOv3-384"))
    ap.add_argument("--siglip-dir", type=Path, default=Path("/datadrive/haoyu/VolDec/models/siglip2-large-patch16-384"))
    ap.add_argument("--siglip-s1-ckpt", type=Path, default=Path("/datadrive/haoyu/VolDec/results/omnisku120k/checkpoints/stage1_best.pt"))
    ap.add_argument("--dinov3-s1-ckpt", type=Path, default=Path("/datadrive/haoyu/VolDec/results/omnisku120k_dinov3/checkpoints/stage1_dinov3_best.pt"))
    ap.add_argument("--omni-ref-json", type=Path, default=Path("/datadrive/haoyu/VolDec/results/omnisku120k/metrics/vs_cat2real_final.json"))
    ap.add_argument("--rp2k-ref-json", type=Path, default=Path("/datadrive/haoyu/VolDec/results/public_twin/rp2k_eval_results.json"))
    ap.add_argument("--out-json", type=Path, default=Path("/datadrive/haoyu/VolDec/results/omnisku120k_dinov3/metrics/dinov3_stage1_dual_eval.json"))
    ap.add_argument("--out-md", type=Path, default=Path("/datadrive/haoyu/VolDec/results/DINOV3_STAGE1_BENCHMARK_REPORT.md"))
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    t_all = time.time()
    devices = [torch.device(f"cuda:{i}") for i in range(min(2, torch.cuda.device_count()))]
    dev0 = devices[0]
    print(f"[DINOv3 S1 Dual Eval] devices={devices}, ckpt={args.dinov3_s1_ckpt}", flush=True)

    ck = torch.load(str(args.dinov3_s1_ckpt), map_location="cpu", weights_only=False)
    models = []
    for d in devices:
        m = load_vanilla_dinov3(args.dinov3_dir)
        missing, unexpected = m.load_state_dict(ck["unfrozen_backbone"], strict=False)
        assert not unexpected, f"Unexpected keys in stage1_dinov3_best.pt: {unexpected}"
        models.append(m.to(d).eval())
    print(f"  Loaded stage1_dinov3_best.pt (ep={ck.get('epoch')}, val_seen R@1={ck.get('val_seen_metrics',{}).get('overall',{}).get('R@1')}%)", flush=True)

    # --- 1. OmniSKU-120K Evaluation ---
    print("\n=== [1/3] OmniSKU-120K Full-56K & Split Catalogs ===", flush=True)
    idx = load_omnisku_index(args.omni_dir)
    sku_meta = idx.build_sku_meta_map()
    all_cat_map = idx.get_all_catalog_map()
    assert idx.sorted_train_set.isdisjoint(idx.test_unseen_skus | idx.test_coldstart_skus)

    full_cat_recs = [all_cat_map[s] for s in sorted(all_cat_map.keys())]
    full_cat_ids = [r["sku_id"] for r in full_cat_recs]
    id_to_row = {s: i for i, s in enumerate(full_cat_ids)}

    unseen_cat_ids = sorted(idx.test_unseen_skus)
    cold_cat_ids = sorted(idx.test_coldstart_skus)
    os_cat_ids = sorted(idx.test_1shot.keys())
    unseen_recs = list(idx.splits["test_unseen_clusters"])
    cold_recs = list(idx.splits["test_coldstart"])

    cold_key_to_i = {r["sample_key"]: i for i, r in enumerate(cold_recs)}
    os_sup_idx = [cold_key_to_i[idx.test_1shot[s]["support"]["sample_key"]] for s in os_cat_ids]
    os_qry_idx = [cold_key_to_i[idx.test_1shot[s]["query"]["sample_key"]] for s in os_cat_ids]
    os_sup_ids = [cold_recs[i]["sku_id"] for i in os_sup_idx]
    os_qry_ids = [cold_recs[i]["sku_id"] for i in os_qry_idx]
    unseen_q_ids = [r["sku_id"] for r in unseen_recs]
    cold_q_ids = [r["sku_id"] for r in cold_recs]

    g_full = _extract_2gpu_single(models, devices, DinoV3OmniDataset(args.omni_dir, full_cat_recs), args.batch_size, fwd_dinov3_cls)
    q_un = _extract_2gpu_single(models, devices, DinoV3OmniDataset(args.omni_dir, unseen_recs), args.batch_size, fwd_dinov3_cls)
    q_co = _extract_2gpu_single(models, devices, DinoV3OmniDataset(args.omni_dir, cold_recs), args.batch_size, fwd_dinov3_cls)

    un_rows = [id_to_row[s] for s in unseen_cat_ids]
    co_rows = [id_to_row[s] for s in cold_cat_ids]
    os_rows = [id_to_row[s] for s in os_cat_ids]
    g_1s_full = np.concatenate([g_full, q_co[os_sup_idx]], 0)
    g_1s_split = np.concatenate([g_full[os_rows], q_co[os_sup_idx]], 0)

    omni_splits = {
        "test_unseen_full_gal": eval_single_vec_gpu(q_un, g_full, unseen_q_ids, full_cat_ids, sku_meta, dev0),
        "test_unseen_split_gal": eval_single_vec_gpu(q_un, g_full[un_rows], unseen_q_ids, unseen_cat_ids, sku_meta, dev0),
        "test_coldstart_full_gal": eval_single_vec_gpu(q_co, g_full, cold_q_ids, full_cat_ids, sku_meta, dev0),
        "test_coldstart_split_gal": eval_single_vec_gpu(q_co, g_full[co_rows], cold_q_ids, cold_cat_ids, sku_meta, dev0),
        "test_1shot_full_gal": eval_single_vec_gpu(q_co[os_qry_idx], g_1s_full, os_qry_ids, full_cat_ids + os_sup_ids, sku_meta, dev0),
        "test_1shot_split_gal": eval_single_vec_gpu(q_co[os_qry_idx], g_1s_split, os_qry_ids, os_cat_ids + os_sup_ids, sku_meta, dev0),
    }
    for sp in ("test_unseen_full_gal", "test_coldstart_full_gal", "test_1shot_full_gal"):
        m = omni_splits[sp]
        print(f"  [Omni {sp}] Ov={m['overall']['R@1']:.2f}% Vol={m['volume']['R@1']:.2f}% (AR={m['type_ar']['R@1']:.2f}% SC={m['type_scale']['R@1']:.2f}% MT={m['type_microtext']['R@1']:.2f}%) Flv={m['flavor']['R@1']:.2f}% TSR={m['overall']['TSR']:.2f}%", flush=True)

    # Geometry stress on exact 600 unseen Volume queries
    unseen_cat_set = set(unseen_cat_ids)
    q_vol_stress = [r for r in unseen_recs if r["cluster_type"] == "Volume-Confused" and r["sku_id"] in unseen_cat_set][:600]
    stress_s2i = {s: i for i, s in enumerate(unseen_cat_ids)}
    stress_gt = np.array([stress_s2i[r["sku_id"]] for r in q_vol_stress], dtype=np.int64)
    g_st = g_full[un_rows].astype(np.float32)
    sims_s, r1s_s = [], []
    for f in (-0.2, 0.0, 0.2):
        qe = _extract_2gpu_single(models, devices, DinoV3OmniDataset(args.omni_dir, q_vol_stress, stretch=f), args.batch_size, fwd_dinov3_cls).astype(np.float32)
        sims_s.append(float((qe * g_st[stress_gt]).sum(1).mean()))
        r1s_s.append(float((np.argmax(qe @ g_st.T, axis=1) == stress_gt).mean() * 100.0))
    qe_t12 = _extract_2gpu_single(models, devices, DinoV3OmniDataset(args.omni_dir, q_vol_stress, tilt=0.12), args.batch_size, fwd_dinov3_cls).astype(np.float32)
    t12_r1 = float((np.argmax(qe_t12 @ g_st.T, axis=1) == stress_gt).mean() * 100.0)
    omni_stress = {
        "stretch_m20_0_p20_sim": [round(v, 5) for v in sims_s],
        "stretch_m20_0_p20_r1": [round(v, 2) for v in r1s_s],
        "stretch_max_abs_delta_sim": round(max(abs(sims_s[0] - sims_s[1]), abs(sims_s[2] - sims_s[1])), 5),
        "tilt_0_r1": round(r1s_s[1], 2),
        "tilt_12_r1": round(t12_r1, 2),
        "tilt_12_drop_pp": round(r1s_s[1] - t12_r1, 2),
    }

    x1 = torch.randn(1, 3, 384, 384, device=dev0)
    x32 = torch.randn(32, 3, 384, 384, device=dev0)
    omni_lat = bench_single_gpu_latency(
        lambda x: _amp_dinov3_fwd(models[0], x), x1, x32, dev0
    )
    del g_full, q_un, q_co
    torch.cuda.empty_cache()

    # --- 2. RP2K Zero-Shot Cross-Dataset Evaluation ---
    print("\n=== [2/3] RP2K Twin-Benchmark (Zero-Shot, tight_white=False) ===", flush=True)
    bench = json.loads(args.rp2k_splits.read_text(encoding="utf-8"))
    r_meta = bench["sku_meta"]
    r_gal = bench["gallery"]
    r_qry = bench["queries"]
    r_splits = bench["splits"]
    r_g_ids = [g["sku_id"] for g in r_gal]
    r_g_row = {s: i for i, s in enumerate(r_g_ids)}
    r_all_q_ids = [q["sku_id"] for q in r_qry]

    eval_views = [
        ("overall_full_gal", r_splits["overall"]["query_indices"], r_splits["overall"]["gallery_skus"]),
        ("twin_only_full_gal", r_splits["twin_only"]["query_indices"], r_splits["overall"]["gallery_skus"]),
        ("twin_only_split_gal", r_splits["twin_only"]["query_indices"], r_splits["twin_only"]["gallery_skus"]),
        ("unseen_twin_full_gal", r_splits["unseen_twin"]["query_indices"], r_splits["overall"]["gallery_skus"]),
        ("unseen_twin_split_gal", r_splits["unseen_twin"]["query_indices"], r_splits["unseen_twin"]["gallery_skus"]),
        ("one_shot_coldstart", r_splits["one_shot_coldstart"]["query_indices"], r_splits["one_shot_coldstart"]["gallery_skus"]),
        ("severe_degradation", r_splits["severe_degradation"]["query_indices"], r_splits["severe_degradation"]["gallery_skus"]),
    ]

    def _eval_rp2k_all(q_all, g_all):
        views_out, h_out = {}, {}
        intra_all = compute_intra_cluster_hits(q_all, g_all, r_all_q_ids, r_g_ids, r_meta)
        for vn, qi_list, g_skus in eval_views:
            qi = np.array(qi_list, dtype=np.int64)
            gr = np.array([r_g_row[s] for s in g_skus], dtype=np.int64)
            qids_v = [r_all_q_ids[i] for i in qi_list]
            ti, _ = compute_topk_single(q_all[qi], g_all[gr], dev0, top_k=50)
            m, h1 = summarize_ranking(ti, qids_v, g_skus, r_meta, intra_hits=intra_all[qi])
            views_out[vn] = m
            h_out[vn] = h1
        return views_out, h_out

    rg_new = _extract_2gpu_single(models, devices, RP2KSingleVecDataset(args.rp2k_dir, r_gal, "lb128", IMAGENET_MEAN, IMAGENET_STD), args.batch_size, fwd_dinov3_cls)
    rq_new = _extract_2gpu_single(models, devices, RP2KSingleVecDataset(args.rp2k_dir, r_qry, "lb128", IMAGENET_MEAN, IMAGENET_STD), args.batch_size, fwd_dinov3_cls)
    r_views_new, h_new = _eval_rp2k_all(rq_new, rg_new)
    ov = r_views_new["overall_full_gal"]["overall"]
    un = r_views_new["unseen_twin_full_gal"]
    print(f"  [RP2K DINOv3-S1] Overall R@1={ov['R@1']:.2f}% R@5={ov['R@5']:.2f}% mAP={ov['mAP@50']:.2f}% | UnseenTwin(full) R@1={un['overall']['R@1']:.2f}% Vol={un['volume']['R@1']:.2f}% Flv={un['flavor']['R@1']:.2f}% Intra={un['overall'].get('intra_cluster_R@1',0):.2f}% TSR={un['overall']['TSR']:.2f}%", flush=True)

    # Stretch stress on exact same 200 unseen_twin Volume queries
    rng_r = random.Random(42)
    unseen_vol_qi = [qi for qi in r_splits["unseen_twin"]["query_indices"] if r_meta[r_qry[qi]["sku_id"]]["cluster_type"] == "Volume-Confused"]
    rng_r.shuffle(unseen_vol_qi)
    stretch_qi = unseen_vol_qi[:200]
    stretch_recs = [r_qry[qi] for qi in stretch_qi]
    stretch_gt_r = np.array([r_g_row[r_qry[qi]["sku_id"]] for qi in stretch_qi], dtype=np.int64)
    gf_r = rg_new.astype(np.float32)
    r_sims, r_r1s = [], []
    for f in (-0.20, 0.0, 0.20):
        qe = _extract_2gpu_single(models, devices, RP2KSingleVecDataset(args.rp2k_dir, stretch_recs, "lb128", IMAGENET_MEAN, IMAGENET_STD, stretch=f), args.batch_size, fwd_dinov3_cls, num_workers=4).astype(np.float32)
        r_sims.append(float((qe * gf_r[stretch_gt_r]).sum(1).mean()))
        r_r1s.append(float((np.argmax(qe @ gf_r.T, axis=1) == stretch_gt_r).mean() * 100.0))
    rp2k_stretch = {
        "stretch_m20_0_p20_sim": [round(v, 5) for v in r_sims],
        "stretch_m20_0_p20_r1": [round(v, 2) for v in r_r1s],
        "max_abs_delta_sim": round(max(abs(r_sims[0] - r_sims[1]), abs(r_sims[2] - r_sims[1])), 5),
    }

    del models, rg_new, rq_new
    torch.cuda.empty_cache()

    # --- 3. Exact RP2K Paired Significance vs Cat2Real LB-W255 & SigLIP2 Stage 1 ---
    print("\n=== [3/3] Paired McNemar & Bootstrap vs Cat2Real LB-W255 & SigLIP2 S1 ===", flush=True)
    c2r_models = [AutoModel.from_pretrained(str(args.cat2real_dir), local_files_only=True).to(d).eval() for d in devices]
    rg_c2r = _extract_2gpu_single(c2r_models, devices, RP2KSingleVecDataset(args.rp2k_dir, r_gal, "lb_w255", IMAGENET_MEAN, IMAGENET_STD), args.batch_size, fwd_cat2real_cls)
    rq_c2r = _extract_2gpu_single(c2r_models, devices, RP2KSingleVecDataset(args.rp2k_dir, r_qry, "lb_w255", IMAGENET_MEAN, IMAGENET_STD), args.batch_size, fwd_cat2real_cls)
    _, h_c2r = _eval_rp2k_all(rq_c2r, rg_c2r)
    del c2r_models, rg_c2r, rq_c2r
    torch.cuda.empty_cache()

    ck1 = torch.load(str(args.siglip_s1_ckpt), map_location="cpu", weights_only=False)
    s1_models = []
    for d in devices:
        m = SiglipVisionModel.from_pretrained(str(args.siglip_dir), local_files_only=True, attn_implementation="sdpa")
        m.load_state_dict(ck1["unfrozen_backbone"], strict=False)
        s1_models.append(m.to(d).eval())
    rg_s1 = _extract_2gpu_single(s1_models, devices, RP2KSingleVecDataset(args.rp2k_dir, r_gal, "lb128", SIGLIP_MEAN, SIGLIP_STD), args.batch_size, fwd_siglip)
    rq_s1 = _extract_2gpu_single(s1_models, devices, RP2KSingleVecDataset(args.rp2k_dir, r_qry, "lb128", SIGLIP_MEAN, SIGLIP_STD), args.batch_size, fwd_siglip)
    _, h_s1 = _eval_rp2k_all(rq_s1, rg_s1)
    del s1_models, rg_s1, rq_s1, ck1
    torch.cuda.empty_cache()

    rp2k_sig = {}
    for vn in ("overall_full_gal", "twin_only_full_gal", "unseen_twin_full_gal", "unseen_twin_split_gal"):
        rp2k_sig[vn] = {
            "dinov3_s1_vs_cat2real_lb_w255": mcnemar_and_bootstrap(h_new[vn], h_c2r[vn]),
            "dinov3_s1_vs_siglip2_s1": mcnemar_and_bootstrap(h_new[vn], h_s1[vn]),
        }
        for k, v in rp2k_sig[vn].items():
            print(f"  [{vn}] {k}: Δ={v['delta_pp_a_minus_b']:+.2f}pp [{v['ci95_lo']:+.2f}, {v['ci95_hi']:+.2f}] p={v['mcnemar_p']:.3e}", flush=True)

    dual = {
        "meta": {
            "dinov3_s1_ckpt": str(args.dinov3_s1_ckpt),
            "epoch": ck.get("epoch"),
            "val_seen_metrics": ck.get("val_seen_metrics"),
            "total_elapsed_sec": round(time.time() - t_all, 1),
        },
        "omnisku120k": {
            "splits": omni_splits,
            "geometry_stress": omni_stress,
            "latency_single_gpu": omni_lat,
        },
        "rp2k": {
            "views": r_views_new,
            "stretch_stress": rp2k_stretch,
            "significance": rp2k_sig,
        },
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(dual, indent=2, ensure_ascii=False), encoding="utf-8")

    omni_ref = json.loads(args.omni_ref_json.read_text(encoding="utf-8"))
    rp2k_ref = json.loads(args.rp2k_ref_json.read_text(encoding="utf-8"))
    write_report(args.out_md, dual, omni_ref, rp2k_ref)
    print(f"\n[DONE] Saved {args.out_json} and {args.out_md} in {dual['meta']['total_elapsed_sec']}s", flush=True)


def _amp_dinov3_fwd(model, x):
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        feats = model.forward_features(x)
        return F.normalize(feats[:, 0].float(), dim=-1)


if __name__ == "__main__":
    main()
