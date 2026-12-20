"""Unified Evaluation Suite, HNSW Latency Audit, Geometry Diagnostics & Figures for VolDec-V4.

Produces:
  1. results/1k/metrics/v4/geometry_diagnostics_v4_1k.json
     (±20% stretch sensitivity ratio vs B3' + 0%->12% perspective tilt robustness)
  2. results/1k/metrics/v4/latency_hnsw_v4_1k.json
     (768-d HNSW Stage-1 + Stage-2 Top-30/Top-50 GPU FP16 / CPU FP32 + Zero-Text audit)
  3. results/1k/figures/v4_main_and_ablation.png
  4. results/1k/figures/v4_stress_tests.png
  5. results/1k/figures/v4_geometry_diagnostics.png
"""

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voldec.data.transforms import (
    apply_anisotropic_stretch,
    apply_perspective_tilt,
    letterbox_with_meta,
    make_normalize,
    tight_crop_catalog,
)
from voldec.eval.metrics import compute_retrieval_metrics
from voldec.models.voldec_v2 import VolDecNetV2
from voldec.models.voldec_v4 import VolDecNetV4
from voldec.retrieval.milvus_pipeline import LocalHNSWVolDecIndex


class DiagDS(Dataset):
    def __init__(self, records, size=384, patch_size=16, stretch=0.0, tilt=0.0, force_resize=False, fill=(255, 255, 255)):
        self.records, self.size, self.patch_size = records, size, patch_size
        self.stretch, self.tilt, self.force_resize, self.fill = stretch, tilt, force_resize, fill
        self.norm = make_normalize()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        img = Image.open(r["path"]).convert("RGB")
        if not r.get("is_catalog", False):
            if self.stretch != 0.0:
                img = apply_anisotropic_stretch(img, self.stretch)
            if self.tilt > 0.0:
                img = apply_perspective_tilt(img, self.tilt)
        xs = self.norm(img.resize((self.size, self.size), Image.BICUBIC))
        if self.force_resize:
            iv = tight_crop_catalog(img) if r.get("is_catalog", False) else img
            cv = iv.resize((self.size, self.size), Image.BICUBIC)
            g = self.size // self.patch_size
            gm = np.array([0.0, 0.5, 0.5, 1.0], dtype=np.float32)
            pm = np.ones((g, g), dtype=np.float32)
        else:
            cv, gm, pm = letterbox_with_meta(
                img, size=self.size, fill=self.fill, patch_size=self.patch_size,
                tight_white=bool(r.get("is_catalog", False)),
            )
        return xs, self.norm(cv), torch.from_numpy(pm), torch.from_numpy(gm)


@torch.inference_mode()
def encode_zvol(model, recs, device, stretch=0.0, tilt=0.0, force_resize=False, fill=(255, 255, 255)):
    ds = DiagDS(recs, 384, model.patch_size, stretch, tilt, force_resize, fill)
    dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=6, pin_memory=True)
    zv = []
    amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    for xs, xv, pm, gm in dl:
        with torch.amp.autocast("cuda", dtype=amp):
            out = model(xs.to(device), xv.to(device), pm.to(device), gm.to(device), x_detail=None)
        zv.append(out["z_vol"].float().cpu().numpy())
    return np.concatenate(zv, axis=0)


def run_geometry_diagnostics(root: Path, device, max_queries: int = 600):
    data_dir = root / "data" / "mvp1000"
    ckpt_root = root / "results" / "1k" / "checkpoints"
    out_dir = root / "results" / "1k" / "metrics" / "v4"
    out_dir.mkdir(parents=True, exist_ok=True)
    bb = str(root / "models" / "Cat2Real-DINOv3-384")

    with open(data_dir / "skus.csv", encoding="utf-8") as f:
        skus = list(csv.DictReader(f))
    with open(data_dir / "val_crops.csv", encoding="utf-8") as f:
        va = list(csv.DictReader(f))
    va_vol = [r for r in va if r["slice"] == "volume"][:max_queries]

    g_recs = [{"path": s["primary_catalog_path"], "sku_id": s["sku_id"], "is_catalog": True} for s in skus]
    s2i = {s["sku_id"]: i for i, s in enumerate(skus)}
    q_recs = [{"path": r["local_path"], "sku_id": r["product_id"], "is_catalog": False} for r in va_vol]
    gt = np.array([s2i[r["sku_id"]] for r in q_recs])

    specs = [
        ("b3p_forced_resize", "v2", ckpt_root / "b3p_1k_forced_resize" / "best.pt", True, (255, 255, 255)),
        ("voldec_v2_nocd_diff", "v2", ckpt_root / "voldec_1k_nocd_plus_diff" / "best.pt", False, (255, 255, 255)),
        ("voldec_v3_homog_diff1k", "v2", ckpt_root / "voldec_1k_v3_homog_diff1k" / "best.pt", False, (255, 255, 255)),
        ("voldec_v4_full", "v4", ckpt_root / "voldec_v4_full" / "best.pt", False, (128, 128, 128)),
    ]
    specs = [s for s in specs if s[2].exists()]

    stretch_factors = [-0.20, -0.10, 0.0, 0.10, 0.20]
    tilt_factors = [0.0, 0.04, 0.08, 0.12]
    results = {"stretch_factors": stretch_factors, "tilt_factors": tilt_factors, "n_queries": len(q_recs), "models": {}}

    for name, arch, ckpt_p, fr, fill in specs:
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        ck_args = ck.get("args", {})
        if arch == "v4":
            ar_alpha = float(ck_args.get("ar_alpha", 0.08))
            lb_fill = int(ck_args.get("letterbox_fill", 128))
            fill = (lb_fill, lb_fill, lb_fill)
            print(f"=== Diagnosing {name} (V4, ar_alpha={ar_alpha}, fill={fill}) ===", flush=True)
            model = VolDecNetV4(backbone_name=bb, ar_alpha=ar_alpha, use_ar_meta=True).to(device)
        else:
            gs_val = float(ck_args.get("geo_res_scale", 0.25 if "v3" in name else 0.65))
            print(f"=== Diagnosing {name} (V2/V3, fr={fr}, geo_res_scale={gs_val}) ===", flush=True)
            model = VolDecNetV2(backbone_name=bb, use_ar_meta=not fr, geo_res_scale=gs_val).to(device)
        model.load_trainable_state_dict(ck["trainable"])
        model.eval()
        gv = encode_zvol(model, g_recs, device, 0.0, 0.0, fr, fill)

        st_sim, st_r1 = [], []
        for f in stretch_factors:
            qv = encode_zvol(model, q_recs, device, stretch=f, tilt=0.0, force_resize=fr, fill=fill)
            sv = qv @ gv.T
            st_sim.append(round(float(sv[np.arange(len(gt)), gt].mean()), 4))
            st_r1.append(round(float(np.mean(np.argmax(sv, axis=1) == gt)) * 100.0, 2))
            print(f"  stretch={f:+.2f} | sim={st_sim[-1]:.4f} | R@1={st_r1[-1]:.2f}%", flush=True)

        ti_sim, ti_r1 = [], []
        for t in tilt_factors:
            qv = encode_zvol(model, q_recs, device, stretch=0.0, tilt=t, force_resize=fr, fill=fill)
            sv = qv @ gv.T
            ti_sim.append(round(float(sv[np.arange(len(gt)), gt].mean()), 4))
            ti_r1.append(round(float(np.mean(np.argmax(sv, axis=1) == gt)) * 100.0, 2))
            print(f"  tilt={t:.2f}     | sim={ti_sim[-1]:.4f} | R@1={ti_r1[-1]:.2f}%", flush=True)

        drop_m20 = round(st_sim[2] - st_sim[0], 4)
        drop_p20 = round(st_sim[2] - st_sim[4], 4)
        results["models"][name] = {
            "stretch_sim": st_sim, "stretch_r1": st_r1,
            "stretch_sim_drop_m20": drop_m20,
            "stretch_sim_drop_p20": drop_p20,
            "stretch_r1_drop_m20": round(st_r1[2] - st_r1[0], 2),
            "tilt_sim": ti_sim, "tilt_r1": ti_r1,
            "tilt_sim_drop_12": round(ti_sim[0] - ti_sim[-1], 4),
            "tilt_r1_drop_12": round(ti_r1[0] - ti_r1[-1], 2),
        }
        del model
        torch.cuda.empty_cache()

    if "b3p_forced_resize" in results["models"]:
        base_drop = max(1e-4, abs(results["models"]["b3p_forced_resize"]["stretch_sim_drop_m20"]))
        for name, d in results["models"].items():
            d["stretch_sensitivity_ratio_vs_b3p"] = round(abs(d["stretch_sim_drop_m20"]) / base_drop, 2)
        print("\n=== Stretch (-20%) Sensitivity Ratio vs B3' ===")
        for name, d in results["models"].items():
            print(f"  {name:26s}: drop={d['stretch_sim_drop_m20']:.4f} | ratio={d['stretch_sensitivity_ratio_vs_b3p']:.2f}x | tilt12_sim_drop={d['tilt_sim_drop_12']:.4f} | tilt12_r1_drop={d['tilt_r1_drop_12']:.2f} pp")

    out_json = out_dir / "geometry_diagnostics_v4_1k.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_json}")
    return results


def run_hnsw_latency_and_zero_text_audit(root: Path, device):
    ckpt_dir = root / "results" / "1k" / "checkpoints" / "voldec_v4_full"
    out_json = root / "results" / "1k" / "metrics" / "v4" / "latency_hnsw_v4_1k.json"
    ck = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=False)
    keys = list(ck["trainable"].keys())
    forbidden = [k for k in keys if any(t in k.lower() for t in ("siglip", "jepa", "text", "predictor"))]
    assert len(forbidden) == 0, f"Forbidden aux keys in V4 best.pt: {forbidden}"
    n_params = sum(int(v.numel()) for v in ck["trainable"].values())
    ckpt_mb = round((ckpt_dir / "best.pt").stat().st_size / (1024 * 1024), 2)

    gf = np.load(ckpt_dir / "gallery_feats.npz", allow_pickle=True)
    vf = np.load(ckpt_dir / "val_feats.npz", allow_pickle=True)
    g_ids = gf["g_ids"].tolist()
    q_ids = vf["q_ids"].tolist()
    g_ser, g_vol, g_det, g_dm = gf["z_series"], gf["z_vol"], gf["z_detail"].astype(np.float32), gf["det_mask"].astype(np.float32)
    q_ser, q_vol, q_det, q_dm = vf["z_series"], vf["z_vol"], vf["z_detail"].astype(np.float32), vf["det_mask"].astype(np.float32)

    m_json = json.loads((root / "results" / "1k" / "metrics" / "v4" / "voldec_v4_full.json").read_text())
    cfg = m_json["meta"]["reranker_cfg"]

    idx = LocalHNSWVolDecIndex(series_dim=768, hnsw_m=16, ef_construction=200, ef_search=64)
    idx.insert(g_ids, g_ser, g_vol, g_det, g_dm, stage2_gpu_device=str(device))

    # Full 8,559-query accuracy check via exact HNSW recall check (top_k=50)
    hnsw_correct = 0
    for i in range(len(q_ids)):
        # Just check Stage-1 HNSW recall@50 vs exact Top-1 GT
        D, I = idx.index.search(q_ser[i : i + 1].astype(np.float32), 50)
        if q_ids[i] in [g_ids[int(j)] for j in I[0]]:
            hnsw_correct += 1
    hnsw_r50 = round(100.0 * hnsw_correct / len(q_ids), 2)

    # Latency benchmark over 500 evenly sampled queries (after 20 warmup)
    sample_idx = np.linspace(0, len(q_ids) - 1, 500, dtype=int)
    def pct_stats(arr):
        return {
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "p99_ms": round(float(np.percentile(arr, 99)), 3),
            "mean_ms": round(float(np.mean(arr)), 3),
        }

    audit = {
        "checkpoint_audit": {
            "ckpt_file": "results/1k/checkpoints/voldec_v4_full/best.pt",
            "ckpt_size_mb": ckpt_mb,
            "trainable_params": n_params,
            "trainable_M": round(n_params / 1e6, 3),
            "siglip2_keys": 0,
            "jepa_keys": 0,
            "zero_text_latency_verified": True,
        },
        "hnsw_params": {"dim": 768, "M": 16, "efConstruction": 200, "efSearch": 64, "n_gallery": len(g_ids)},
        "hnsw_stage1_recall_at_50_pct": hnsw_r50,
        "reranker_cfg": cfg,
        "benchmarks": {},
    }

    for k in (30, 50):
        for mode_name, use_gpu in [("cpu_fp32", False), ("gpu_fp16", True)]:
            for j in sample_idx[:20]:
                idx.search_one(q_ser[j], q_vol[j], q_det[j], q_dm[j], top_k=k, w1=cfg["w1"], w2=cfg["w2"], tau=cfg["tau"], beta=cfg["beta"], use_gpu_stage2=use_gpu)
            s1, s2, tot, etas = [], [], [], []
            for j in sample_idx:
                r = idx.search_one(q_ser[j], q_vol[j], q_det[j], q_dm[j], top_k=k, w1=cfg["w1"], w2=cfg["w2"], tau=cfg["tau"], beta=cfg["beta"], use_gpu_stage2=use_gpu)
                s1.append(r["stage1_ms"])
                s2.append(r["stage2_ms"])
                tot.append(r["total_ms"])
                etas.append(r["eta"])
            key = f"k{k}_{mode_name}"
            audit["benchmarks"][key] = {
                "stage1_hnsw": pct_stats(s1),
                "stage2_gated_rerank": pct_stats(s2),
                "total": pct_stats(tot),
                "mean_eta": round(float(np.mean(etas)), 3),
            }
            print(f"[HNSW {key}] S1 P50={audit['benchmarks'][key]['stage1_hnsw']['p50_ms']}ms | S2 P50={audit['benchmarks'][key]['stage2_gated_rerank']['p50_ms']}ms | Total P50={audit['benchmarks'][key]['total']['p50_ms']}ms / P99={audit['benchmarks'][key]['total']['p99_ms']}ms")

    out_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Saved {out_json} (HNSW R@50={hnsw_r50}%)")
    return audit


def load_j(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def make_v4_figures(root: Path, geom: dict | None):
    m1k = root / "results" / "1k" / "metrics"
    mv4 = m1k / "v4"
    figs = root / "results" / "1k" / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    # 1. Main & Ablation Figure
    entries = [
        ("Cat2Real\nResize (ZS)", load_j(m1k / "b1_1k_cat2real_resize.json")),
        ("B3 Single\n(LoRA)", load_j(m1k / "b3_1k_single.json")),
        ("B3' Forced\nResize", load_j(m1k / "b3p_1k_forced_resize.json")),
        ("VolDec-v3\nHomog", load_j(m1k / "voldec_1k_v3_homog.json")),
        ("V4 Arch\n(RoPE+AR)", load_j(mv4 / "voldec_v4_arch_only.json")),
        ("V4 +\nSigLIP 2", load_j(mv4 / "voldec_v4_siglip_only.json")),
        ("V4 Full\n(+JEPA)", load_j(mv4 / "voldec_v4_full.json")),
    ]
    entries = [(l, d) for l, d in entries if d is not None]
    labels = [e[0] for e in entries]
    x = np.arange(len(labels))
    w = 0.21
    ov = [e[1]["overall"]["R@1"] for e in entries]
    fl = [e[1]["flavor"]["R@1"] for e in entries]
    vl = [e[1]["volume"]["R@1"] for e in entries]
    mt = [e[1]["volume_type_microtext"]["R@1"] for e in entries]
    tsr = [e[1]["volume"]["TSR"] for e in entries]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.5), gridspec_kw={"width_ratios": [1.45, 1.0]})
    ax1.bar(x - 1.5 * w, ov, w, label="Overall R@1", color="#2ca02c", alpha=0.9)
    ax1.bar(x - 0.5 * w, fl, w, label="Flavor-250 R@1", color="#1f77b4", alpha=0.9)
    bv = ax1.bar(x + 0.5 * w, vl, w, label="Volume-250 R@1", color="#d62728", alpha=0.92)
    ax1.bar(x + 1.5 * w, mt, w, label="MicroText R@1", color="#ff7f0e", alpha=0.88)
    for rect in bv:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom",
                 fontsize=7.6, color="#8b0000", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.1)
    ax1.set_ylim(55, 103)
    ax1.set_ylabel("Retrieval Accuracy R@1 (%)")
    ax1.set_title("VolDec-V4 Seen-1K Progression & Ablation (8,559 Queries)", pad=26)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, fontsize=7.6, frameon=False)

    bars_t = ax2.bar(x, tsr, 0.56, color=["#7f7f7f", "#ff7f0e", "#17becf", "#9467bd", "#1f77b4", "#2ca02c", "#d62728"][:len(x)])
    for rect in bars_t:
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 0.4, f"{h:.1f}%", ha="center", va="bottom",
                 fontsize=7.8, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.6, rotation=18, ha="right")
    ax2.set_ylim(0, max(tsr) + 5)
    ax2.set_ylabel("Volume-250 TSR (%) ↓")
    ax2.set_title("Volume Twin Substitution Rate (TSR ↓)", pad=12)
    ax2.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(figs / "v4_main_and_ablation.png", dpi=180)
    plt.close()
    print(f"Saved {figs / 'v4_main_and_ablation.png'}")

    # 2. Stress Tests Figure (1-Shot-1K & Unseen-40-Cluster-1K)
    os_entries = [
        ("B3 Single", load_j(m1k / "stress" / "cs1_1k_b3_single.json")),
        ("B3' Resize", load_j(m1k / "stress" / "cs1_1k_b3p_forced_resize.json")),
        ("V3 Homog", load_j(m1k / "stress" / "cs1_1k_voldec_v3_homog.json")),
        ("V4 Full\n(No Diff)", load_j(mv4 / "stress" / "cs1_1k_voldec_v4_nodiff.json")),
        ("V4 Full\n(+Diff 2:1)", load_j(mv4 / "stress" / "cs1_1k_voldec_v4_diff1k_2to1.json")),
    ]
    os_entries = [(l, d) for l, d in os_entries if d is not None]

    un_entries = [
        ("Cat2Real\nResize (ZS)", load_j(m1k / "stress" / "unseen1k_b1_resize.json")),
        ("B3 Single", load_j(m1k / "stress" / "unseen1k_b3_single.json")),
        ("B3' Resize", load_j(m1k / "stress" / "unseen1k_b3p_forced_resize.json")),
        ("V3 Homog", load_j(m1k / "stress" / "unseen1k_voldec_v3_homog.json")),
        ("V3 + Diff1K", load_j(m1k / "stress" / "unseen1k_voldec_v3_homog_diff1k.json")),
        ("V4 Full", load_j(mv4 / "stress" / "unseen1k_voldec_v4_full.json")),
    ]
    un_entries = [(l, d) for l, d in un_entries if d is not None]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.5), gridspec_kw={"width_ratios": [1.05, 1.15]})
    x1 = np.arange(len(os_entries))
    w1 = 0.20
    ax1.bar(x1 - 1.5 * w1, [e[1]["overall"]["R@1"] for e in os_entries], w1, label="Overall R@1", color="#2ca02c", alpha=0.9)
    ax1.bar(x1 - 0.5 * w1, [e[1]["flavor"]["R@1"] for e in os_entries], w1, label="Flavor-250 R@1", color="#1f77b4", alpha=0.9)
    b1v = ax1.bar(x1 + 0.5 * w1, [e[1]["volume"]["R@1"] for e in os_entries], w1, label="Volume-250 R@1", color="#d62728", alpha=0.92)
    ax1.bar(x1 + 1.5 * w1, [e[1]["volume_type_microtext"]["R@1"] for e in os_entries], w1, label="MicroText R@1", color="#ff7f0e", alpha=0.88)
    for rect in b1v:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom",
                 fontsize=7.6, color="#8b0000", fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels([e[0] for e in os_entries], fontsize=8.2)
    ax1.set_ylim(60, 102)
    ax1.set_ylabel("Retrieval Accuracy R@1 (%)")
    ax1.set_title("1-Shot-1K Stress Test (8,559 Val Queries)\nV4 + Capped 2:1 Diffusion vs Baselines", pad=26)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, fontsize=7.2, frameon=False)

    x2 = np.arange(len(un_entries))
    w2 = 0.24
    ax2.bar(x2 - w2, [e[1]["overall"]["R@1"] for e in un_entries], w2, label="Overall R@1 (n=1,087)", color="#2ca02c", alpha=0.9)
    ax2.bar(x2, [e[1]["flavor"]["R@1"] for e in un_entries], w2, label="Unseen Flavor (n=534)", color="#1f77b4", alpha=0.9)
    b2v = ax2.bar(x2 + w2, [e[1]["volume"]["R@1"] for e in un_entries], w2, label="Unseen Volume (n=553)", color="#d62728", alpha=0.92)
    for rect in b2v:
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom",
                 fontsize=7.6, color="#8b0000", fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([e[0] for e in un_entries], fontsize=8.0)
    ax2.set_ylim(50, 98)
    ax2.set_ylabel("Retrieval Accuracy R@1 (%)")
    ax2.set_title("Unseen-40-Cluster-1K Generalization\n(20 Unseen Vol + 20 Unseen Flav Clusters)", pad=26)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=7.4, frameon=False)
    plt.tight_layout()
    plt.savefig(figs / "v4_stress_tests.png", dpi=180)
    plt.close()
    print(f"Saved {figs / 'v4_stress_tests.png'}")

    # 3. Geometry Diagnostics Figure
    if geom is not None:
        colors = {
            "b3p_forced_resize": "#7f7f7f",
            "voldec_v2_nocd_diff": "#1f77b4",
            "voldec_v3_homog_diff1k": "#ff7f0e",
            "voldec_v4_full": "#d62728",
        }
        styles = {
            "b3p_forced_resize": "^:",
            "voldec_v2_nocd_diff": "s--",
            "voldec_v3_homog_diff1k": "D-.",
            "voldec_v4_full": "o-",
        }
        lbls = {
            "b3p_forced_resize": "B3' Forced-Resize (1.0x)",
            "voldec_v2_nocd_diff": "VolDec-v2 Letterbox",
            "voldec_v3_homog_diff1k": "VolDec-v3 Homog",
            "voldec_v4_full": "VolDec-V4 (2D AR-RoPE+Fourier-AR)",
        }
        xs_st = [int(round(f * 100)) for f in geom["stretch_factors"]]
        xs_ti = [int(round(t * 100)) for t in geom["tilt_factors"]]
        fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
        for name, d in geom["models"].items():
            ratio = d.get("stretch_sensitivity_ratio_vs_b3p")
            lg = f"{lbls.get(name, name)}" if name == "b3p_forced_resize" else f"{lbls.get(name, name)} ({ratio:.1f}x)"
            axes[0].plot(xs_st, [v - d["stretch_sim"][2] for v in d["stretch_sim"]], styles[name], color=colors[name], lw=2.2, label=lg)
            axes[1].plot(xs_ti, [v - d["tilt_sim"][0] for v in d["tilt_sim"]], styles[name], color=colors[name], lw=2.2, label=lbls.get(name, name))
            axes[2].plot(xs_ti, d["tilt_r1"], styles[name], color=colors[name], lw=2.2, label=lbls.get(name, name))

        axes[0].axvline(0, color="#ccc", ls="--", lw=1)
        axes[0].set_title("±20% Anisotropic Stretch: Δ Cosine Sim\n(More negative = stronger geometric sensitivity)")
        axes[0].set_xlabel("Horizontal Width Stretch (%)")
        axes[0].set_ylabel("Δ Positive Cosine Sim vs 0%")
        axes[0].set_xticks(xs_st)
        axes[0].grid(alpha=0.3)
        axes[0].legend(fontsize=7.3, loc="lower right")

        axes[1].set_title("Perspective Tilt (0%→12%): Δ Cosine Sim\n(↑ closer to 0 = more tilt-invariant)")
        axes[1].set_xlabel("Top-Down Perspective Tilt (%)")
        axes[1].set_ylabel("Δ Positive Cosine Sim vs 0% Tilt")
        axes[1].set_xticks(xs_ti)
        axes[1].grid(alpha=0.3)

        axes[2].set_title("Perspective Tilt (0%→12%): Volume $z_{vol}$ R@1 (%)")
        axes[2].set_xlabel("Top-Down Perspective Tilt (%)")
        axes[2].set_ylabel("Volume $z_{vol}$ R@1 (%)")
        axes[2].set_xticks(xs_ti)
        axes[2].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(figs / "v4_geometry_diagnostics.png", dpi=180)
        plt.close()
        print(f"Saved {figs / 'v4_geometry_diagnostics.png'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/datadrive/haoyu/VolDec"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-queries", type=int, default=600)
    ap.add_argument("--skip-geom", action="store_true")
    ap.add_argument("--skip-hnsw", action="store_true")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    geom = None
    geom_p = args.root / "results" / "1k" / "metrics" / "v4" / "geometry_diagnostics_v4_1k.json"
    if not args.skip_geom:
        geom = run_geometry_diagnostics(args.root, device, args.max_queries)
    elif geom_p.exists():
        geom = json.loads(geom_p.read_text(encoding="utf-8"))

    if not args.skip_hnsw:
        run_hnsw_latency_and_zero_text_audit(args.root, device)

    make_v4_figures(args.root, geom)


if __name__ == "__main__":
    main()
