"""Evaluation Suite for Homologous SigLIP 2-384 Backbone Matrix.

1. Runs ±20% anisotropic stretch & 0%->12% perspective tilt diagnostics comparing:
     - b3p_forced_resize      (DINOv3 Forced-Resize baseline)
     - voldec_v4_jepa         (DINOv3 V5 pure-vision, homog=0.12)
     - s2_v4_full_no_homog    (SigLIP 2-384 Full, homog=0.0  — pure homog control!)
     - s2_v4_full             (SigLIP 2-384 Full, homog=0.12)
   -> results/1k/metrics/v4_siglip2/geometry_diagnostics_s2_v4_1k.json

2. Generates 3 publication-clean comparison figures (zero overlapping legends/titles):
     - results/1k/figures/s2_v4_ablation_and_backbone.png
     - results/1k/figures/s2_v4_stress_tests.png
     - results/1k/figures/s2_v4_homog_diagnostics.png
"""

import argparse
import csv
import json
from pathlib import Path
import sys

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
from voldec.models.voldec_v2 import VolDecNetV2
from voldec.models.voldec_v4 import VolDecNetV4
from voldec.models.voldec_v4_siglip2 import VolDecNetV4SigLIP2


class DiagDS(Dataset):
    def __init__(self, records, size=384, patch_size=16, stretch=0.0, tilt=0.0, force_resize=False, fill=(128, 128, 128), norm_mean=(0.5, 0.5, 0.5), norm_std=(0.5, 0.5, 0.5)):
        self.records, self.size, self.patch_size = records, size, patch_size
        self.stretch, self.tilt, self.force_resize, self.fill = stretch, tilt, force_resize, fill
        self.norm = make_normalize(mean=norm_mean, std=norm_std)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        im = Image.open(r["path"]).convert("RGB")
        if not r.get("is_catalog", False):
            if self.stretch != 0.0:
                im = apply_anisotropic_stretch(im, self.stretch)
            if self.tilt > 0.0:
                im = apply_perspective_tilt(im, self.tilt)
        xs = self.norm(im.resize((self.size, self.size), Image.BICUBIC))
        if self.force_resize:
            iv = tight_crop_catalog(im) if r.get("is_catalog", False) else im
            cv = iv.resize((self.size, self.size), Image.BICUBIC)
            g = self.size // self.patch_size
            gm = np.array([0.0, 0.5, 0.5, 1.0], dtype=np.float32)
            pm = np.ones((g, g), dtype=np.float32)
        else:
            cv, gm, pm = letterbox_with_meta(
                im, size=self.size, fill=self.fill, patch_size=self.patch_size,
                tight_white=bool(r.get("is_catalog", False)),
            )
        return xs, self.norm(cv), torch.from_numpy(pm), torch.from_numpy(gm)


@torch.inference_mode()
def encode_zvol(model, recs, device, stretch=0.0, tilt=0.0, force_resize=False, fill=(128, 128, 128), norm_mean=(0.5, 0.5, 0.5), norm_std=(0.5, 0.5, 0.5)):
    ds = DiagDS(recs, 384, model.patch_size, stretch, tilt, force_resize, fill, norm_mean, norm_std)
    dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=6, pin_memory=True)
    zv = []
    amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    for xs, xv, pm, gm in dl:
        with torch.amp.autocast("cuda", dtype=amp):
            out = model(xs.to(device), xv.to(device), pm.to(device), gm.to(device), x_detail=None)
        zv.append(out["z_vol"].float().cpu().numpy())
    return np.concatenate(zv, 0)


def run_geom(root: Path, device, max_queries: int = 600):
    data_dir = root / "data" / "mvp1000"
    ckpt_root = root / "results" / "1k" / "checkpoints"
    out_dir = root / "results" / "1k" / "metrics" / "v4_siglip2"
    out_dir.mkdir(parents=True, exist_ok=True)
    dino_bb = str(root / "models" / "Cat2Real-DINOv3-384")
    s2_bb = str(root / "models" / "siglip2-base-patch16-384")
    s2l_bb = str(root / "models" / "siglip2-large-patch16-384")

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
        ("b3p_forced_resize", "v2", ckpt_root / "b3p_1k_forced_resize" / "best.pt", True, (255, 255, 255), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ("voldec_v4_jepa", "v4_dino", ckpt_root / "voldec_v4_jepa" / "best.pt", False, (128, 128, 128), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ("s2_v4_full_no_homog", "v4_s2", ckpt_root / "s2_v4_full_no_homog" / "best.pt", False, (128, 128, 128), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ("s2_v4_full", "v4_s2", ckpt_root / "s2_v4_full" / "best.pt", False, (128, 128, 128), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ("s2l_v4_full", "v4_s2l", ckpt_root / "s2l_v4_full" / "best.pt", False, (128, 128, 128), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ]
    specs = [s for s in specs if s[2].exists()]

    stretch_factors = [-0.20, -0.10, 0.0, 0.10, 0.20]
    tilt_factors = [0.0, 0.04, 0.08, 0.12]
    results = {"stretch_factors": stretch_factors, "tilt_factors": tilt_factors, "n_queries": len(q_recs), "models": {}}

    for name, kind, ckpt_p, fr, fill, nm, ns in specs:
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        ca = ck.get("args", {})
        if kind == "v4_s2":
            model = VolDecNetV4SigLIP2(backbone_name=s2_bb, ar_alpha=float(ca.get("ar_alpha", 0.10)), use_ar_meta=True).to(device)
        elif kind == "v4_s2l":
            model = VolDecNetV4SigLIP2(backbone_name=s2l_bb, ar_alpha=float(ca.get("ar_alpha", 0.10)), use_ar_meta=True).to(device)
        elif kind == "v4_dino":
            model = VolDecNetV4(backbone_name=dino_bb, ar_alpha=float(ca.get("ar_alpha", 0.10)), use_ar_meta=True).to(device)
        else:
            model = VolDecNetV2(backbone_name=dino_bb, use_ar_meta=not fr, geo_res_scale=float(ca.get("geo_res_scale", 0.65))).to(device)
        model.load_trainable_state_dict(ck["trainable"])
        model.eval()
        print(f"=== Diagnosing {name} ({kind}) ===", flush=True)
        gv = encode_zvol(model, g_recs, device, 0.0, 0.0, fr, fill, nm, ns)

        st_sim, st_r1 = [], []
        for f in stretch_factors:
            qv = encode_zvol(model, q_recs, device, stretch=f, tilt=0.0, force_resize=fr, fill=fill, norm_mean=nm, norm_std=ns)
            sv = qv @ gv.T
            st_sim.append(round(float(sv[np.arange(len(gt)), gt].mean()), 4))
            st_r1.append(round(float(np.mean(np.argmax(sv, axis=1) == gt)) * 100.0, 2))
            print(f"  stretch={f:+.2f} | sim={st_sim[-1]:.4f} | R@1={st_r1[-1]:.2f}%", flush=True)

        ti_sim, ti_r1 = [], []
        for t in tilt_factors:
            qv = encode_zvol(model, q_recs, device, stretch=0.0, tilt=t, force_resize=fr, fill=fill, norm_mean=nm, norm_std=ns)
            sv = qv @ gv.T
            ti_sim.append(round(float(sv[np.arange(len(gt)), gt].mean()), 4))
            ti_r1.append(round(float(np.mean(np.argmax(sv, axis=1) == gt)) * 100.0, 2))
            print(f"  tilt={t:.2f}     | sim={ti_sim[-1]:.4f} | R@1={ti_r1[-1]:.2f}%", flush=True)

        results["models"][name] = {
            "stretch_sim": st_sim, "stretch_r1": st_r1,
            "stretch_sim_drop_m20": round(st_sim[2] - st_sim[0], 4),
            "stretch_sim_drop_p20": round(st_sim[2] - st_sim[4], 4),
            "tilt_sim": ti_sim, "tilt_r1": ti_r1,
            "tilt_sim_drop_12": round(ti_sim[0] - ti_sim[-1], 4),
            "tilt_r1_drop_12": round(ti_r1[0] - ti_r1[-1], 2),
        }
        del model
        torch.cuda.empty_cache()

    if "b3p_forced_resize" in results["models"]:
        base_d = max(1e-4, abs(results["models"]["b3p_forced_resize"]["stretch_sim_drop_m20"]))
        for d in results["models"].values():
            d["sensitivity_ratio_vs_b3p"] = round(abs(d["stretch_sim_drop_m20"]) / base_d, 2)

    out_json = out_dir / "geometry_diagnostics_s2_v4_1k.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_json}")
    return results


def load_j(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def make_figs(root: Path, geom: dict | None):
    m1k = root / "results" / "1k" / "metrics"
    md = m1k / "v4"
    ms = m1k / "v4_siglip2"
    figs = root / "results" / "1k" / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    # 0. Zero-Shot Starting-Point Comparison (Seen-1K & Unseen-40)
    zs_seen = [
        ("DINOv2-S/14\n(Resize 224)", load_j(m1k / "b2_1k_dinov2_zeroshot.json")),
        ("Vanilla DINOv3\n(Resize, CLS)", load_j(ms / "zs_dinov3_vanilla_384_resize.json")),
        ("Vanilla DINOv3\n(LB-G128, CLS)", load_j(ms / "zs_dinov3_vanilla_384_letterbox_g128.json")),
        ("SigLIP2-Base\n(Resize 384)", load_j(ms / "zs_siglip2_384_resize.json")),
        ("SigLIP2-Base\n(LB-G128)", load_j(ms / "zs_siglip2_384_letterbox.json")),
        ("SigLIP2-Large\n(Resize 384)", load_j(ms / "zs_siglip2_large_384_resize.json")),
        ("SigLIP2-Large\n(LB-G128)", load_j(ms / "zs_siglip2_large_384_letterbox.json")),
        ("Cat2Real-DINOv3\n(Resize 384)", load_j(m1k / "b1_1k_cat2real_resize.json")),
        ("Cat2Real-DINOv3\n(LB-W255)", load_j(m1k / "b1_1k_cat2real_letterbox.json")),
    ]
    zs_seen = [(l, d) for l, d in zs_seen if d is not None]
    zs_un = [
        ("Vanilla DINOv3\n(LB-G128, CLS)", load_j(ms / "stress" / "unseen1k_zs_dinov3_vanilla_384_letterbox_g128.json")),
        ("SigLIP2-Base\n(LB-G128)", load_j(ms / "stress" / "unseen1k_zs_siglip2_384_letterbox.json")),
        ("SigLIP2-Large\n(Resize 384)", load_j(ms / "stress" / "unseen1k_zs_siglip2_large_384_resize.json")),
        ("SigLIP2-Large\n(LB-G128)", load_j(ms / "stress" / "unseen1k_zs_siglip2_large_384_letterbox.json")),
        ("Cat2Real-DINOv3\n(LB-W255)", load_j(m1k / "stress" / "unseen1k_b1_letterbox.json")),
    ]
    zs_un = [(l, d) for l, d in zs_un if d is not None]
    if zs_seen and zs_un:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.6, 6.0), gridspec_kw={"width_ratios": [1.45, 1.0]})
        xz = np.arange(len(zs_seen)); wz = 0.21
        bo = ax1.bar(xz - 1.5 * wz, [d["overall"]["R@1"] for _, d in zs_seen], wz, label="Overall R@1", color="#2ca02c", alpha=0.9)
        ax1.bar(xz - 0.5 * wz, [d["flavor"]["R@1"] for _, d in zs_seen], wz, label="Flavor-250 R@1", color="#1f77b4", alpha=0.9)
        bv = ax1.bar(xz + 0.5 * wz, [d["volume"]["R@1"] for _, d in zs_seen], wz, label="Volume-250 R@1", color="#d62728", alpha=0.92)
        ax1.bar(xz + 1.5 * wz, [d["volume_type_microtext"]["R@1"] for _, d in zs_seen], wz, label="MicroText R@1", color="#ff7f0e", alpha=0.88)
        for rect in bo:
            h = rect.get_height()
            ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0, color="#145214", fontweight="bold")
        for rect in bv:
            h = rect.get_height()
            ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0, color="#8b0000", fontweight="bold")
        ax1.set_xticks(xz); ax1.set_xticklabels([l for l, _ in zs_seen], fontsize=7.3)
        ax1.set_ylim(0, 102)
        ax1.set_ylabel("Zero-Shot R@1 (%)")
        ax1.set_title("Zero-Shot Starting Point: Vanilla DINOv3-L/16 vs SigLIP 2-Base vs Cat2Real\n(Seen-1K, 8,559 Queries vs 1,000 Catalog)", pad=34)
        ax1.grid(axis="y", alpha=0.25)
        ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, fontsize=7.4, frameon=False)

        xu = np.arange(len(zs_un)); wu = 0.24
        buo = ax2.bar(xu - wu, [d["overall"]["R@1"] for _, d in zs_un], wu, label="Overall (n=1,087)", color="#2ca02c", alpha=0.9)
        ax2.bar(xu, [d["flavor"]["R@1"] for _, d in zs_un], wu, label="Unseen Flavor (n=534)", color="#1f77b4", alpha=0.9)
        buv = ax2.bar(xu + wu, [d["volume"]["R@1"] for _, d in zs_un], wu, label="Unseen Volume (n=553)", color="#d62728", alpha=0.92)
        for rect in buo:
            h = rect.get_height()
            ax2.text(rect.get_x() + rect.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2, color="#145214", fontweight="bold")
        for rect in buv:
            h = rect.get_height()
            ax2.text(rect.get_x() + rect.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2, color="#8b0000", fontweight="bold")
        ax2.set_xticks(xu); ax2.set_xticklabels([l for l, _ in zs_un], fontsize=7.3)
        ax2.set_ylim(0, 102)
        ax2.set_ylabel("Zero-Shot R@1 (%)")
        ax2.set_title("Zero-Shot Starting Point on Unseen-40-Cluster\n(Untuned Pretraining vs Cat2Real Fine-Tuning)", pad=34)
        ax2.grid(axis="y", alpha=0.25)
        ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=7.4, frameon=False)
        plt.tight_layout()
        plt.savefig(figs / "s2_v4_zeroshot_starting_point.png", dpi=180)
        plt.close()
        print(f"Saved {figs / 's2_v4_zeroshot_starting_point.png'}")

    # 1. 2x2 Ablation & Backbone Comparison (Seen-1K)
    entries = [
        ("Vanilla DINOv3\n(ZS LB-G128)", load_j(ms / "zs_dinov3_vanilla_384_letterbox_g128.json")),
        ("S2-Base\n(ZS LB-G128)", load_j(ms / "zs_siglip2_384_letterbox.json")),
        ("S2-Large\n(ZS LB-G128)", load_j(ms / "zs_siglip2_large_384_letterbox.json")),
        ("S2-Base V4\nArch-Only", load_j(ms / "s2_v4_arch_only.json")),
        ("S2-Base V4\n+Text Only", load_j(ms / "s2_v4_text_only.json")),
        ("S2-Base V4\n+JEPA Only", load_j(ms / "s2_v4_jepa_only.json")),
        ("S2-Base V4\nFull", load_j(ms / "s2_v4_full.json")),
        ("S2-Large V4\nFull (Pure)", load_j(ms / "s2l_v4_full.json")),
        ("DINOv3 V4\n(Cross+JEPA)", load_j(md / "voldec_v4_full.json")),
        ("DINOv3 V5\n(Pure+JEPA)", load_j(md / "voldec_v4_jepa.json")),
    ]
    entries = [(l, d) for l, d in entries if d is not None]
    x = np.arange(len(entries)); w = 0.21
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 5.8), gridspec_kw={"width_ratios": [1.5, 1.0]})
    ax1.bar(x - 1.5 * w, [d["overall"]["R@1"] for _, d in entries], w, label="Overall R@1", color="#2ca02c", alpha=0.9)
    ax1.bar(x - 0.5 * w, [d["flavor"]["R@1"] for _, d in entries], w, label="Flavor-250 R@1", color="#1f77b4", alpha=0.9)
    bv = ax1.bar(x + 0.5 * w, [d["volume"]["R@1"] for _, d in entries], w, label="Volume-250 R@1", color="#d62728", alpha=0.92)
    ax1.bar(x + 1.5 * w, [d["volume_type_microtext"]["R@1"] for _, d in entries], w, label="MicroText R@1", color="#ff7f0e", alpha=0.88)
    for rect in bv:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=7.4, color="#8b0000", fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels([l for l, _ in entries], fontsize=7.6)
    lo = max(0, min(d["volume_type_microtext"]["R@1"] for _, d in entries) - 8)
    ax1.set_ylim(lo, 104)
    ax1.set_ylabel("Retrieval Accuracy R@1 (%)")
    ax1.set_title("Homologous SigLIP 2-384 (2×2 + Homog) vs Cat2Real-DINOv3-384\n(Seen-1K, 8,559 Queries vs 1,000 Catalog)", pad=32)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, fontsize=7.4, frameon=False)

    tsr = [d["volume"]["TSR"] for _, d in entries]
    bt = ax2.bar(x, tsr, 0.58, color=["#bcbd22", "#7f7f7f", "#e377c2", "#9467bd", "#1f77b4", "#17becf", "#ff7f0e", "#d62728", "#2ca02c", "#8c564b"][:len(x)])
    for rect in bt:
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 0.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels([l for l, _ in entries], fontsize=7.1, rotation=22, ha="right")
    ax2.set_ylim(0, max(tsr) + 5)
    ax2.set_ylabel("Volume-250 TSR (%) ↓")
    ax2.set_title("Volume Twin Substitution Rate (TSR ↓)", pad=14)
    ax2.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(figs / "s2_v4_ablation_and_backbone.png", dpi=180)
    plt.close()
    print(f"Saved {figs / 's2_v4_ablation_and_backbone.png'}")

    # 2. Stress Tests (1-Shot-1K & Unseen-40)
    os_e = [
        ("S2-Base V4\nJEPA-Only", load_j(ms / "stress" / "cs1_1k_s2_v4_jepa_only.json")),
        ("S2-Base V4\nFull", load_j(ms / "stress" / "cs1_1k_s2_v4_full.json")),
        ("S2-Large V4\nFull", load_j(ms / "stress" / "cs1_1k_s2l_v4_full.json")),
        ("DINOv3 V4\n(Cross+JEPA)", load_j(md / "stress" / "cs1_1k_voldec_v4_nodiff.json")),
        ("DINOv3 V5\n(Pure+JEPA)", load_j(md / "stress" / "cs1_1k_voldec_v4_jepa.json")),
    ]
    os_e = [(l, d) for l, d in os_e if d is not None]
    un_e = [
        ("Vanilla DINOv3\n(ZS LB-G128)", load_j(ms / "stress" / "unseen1k_zs_dinov3_vanilla_384_letterbox_g128.json")),
        ("S2-Base\n(ZS LB-G128)", load_j(ms / "stress" / "unseen1k_zs_siglip2_384_letterbox.json")),
        ("S2-Large\n(ZS LB-G128)", load_j(ms / "stress" / "unseen1k_zs_siglip2_large_384_letterbox.json")),
        ("S2-Base V4\nFull", load_j(ms / "stress" / "unseen1k_s2_v4_full.json")),
        ("S2-Large V4\nFull", load_j(ms / "stress" / "unseen1k_s2l_v4_full.json")),
        ("Cat2Real-DINOv3\n(ZS LB-W255)", load_j(m1k / "stress" / "unseen1k_b1_letterbox.json")),
        ("DINOv3 V5\n(Pure+JEPA)", load_j(md / "stress" / "unseen1k_voldec_v4_jepa.json")),
    ]
    un_e = [(l, d) for l, d in un_e if d is not None]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 5.7), gridspec_kw={"width_ratios": [1.0, 1.25]})
    x1 = np.arange(len(os_e)); w1 = 0.20
    ax1.bar(x1 - 1.5 * w1, [d["overall"]["R@1"] for _, d in os_e], w1, label="Overall R@1", color="#2ca02c", alpha=0.9)
    ax1.bar(x1 - 0.5 * w1, [d["flavor"]["R@1"] for _, d in os_e], w1, label="Flavor-250 R@1", color="#1f77b4", alpha=0.9)
    b1v = ax1.bar(x1 + 0.5 * w1, [d["volume"]["R@1"] for _, d in os_e], w1, label="Volume-250 R@1", color="#d62728", alpha=0.92)
    ax1.bar(x1 + 1.5 * w1, [d["volume_type_microtext"]["R@1"] for _, d in os_e], w1, label="MicroText R@1", color="#ff7f0e", alpha=0.88)
    for rect in b1v:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6, color="#8b0000", fontweight="bold")
    ax1.set_xticks(x1); ax1.set_xticklabels([l for l, _ in os_e], fontsize=8.0)
    lo1 = max(0, min(d["volume_type_microtext"]["R@1"] for _, d in os_e) - 10)
    ax1.set_ylim(lo1, 102)
    ax1.set_ylabel("Retrieval Accuracy R@1 (%)")
    ax1.set_title("1-Shot-1K: Homologous SigLIP 2-384 vs DINOv3-384", pad=32)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, fontsize=7.2, frameon=False)

    x2 = np.arange(len(un_e)); w2 = 0.24
    ax2.bar(x2 - w2, [d["overall"]["R@1"] for _, d in un_e], w2, label="Overall R@1 (n=1,087)", color="#2ca02c", alpha=0.9)
    ax2.bar(x2, [d["flavor"]["R@1"] for _, d in un_e], w2, label="Unseen Flavor (n=534)", color="#1f77b4", alpha=0.9)
    b2v = ax2.bar(x2 + w2, [d["volume"]["R@1"] for _, d in un_e], w2, label="Unseen Volume (n=553)", color="#d62728", alpha=0.92)
    for rect in b2v:
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5, color="#8b0000", fontweight="bold")
    ax2.set_xticks(x2); ax2.set_xticklabels([l for l, _ in un_e], fontsize=7.7)
    lo2 = max(0, min(d["volume"]["R@1"] for _, d in un_e) - 10)
    ax2.set_ylim(lo2, 98)
    ax2.set_ylabel("Retrieval Accuracy R@1 (%)")
    ax2.set_title("Unseen-40-Cluster: Homologous SigLIP 2-384 vs DINOv3-384", pad=32)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=7.4, frameon=False)
    plt.tight_layout()
    plt.savefig(figs / "s2_v4_stress_tests.png", dpi=180)
    plt.close()
    print(f"Saved {figs / 's2_v4_stress_tests.png'}")

    # 3. Homog Diagnostics Figure
    if geom is not None:
        pal = {
            "b3p_forced_resize": ("#7f7f7f", "^:", "B3' Forced-Resize"),
            "voldec_v4_jepa": ("#2ca02c", "D-.", "DINOv3 V5 (homog=0.12)"),
            "s2_v4_full_no_homog": ("#1f77b4", "s--", "S2-Base V4 (homog=0.0)"),
            "s2_v4_full": ("#ff7f0e", "o-", "S2-Base V4 (homog=0.12)"),
            "s2l_v4_full": ("#d62728", "P-", "S2-Large V4 (homog=0.12)"),
        }
        xs_st = [int(round(f * 100)) for f in geom["stretch_factors"]]
        xs_ti = [int(round(t * 100)) for t in geom["tilt_factors"]]
        fig, axes = plt.subplots(1, 3, figsize=(17.0, 6.2))
        for name, d in geom["models"].items():
            col, sty, lbl = pal[name]
            rt = d.get("sensitivity_ratio_vs_b3p", 1.0)
            axes[0].plot(xs_st, [v - d["stretch_sim"][2] for v in d["stretch_sim"]], sty, color=col, lw=2.2, label=f"{lbl} ({rt:.1f}×)")
            axes[1].plot(xs_ti, [v - d["tilt_sim"][0] for v in d["tilt_sim"]], sty, color=col, lw=2.2, label=f"{lbl} (Δ12%={-d['tilt_sim_drop_12']:.4f})")
            axes[2].plot(xs_ti, d["tilt_r1"], sty, color=col, lw=2.2, label=f"{lbl} (Δ12%={-d['tilt_r1_drop_12']:.2f} pp)")
        axes[0].axvline(0, color="#ccc", ls="--", lw=1); axes[0].axhline(0, color="#ddd", lw=0.8)
        axes[0].set_title("±20% Stretch: Δ Cosine Sim", pad=70); axes[0].set_xlabel("Width Stretch (%)"); axes[0].set_ylabel("Δ Cosine Sim vs 0%"); axes[0].set_xticks(xs_st); axes[0].grid(alpha=0.28)
        axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=1, fontsize=7.2, frameon=False)
        axes[1].set_title("0%→12% Tilt: Δ Cosine Sim", pad=70); axes[1].set_xlabel("Perspective Tilt (%)"); axes[1].set_ylabel("Δ Cosine Sim vs 0%"); axes[1].set_xticks(xs_ti); axes[1].grid(alpha=0.28)
        axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=1, fontsize=7.2, frameon=False)
        axes[2].set_title("0%→12% Tilt: Volume $z_{vol}$ R@1", pad=70); axes[2].set_xlabel("Perspective Tilt (%)"); axes[2].set_ylabel("Volume $z_{vol}$ R@1 (%)"); axes[2].set_xticks(xs_ti); axes[2].grid(alpha=0.28)
        axes[2].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=1, fontsize=7.2, frameon=False)
        plt.tight_layout()
        plt.savefig(figs / "s2_v4_homog_diagnostics.png", dpi=180)
        plt.close()
        print(f"Saved {figs / 's2_v4_homog_diagnostics.png'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/datadrive/haoyu/VolDec"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-queries", type=int, default=600)
    ap.add_argument("--skip-geom", action="store_true")
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    geom = None
    gp = args.root / "results" / "1k" / "metrics" / "v4_siglip2" / "geometry_diagnostics_s2_v4_1k.json"
    if not args.skip_geom:
        geom = run_geom(args.root, device, args.max_queries)
    elif gp.exists():
        geom = json.loads(gp.read_text(encoding="utf-8"))
    make_figs(args.root, geom)


if __name__ == "__main__":
    main()
