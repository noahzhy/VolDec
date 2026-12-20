"""Upgraded Geometry & Perspective Diagnostics for VolDec-1K (v3 Homography Jitter vs v2 vs B3').

Evaluates 600 Volume-Confused val queries on two complementary axes:
1. Counterfactual Anisotropic Stretch (-20%, -10%, 0%, +10%, +20% horizontal width):
   Tests whether z_vol actually encodes physical aspect ratio (unlike Forced-Resize B3').
2. Perspective-Tilt Robustness (0%, 4%, 8%, 12% top-down trapezoid warp):
   Tests whether Homography Jitter training makes z_vol invariant to realistic camera tilt
   while keeping bottle/cap/body physical proportions accurate!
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


class DiagDS(Dataset):
    def __init__(self, records, size=384, patch_size=16, stretch=0.0, tilt=0.0, force_resize=False):
        self.records, self.size, self.patch_size = records, size, patch_size
        self.stretch, self.tilt, self.force_resize = stretch, tilt, force_resize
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
            cv, gm, pm = letterbox_with_meta(img, size=self.size, patch_size=self.patch_size, tight_white=bool(r.get("is_catalog", False)))
        return xs, self.norm(cv), torch.from_numpy(pm), torch.from_numpy(gm)


@torch.inference_mode()
def encode(model, recs, device, stretch=0.0, tilt=0.0, force_resize=False):
    ds = DiagDS(recs, 384, model.patch_size, stretch, tilt, force_resize)
    dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=6, pin_memory=True)
    zs, zv = [], []
    amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    for xs, xv, pm, gm in dl:
        with torch.amp.autocast("cuda", dtype=amp):
            out = model(xs.to(device), xv.to(device), pm.to(device), gm.to(device), x_detail=None)
        zs.append(out["z_series"].float().cpu().numpy())
        zv.append(out["z_vol"].float().cpu().numpy())
    return np.concatenate(zs, 0), np.concatenate(zv, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/datadrive/haoyu/VolDec"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-queries", type=int, default=600)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data_dir = args.root / "data" / "mvp1000"
    ckpt_root = args.root / "results" / "1k" / "checkpoints"
    with open(data_dir / "skus.csv", encoding="utf-8") as f:
        skus = list(csv.DictReader(f))
    with open(data_dir / "val_crops.csv", encoding="utf-8") as f:
        va = list(csv.DictReader(f))
    va_vol = [r for r in va if r["slice"] == "volume"][: args.max_queries]

    g_recs = [{"path": s["primary_catalog_path"], "sku_id": s["sku_id"], "is_catalog": True} for s in skus]
    s2i = {s["sku_id"]: i for i, s in enumerate(skus)}
    q_recs = [{"path": r["local_path"], "sku_id": r["product_id"], "is_catalog": False} for r in va_vol]
    gt = np.array([s2i[r["sku_id"]] for r in q_recs])

    specs = [
        ("b3p_forced_resize", ckpt_root / "b3p_1k_forced_resize" / "best.pt", True, 0.65),
        ("voldec_v2_nocd_diff", ckpt_root / "voldec_1k_nocd_plus_diff" / "best.pt", False, 0.65),
        ("voldec_v3_homog_diff1k", ckpt_root / "voldec_1k_v3_homog_diff1k" / "best.pt", False, 0.25),
    ]
    specs = [s for s in specs if s[1].exists()]

    stretch_factors = [-0.20, -0.10, 0.0, 0.10, 0.20]
    tilt_factors = [0.0, 0.04, 0.08, 0.12]
    results = {"stretch_factors": stretch_factors, "tilt_factors": tilt_factors, "n_queries": len(q_recs), "models": {}}
    bb = str(args.root / "models" / "Cat2Real-DINOv3-384")

    for name, ckpt_p, fr, default_gs in specs:
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        gs_val = float(ck.get("args", {}).get("geo_res_scale", default_gs))
        print(f"=== Diagnosing {name} (force_resize={fr}, geo_res_scale={gs_val}) ===")
        model = VolDecNetV2(backbone_name=bb, use_ar_meta=not fr, geo_res_scale=gs_val).to(device)
        model.load_trainable_state_dict(ck["trainable"])
        model.eval()
        gs, gv = encode(model, g_recs, device, 0.0, 0.0, fr)

        st_sim, st_r1 = [], []
        for f in stretch_factors:
            _, qv = encode(model, q_recs, device, stretch=f, tilt=0.0, force_resize=fr)
            sv = qv @ gv.T
            st_sim.append(round(float(sv[np.arange(len(gt)), gt].mean()), 4))
            st_r1.append(round(float(np.mean(np.argmax(sv, axis=1) == gt)) * 100.0, 2))
            print(f"  stretch={f:+.2f} | sim={st_sim[-1]:.4f} | R@1={st_r1[-1]:.2f}%")

        ti_sim, ti_r1 = [], []
        for t in tilt_factors:
            _, qv = encode(model, q_recs, device, stretch=0.0, tilt=t, force_resize=fr)
            sv = qv @ gv.T
            ti_sim.append(round(float(sv[np.arange(len(gt)), gt].mean()), 4))
            ti_r1.append(round(float(np.mean(np.argmax(sv, axis=1) == gt)) * 100.0, 2))
            print(f"  tilt={t:.2f}     | sim={ti_sim[-1]:.4f} | R@1={ti_r1[-1]:.2f}%")

        results["models"][name] = {
            "stretch_sim": st_sim, "stretch_r1": st_r1,
            "stretch_sim_drop_m20": round(st_sim[2] - st_sim[0], 4),
            "stretch_r1_drop_m20": round(st_r1[2] - st_r1[0], 2),
            "tilt_sim": ti_sim, "tilt_r1": ti_r1,
            "tilt_sim_drop_12": round(ti_sim[0] - ti_sim[-1], 4),
            "tilt_r1_drop_12": round(ti_r1[0] - ti_r1[-1], 2),
        }
        del model
        torch.cuda.empty_cache()

    out_json = args.root / "results" / "1k" / "metrics" / "geometry_diagnostics_v3_1k.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Plot 2x2 diagnostic grid
    colors = {"b3p_forced_resize": "#7f7f7f", "voldec_v2_nocd_diff": "#1f77b4", "voldec_v3_homog_diff1k": "#d62728"}
    styles = {"b3p_forced_resize": "^:", "voldec_v2_nocd_diff": "s--", "voldec_v3_homog_diff1k": "o-"}
    labels = {
        "b3p_forced_resize": "B3' Forced-Resize $z_{vol}$",
        "voldec_v2_nocd_diff": "VolDec-v2 (Letterbox, no Homog) $z_{vol}$",
        "voldec_v3_homog_diff1k": "VolDec-v3 (Letterbox + Homog Jitter) $z_{vol}$",
    }

    xs_st = [int(round(f * 100)) for f in stretch_factors]
    xs_ti = [int(round(t * 100)) for t in tilt_factors]
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.5))
    for name, d in results["models"].items():
        axes[0].plot(xs_st, d["stretch_sim"], styles[name], color=colors[name], lw=2.2, label=labels[name])
        axes[1].plot(xs_ti, [v - d["tilt_sim"][0] for v in d["tilt_sim"]], styles[name], color=colors[name], lw=2.2, label=labels[name])
        axes[2].plot(xs_ti, d["tilt_r1"], styles[name], color=colors[name], lw=2.2, label=labels[name])

    axes[0].axvline(0, color="#ccc", ls="--", lw=1)
    axes[0].set_title("Anisotropic Stretch: Positive Cosine Sim")
    axes[0].set_xlabel("Horizontal Width Stretch (%)")
    axes[0].set_ylabel("Mean Positive Cosine Sim")
    axes[0].set_xticks(xs_st)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=7.6)

    axes[1].set_title("Perspective-Tilt Robustness: Relative Sim Drop")
    axes[1].set_xlabel("Top-Down Perspective Tilt (%)")
    axes[1].set_ylabel("Δ Cosine Sim vs 0% Tilt (↑ more robust)")
    axes[1].set_xticks(xs_ti)
    axes[1].grid(alpha=0.3)

    axes[2].set_title("Perspective-Tilt Robustness: Volume R@1 (%)")
    axes[2].set_xlabel("Top-Down Perspective Tilt (%)")
    axes[2].set_ylabel("Volume $z_{vol}$ R@1 (%)")
    axes[2].set_xticks(xs_ti)
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    out_fig = args.root / "results" / "1k" / "figures" / "geometry_diagnostics_v3_1k.png"
    plt.savefig(out_fig, dpi=180)
    print(f"Saved {out_fig}")


if __name__ == "__main__":
    main()
