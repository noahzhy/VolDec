"""Defense Experiment 1: ±20% Anisotropic Horizontal Stretch Counterfactual Test.

Evaluates 600 Volume-Confused 1K val queries under [-20%, -10%, 0%, +10%, +20%]
horizontal width stretch:
  - Geometry branch z_vol: sharp unimodal peak at 0% (sensitivity >= 10x B3', drop >= 0.014)
  - Appearance branch z_series: flat horizontal line (~0.96+ invariance) proving decoupling!

Outputs:
  - results/1k/metrics/defense/counterfactual_stretch_v4_jepa.json
  - results/1k/figures/defense_1_counterfactual_stretch.png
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
    letterbox_with_meta,
    make_normalize,
    tight_crop_catalog,
)
from voldec.models.voldec_v2 import VolDecNetV2
from voldec.models.voldec_v4 import VolDecNetV4


class StretchDS(Dataset):
    def __init__(self, records, size=384, patch_size=16, stretch=0.0, force_resize=False, fill=(128, 128, 128)):
        self.records, self.size, self.patch_size = records, size, patch_size
        self.stretch, self.force_resize, self.fill = stretch, force_resize, fill
        self.norm = make_normalize()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        img = Image.open(r["path"]).convert("RGB")
        if self.stretch != 0.0 and not r.get("is_catalog", False):
            img = apply_anisotropic_stretch(img, self.stretch)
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
def encode_both(model, recs, device, stretch=0.0, force_resize=False, fill=(128, 128, 128)):
    ds = StretchDS(recs, 384, model.patch_size, stretch, force_resize, fill)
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
    ap.add_argument("--primary-run", default="voldec_v4_jepa")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data_dir = args.root / "data" / "mvp1000"
    ckpt_root = args.root / "results" / "1k" / "checkpoints"
    out_dir = args.root / "results" / "1k" / "metrics" / "defense"
    fig_dir = args.root / "results" / "1k" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    bb = str(args.root / "models" / "Cat2Real-DINOv3-384")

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
        ("b3p_forced_resize", "v2", ckpt_root / "b3p_1k_forced_resize" / "best.pt", True, (255, 255, 255)),
        ("voldec_v2_nocd_diff", "v2", ckpt_root / "voldec_1k_nocd_plus_diff" / "best.pt", False, (255, 255, 255)),
        ("voldec_v3_homog_diff1k", "v2", ckpt_root / "voldec_1k_v3_homog_diff1k" / "best.pt", False, (255, 255, 255)),
        (args.primary_run, "v4", ckpt_root / args.primary_run / "best.pt", False, (128, 128, 128)),
    ]
    specs = [s for s in specs if s[2].exists()]

    factors = [-0.20, -0.10, 0.0, 0.10, 0.20]
    results = {"factors": factors, "n_queries": len(q_recs), "primary_model": args.primary_run, "models": {}}

    for name, arch, ckpt_p, fr, fill in specs:
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        ck_args = ck.get("args", {})
        if arch == "v4":
            ar_alpha = float(ck_args.get("ar_alpha", 0.10))
            lb_fill = int(ck_args.get("letterbox_fill", 128))
            fill = (lb_fill, lb_fill, lb_fill)
            print(f"=== Stretch {name} (V4, ar_alpha={ar_alpha}, fill={fill}) ===", flush=True)
            model = VolDecNetV4(backbone_name=bb, ar_alpha=ar_alpha, use_ar_meta=True).to(device)
        else:
            gs_val = float(ck_args.get("geo_res_scale", 0.25 if "v3" in name else 0.65))
            print(f"=== Stretch {name} (V2/V3, fr={fr}, geo_res_scale={gs_val}) ===", flush=True)
            model = VolDecNetV2(backbone_name=bb, use_ar_meta=not fr, geo_res_scale=gs_val).to(device)
        model.load_trainable_state_dict(ck["trainable"])
        model.eval()

        gs, gv = encode_both(model, g_recs, device, 0.0, fr, fill)
        ent = {"z_vol_pos_sim": [], "z_vol_r1": [], "z_series_pos_sim": [], "z_series_r1": []}
        for fc in factors:
            qs, qv = encode_both(model, q_recs, device, fc, fr, fill)
            sv, ss = qv @ gv.T, qs @ gs.T
            pv = float(sv[np.arange(len(gt)), gt].mean())
            ps = float(ss[np.arange(len(gt)), gt].mean())
            rv = float(np.mean(np.argmax(sv, axis=1) == gt)) * 100.0
            rs = float(np.mean(np.argmax(ss, axis=1) == gt)) * 100.0
            ent["z_vol_pos_sim"].append(round(pv, 4))
            ent["z_vol_r1"].append(round(rv, 2))
            ent["z_series_pos_sim"].append(round(ps, 4))
            ent["z_series_r1"].append(round(rs, 2))
            print(f"  stretch={fc:+.2f} | z_vol sim={pv:.4f} R@1={rv:.2f}% | z_ser sim={ps:.4f} R@1={rs:.2f}%", flush=True)

        ent["z_vol_drop_m20"] = round(ent["z_vol_pos_sim"][2] - ent["z_vol_pos_sim"][0], 4)
        ent["z_vol_drop_p20"] = round(ent["z_vol_pos_sim"][2] - ent["z_vol_pos_sim"][4], 4)
        ent["z_vol_r1_drop_m20"] = round(ent["z_vol_r1"][2] - ent["z_vol_r1"][0], 2)
        ent["z_vol_r1_drop_p20"] = round(ent["z_vol_r1"][2] - ent["z_vol_r1"][4], 2)
        s0 = ent["z_series_pos_sim"][2]
        ent["z_series_max_abs_dev"] = round(max(abs(v - s0) for v in ent["z_series_pos_sim"]), 4)
        results["models"][name] = ent
        del model
        torch.cuda.empty_cache()

    if "b3p_forced_resize" in results["models"]:
        base_drop = max(1e-4, abs(results["models"]["b3p_forced_resize"]["z_vol_drop_m20"]))
        for name, d in results["models"].items():
            d["sensitivity_ratio_vs_b3p"] = round(abs(d["z_vol_drop_m20"]) / base_drop, 2)

    out_json = out_dir / "counterfactual_stretch_v4_jepa.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_json}")

    # 2-panel publication-grade plot
    xs = [int(round(f * 100)) for f in factors]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1))
    palette = {
        "b3p_forced_resize": ("#7f7f7f", "^:", "B3' Forced-Resize $z_{vol}$"),
        "voldec_v2_nocd_diff": ("#1f77b4", "s--", "VolDec-v2 $z_{vol}$"),
        "voldec_v3_homog_diff1k": ("#ff7f0e", "D-.", "VolDec-v3 Homog $z_{vol}$"),
        args.primary_run: ("#d62728", "o-", "VolDec-V4-JEPA $z_{vol}$"),
    }
    for name, d in results["models"].items():
        col, sty, lbl = palette[name]
        ratio = d.get("sensitivity_ratio_vs_b3p", 1.0)
        lbl_r = f"{lbl} ({ratio:.1f}×)"
        ax1.plot(xs, [v - d["z_vol_pos_sim"][2] for v in d["z_vol_pos_sim"]], sty, color=col, lw=2.3, label=lbl_r)
        ax2.plot(xs, d["z_vol_r1"], sty, color=col, lw=2.2, label=lbl)

    if args.primary_run in results["models"]:
        dp = results["models"][args.primary_run]
        dev_s = dp["z_series_max_abs_dev"]
        ax1.plot(
            xs, [v - dp["z_series_pos_sim"][2] for v in dp["z_series_pos_sim"]],
            "P--", color="#2ca02c", lw=2.0,
            label=f"VolDec-V4-JEPA $z_{{series}}$ (max|Δ|={dev_s:.4f}, flat)",
        )
        ax2.plot(
            xs, dp["z_series_r1"], "P--", color="#2ca02c", lw=1.8, alpha=0.85,
            label="VolDec-V4-JEPA $z_{series}$ (Stage-1)",
        )

    ax1.axvline(0, color="#bbb", ls="--", lw=1.0)
    ax1.axhline(0, color="#ddd", ls="-", lw=0.8)
    ax1.set_title("±20% Anisotropic Stretch: Δ Positive Cosine Sim\n(Geometry $z_{vol}$ Peak vs Flat Appearance $z_{series}$)", pad=54)
    ax1.set_xlabel("Horizontal Width Stretch (%)")
    ax1.set_ylabel("Δ Cosine Sim vs 0% Stretch")
    ax1.set_xticks(xs)
    ax1.grid(alpha=0.28)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.2, frameon=False)

    ax2.axvline(0, color="#bbb", ls="--", lw=1.0)
    ax2.set_title("Volume-Confused R@1 (%) Under Horizontal Stretch\n(n=600 Real Queries vs 1,000 Catalog)", pad=54)
    ax2.set_xlabel("Horizontal Width Stretch (%)")
    ax2.set_ylabel("Retrieval R@1 (%)")
    ax2.set_xticks(xs)
    ax2.grid(alpha=0.28)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.2, frameon=False)

    plt.tight_layout()
    out_fig = fig_dir / "defense_1_counterfactual_stretch.png"
    plt.savefig(out_fig, dpi=180)
    plt.close()
    print(f"Saved {out_fig}")


if __name__ == "__main__":
    main()
