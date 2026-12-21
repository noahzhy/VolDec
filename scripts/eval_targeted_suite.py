"""Audit, Geometry Stress & Plotting Suite for VolDec-V4 Targeted Upgrades.

Covers all 9 runs in results/1k/metrics/v4_targeted/stress/:
  - Unseen-40 (n=1,087):      vpg_unseen1k, frp_unseen1k, cmb_unseen1k (+ s_scale check)
  - Disjoint 800-base 0-Shot: vpg_base800_cs200, frp_base800_cs200, cmb_base800_cs200
  - 200-SKU 1-Shot (n=1,765): vpg_cs1_200, frp_cs1_200, cmb_cs1_200 (+ s_scale check)

Generates:
  - results/1k/metrics/v4_targeted/targeted_suite_audit.json
  - results/1k/figures/targeted_ablation_comparison.png
  - results/1k/figures/targeted_geometry.png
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
    compute_vol_geo_map,
    letterbox_with_meta,
    make_normalize,
)
from voldec.models.voldec_v4_siglip2 import VolDecNetV4SigLIP2

FORBIDDEN = (
    "siglip", "jepa", "text", "predictor", "diff", "unet",
    "taesd", "dec1", "dec2", "locca", "shelf", "app_dec", "appearance",
)
TARGETED_RUNS = (
    "vpg_unseen1k", "frp_unseen1k", "cmb_unseen1k",
    "vpg_base800_cs200", "frp_base800_cs200", "cmb_base800_cs200",
    "vpg_cs1_200", "frp_cs1_200", "cmb_cs1_200",
)


class StretchTiltGeoDS(Dataset):
    def __init__(self, records, size=384, patch_size=16, stretch=0.0, tilt=0.0, fill=(128, 128, 128), use_vgm=False):
        self.records = records
        self.size = size
        self.patch_size = patch_size
        self.stretch = stretch
        self.tilt = tilt
        self.fill = fill
        self.use_vgm = bool(use_vgm)
        self.norm = make_normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))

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
        cv, gm, pm, pxm = letterbox_with_meta(
            im, size=self.size, fill=self.fill, patch_size=self.patch_size,
            tight_white=bool(r.get("is_catalog", False)), return_pixel_mask=True,
        )
        vgm = compute_vol_geo_map(cv, pxm) if self.use_vgm else np.zeros((1,), dtype=np.float32)
        return xs, self.norm(cv), torch.from_numpy(pm), torch.from_numpy(gm), torch.from_numpy(vgm)


@torch.inference_mode()
def encode_zv_zs_geo(model, recs, device, stretch=0.0, tilt=0.0, use_vgm=False):
    ds = StretchTiltGeoDS(recs, 384, model.patch_size, stretch, tilt, (128, 128, 128), use_vgm=use_vgm)
    dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=6, pin_memory=True)
    zs, zv = [], []
    amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    for xs, xv, pm, gm, vgm in dl:
        vgm_in = vgm.to(device, non_blocking=True) if use_vgm else None
        with torch.amp.autocast("cuda", dtype=amp):
            out = model(xs.to(device), xv.to(device), pm.to(device), gm.to(device), x_detail=None, vol_geo_map=vgm_in)
        zs.append(out["z_series"].float().cpu().numpy())
        zv.append(out["z_vol"].float().cpu().numpy())
    return np.concatenate(zs, 0), np.concatenate(zv, 0)


def load_j(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/datadrive/haoyu/VolDec"))
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--max-queries", type=int, default=600)
    args = ap.parse_args()

    root = args.root
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data_dir = root / "data" / "mvp1000"
    ckpt_root = root / "results" / "1k" / "checkpoints"
    m_dir = root / "results" / "1k" / "metrics" / "v4_targeted"
    ms_dir = m_dir / "stress"
    bb = str(root / "models" / "siglip2-large-patch16-384")

    # 1. Purity audit
    print("=== 1. CHECKPOINT PURITY AUDIT ===")
    audit = {}
    for name in TARGETED_RUNS:
        cp = ckpt_root / name / "best.pt"
        if not cp.exists():
            print(f"  [MISSING] {name}")
            continue
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        keys = list(ck["trainable"].keys())
        bad = [k for k in keys if any(w in k.lower() for w in FORBIDDEN)]
        np_ = sum(v.numel() for v in ck["trainable"].values())
        assert len(bad) == 0, f"Forbidden keys in {name}: {bad}"
        jp = ms_dir / f"{name}.json"
        meta = json.loads(jp.read_text(encoding="utf-8")).get("meta", {}) if jp.exists() else {}
        audit[name] = {
            "n_keys": len(keys), "trainable_M": round(np_ / 1e6, 3), "forbidden": 0,
            "sec_per_epoch": meta.get("sec_per_epoch"), "peak_vram_gb": meta.get("peak_vram_gb"),
            "vol_pure_geo": bool(ck.get("args", {}).get("vol_pure_geo", False)),
            "lambda_replay": float(ck.get("args", {}).get("lambda_replay", 0.0)),
            "flavor_hue_protect": bool(ck.get("args", {}).get("flavor_hue_protect", False)),
            "lora_weight_decay": meta.get("lora_weight_decay"),
            "scale_prior_net_gain": meta.get("scale_prior_net_gain"),
        }
        print(
            f"  [OK] {name:20s}: keys={len(keys):3d}, params={np_/1e6:.3f}M, forbidden=0, "
            f"s/ep={meta.get('sec_per_epoch')}, vram={meta.get('peak_vram_gb')} GB, "
            f"s_scale_gain={meta.get('scale_prior_net_gain')}"
        )

    # 2. Geometry stress test (600 Volume val crops)
    print("\n=== 2. GEOMETRY STRESS CHECK (600 Volume val crops) ===")
    prev_g = json.loads((root / "results/1k/metrics/v4_unlocked/counterfactual_stretch_unlocked.json").read_text())
    base_m20_gt = max(1e-4, abs(prev_g["models"]["b3p_forced_resize"]["vol_drop_m20_gt"]))
    ws_audit = json.loads((root / "results/1k/metrics/v4_warmstart_b384/warmstart_day0_audit.json").read_text())

    skus = list(csv.DictReader(open(data_dir / "skus.csv", encoding="utf-8")))
    va_crops = list(csv.DictReader(open(data_dir / "val_crops.csv", encoding="utf-8")))
    va_vol = [r for r in va_crops if r["slice"] == "volume"][: args.max_queries]
    s2i = {s["sku_id"]: i for i, s in enumerate(skus)}
    g_recs = [{"path": s["primary_catalog_path"], "sku_id": s["sku_id"], "is_catalog": True} for s in skus]
    q_recs_v = [{"path": r["local_path"], "sku_id": r["product_id"], "is_catalog": False} for r in va_vol]
    gt = np.array([s2i[r["sku_id"]] for r in q_recs_v])

    stretch_factors = [-0.20, -0.10, 0.0, 0.10, 0.20]
    tilt_factors = [0.0, 0.04, 0.08, 0.12]
    geom = {}
    for name in TARGETED_RUNS:
        cp = ckpt_root / name / "best.pt"
        if not cp.exists():
            continue
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        ca = ck.get("args", {})
        use_stem = bool(ca.get("vol_pure_geo", False))
        model = VolDecNetV4SigLIP2(
            backbone_name=bb,
            ar_alpha=float(ca.get("ar_alpha", 0.10)),
            use_ar_meta=True,
            use_contour_stem=use_stem,
        ).to(dev)
        model.load_trainable_state_dict(ck["trainable"])
        model.eval()
        gs, gv = encode_zv_zs_geo(model, g_recs, dev, 0.0, 0.0, use_vgm=use_stem)
        st_v, st_r, cached = [], [], []
        for sf in stretch_factors:
            qs, qv = encode_zv_zs_geo(model, q_recs_v, dev, sf, 0.0, use_vgm=use_stem)
            cached.append((qs, qv))
            sv = qv @ gv.T
            st_v.append(round(float(sv[np.arange(len(gt)), gt].mean()), 4))
            st_r.append(round(float((np.argmax(sv, axis=1) == gt).mean() * 100.0), 2))
        q0_s, _ = cached[2]
        self_s = [round(float((qs * q0_s).sum(axis=1).mean()), 4) for qs, _ in cached]
        ti_sim, ti_r1 = [st_v[2]], [st_r[2]]
        for tf in tilt_factors[1:]:
            _, qv = encode_zv_zs_geo(model, q_recs_v, dev, 0.0, tf, use_vgm=use_stem)
            sv = qv @ gv.T
            ti_sim.append(round(float(sv[np.arange(len(gt)), gt].mean()), 4))
            ti_r1.append(round(float((np.argmax(sv, axis=1) == gt).mean() * 100.0), 2))
        dm20 = round(st_v[2] - st_v[0], 4)
        sens = round(abs(dm20) / base_m20_gt, 2)
        tdrop = round(ti_r1[0] - ti_r1[-1], 2)
        geom[name] = {
            "vol_stretch_sim_gt": st_v, "series_stretch_self_sim": self_s, "vol_stretch_r1": st_r,
            "vol_drop_m20_gt": dm20, "sensitivity_gt_vs_b3p": sens,
            "series_drop_m20_self": round(1.0 - self_s[0], 4),
            "tilt_sim": ti_sim, "tilt_r1": ti_r1, "tilt_r1_drop_12": tdrop,
            "use_contour_stem": use_stem,
        }
        print(f"  {name:20s} | stem={str(use_stem):5s} | z_vol@0={st_r[2]:5.2f}% | -20%={dm20:.4f} ({sens:.2f}x) | s_m20={1-self_s[0]:.4f} | tilt12={-tdrop:+.2f} pp")
        del model
        torch.cuda.empty_cache()

    out_json = m_dir / "targeted_suite_audit.json"
    out_json.write_text(json.dumps({
        "stretch_factors": stretch_factors,
        "tilt_factors": tilt_factors,
        "audit": audit,
        "geometry": geom,
    }, indent=2), encoding="utf-8")
    print(f"Saved {out_json}")

    # 3. 3-panel ablation comparison figure
    mul = root / "results/1k/metrics/v4_unlocked/stress"
    mws = root / "results/1k/metrics/v4_warmstart_b384/stress"
    van_u40 = {"overall": {"R@1": 68.63}, "volume": {"R@1": 60.04}, "flavor": {"R@1": 77.53}, "volume_type_microtext": {"R@1": 70.89}}
    van_cs200 = {"overall": {"R@1": 75.58}, "volume": {"R@1": 69.03}, "flavor": {"R@1": 70.77}, "volume_type_microtext": {"R@1": 63.14}}

    panels = [
        ("Unseen-40 (n=1,087, 0 RGB)", [
            ("Vanilla\nLB", van_u40),
            ("UL-V1\nBase", load_j(mul / "ulv1_unseen1k.json")),
            ("Vol\nPureGeo", load_j(ms_dir / "vpg_unseen1k.json")),
            ("Flavor\nReplay", load_j(ms_dir / "frp_unseen1k.json")),
            ("Combined", load_j(ms_dir / "cmb_unseen1k.json")),
        ]),
        ("coldstart_200 (800-Base 0-Shot, n=1,765)", [
            ("Vanilla\nLB", van_cs200),
            ("UL-V1\nBase", load_j(mws / "base800_ulv1_excl_cs200.json")),
            ("Vol\nPureGeo", load_j(ms_dir / "vpg_base800_cs200.json")),
            ("Flavor\nReplay", load_j(ms_dir / "frp_base800_cs200.json")),
            ("Combined", load_j(ms_dir / "cmb_base800_cs200.json")),
        ]),
        ("200-SKU 1-Shot (n=1,765, 0 RGB)", [
            ("UL-V1\nBase", load_j(mul / "ulv1_cs1_200.json")),
            ("Vol\nPureGeo", load_j(ms_dir / "vpg_cs1_200.json")),
            ("Flavor\nReplay", load_j(ms_dir / "frp_cs1_200.json")),
            ("Combined", load_j(ms_dir / "cmb_cs1_200.json")),
            ("Combined\n+s_scale", load_j(ms_dir / "cmb_cs1_200_plus_scale.json")),
        ]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(19.2, 6.0))
    for ax, (title, items) in zip(axes, panels):
        items = [(l, d) for l, d in items if d is not None]
        if not items:
            continue
        x = np.arange(len(items)); w = 0.20
        bo = ax.bar(x - 1.5 * w, [d["overall"]["R@1"] for _, d in items], w, label="Overall R@1", color="#2ca02c", alpha=0.9)
        bv = ax.bar(x - 0.5 * w, [d["volume"]["R@1"] for _, d in items], w, label="Volume R@1", color="#d62728", alpha=0.92)
        bf = ax.bar(x + 0.5 * w, [d["flavor"]["R@1"] for _, d in items], w, label="Flavor R@1", color="#1f77b4", alpha=0.9)
        bm = ax.bar(x + 1.5 * w, [d["volume_type_microtext"]["R@1"] for _, d in items], w, label="MicroText R@1", color="#ff7f0e", alpha=0.9)
        for rect, col in ((bo, "#145a14"), (bv, "#8b0000"), (bf, "#0f3d66")):
            for r in rect:
                h = r.get_height()
                ax.text(r.get_x() + r.get_width() / 2, h + 0.4, f"{h:.1f}", ha="center", va="bottom", fontsize=6.4, color=col, fontweight="bold")
        lo = max(45, min(min(d["volume"]["R@1"], d["volume_type_microtext"]["R@1"]) for _, d in items) - 7)
        hi = min(102, max(max(d["overall"]["R@1"], d["flavor"]["R@1"]) for _, d in items) + 7)
        ax.set_ylim(lo, hi)
        ax.set_xticks(x); ax.set_xticklabels([l for l, _ in items], fontsize=8.0)
        ax.set_ylabel("R@1 (%)")
        ax.set_title(title, pad=28, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=4, fontsize=7.2, frameon=False)
    out_png = root / "results/1k/figures/targeted_ablation_comparison.png"
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()
    print(f"Saved {out_png}")

    # 4. 2-panel geometry figure (Unseen-40 + 800-base)
    fig, axes = plt.subplots(1, 2, figsize=(15.8, 6.2))
    curves = [
        ("B3' Forced-Resize", prev_g["models"]["b3p_forced_resize"], "#7f7f7f", ":"),
        ("UL-V1 Unseen-40", prev_g["models"]["ulv1_unseen1k"], "#1f77b4", "--"),
        ("VPG Unseen-40", geom.get("vpg_unseen1k"), "#d62728", "-"),
        ("FRP Unseen-40", geom.get("frp_unseen1k"), "#9467bd", "-."),
        ("CMB Unseen-40", geom.get("cmb_unseen1k"), "#2ca02c", "-"),
        ("UL-V1 800-Base", ws_audit["geometry"]["base800_ulv1_excl_cs200"], "#17becf", "--"),
        ("CMB 800-Base", geom.get("cmb_base800_cs200"), "#ff7f0e", "-"),
    ]
    curves = [(l, d, c, ls) for l, d, c, ls in curves if d is not None]
    xs_st = np.array(stretch_factors) * 100.0
    xs_ti = np.array(tilt_factors) * 100.0

    ax = axes[0]
    for l, d, c, ls in curves:
        ax.plot(xs_st, d["vol_stretch_sim_gt"], marker="o", ms=4.5, lw=2.0, color=c, linestyle=ls,
                label=f"{l} ({d['sensitivity_gt_vs_b3p']:.1f}×)")
    ax.set_xlabel("Horizontal Anisotropic Stretch (%)")
    ax.set_ylabel("z_vol Cosine Similarity vs GT Catalog")
    ax.set_title("±20% Counterfactual Stretch (z_vol Sensitivity)", pad=62, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.6, frameon=False)

    ax = axes[1]
    for l, d, c, ls in curves:
        ax.plot(xs_ti, d["tilt_r1"], marker="s", ms=4.5, lw=2.0, color=c, linestyle=ls,
                label=f"{l} ({-d['tilt_r1_drop_12']:+.2f} pp)")
    ax.set_xlabel("Overhead Perspective Tilt (%)")
    ax.set_ylabel("z_vol Top-1 Accuracy (%)")
    ax.set_title("0% → 12% Perspective Tilt Robustness", pad=62, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.6, frameon=False)

    out_geo = root / "results/1k/figures/targeted_geometry.png"
    plt.tight_layout()
    plt.savefig(out_geo, dpi=180)
    plt.close()
    print(f"Saved {out_geo}")


if __name__ == "__main__":
    main()
