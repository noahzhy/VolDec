"""Audit, Double-Unseen 36-SKU, Geometry Stress & Plotting Suite for Stage 2 Subtraction Ablation.

Covers all 12 runs in results/1k/metrics/v4_subtraction/stress/:
  4 groups: s2l_arch_only, s2l_jepa_only, s2l_jepa_frp, s2l_v4_frp
  3 scenarios: *_unseen1k, *_base800_cs200, *_cs1_200

Generates:
  - results/1k/metrics/v4_subtraction/subtraction_suite_audit.json
  - results/1k/figures/subtraction_ablation.png
  - results/1k/figures/subtraction_geometry.png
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
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_djepa_suite import encode_zv_zs
from scripts.train_voldec_v4 import compute_maxsim_chunked, extract_features_v4
from voldec.models.voldec_v4_siglip2 import VolDecNetV4SigLIP2
from voldec.rerank.gated_reranker import gated_rerank_v4

FORBIDDEN = (
    "siglip", "jepa", "text", "predictor", "diff", "unet",
    "taesd", "dec1", "dec2", "locca", "shelf", "app_dec", "appearance",
)
GROUPS = ("s2l_arch_only", "s2l_jepa_only", "s2l_jepa_frp", "s2l_v4_frp")
SCENARIOS = ("unseen1k", "base800_cs200", "cs1_200")
ALL_RUNS = [f"{g}_{sc}" for g in GROUPS for sc in SCENARIOS]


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
    m_dir = root / "results" / "1k" / "metrics" / "v4_subtraction"
    ms_dir = m_dir / "stress"
    bb = str(root / "models" / "siglip2-large-patch16-384")

    # 1. Purity Audit
    print("=== 1. STAGE 2 CHECKPOINT PURITY AUDIT ===")
    audit = {}
    for name in ALL_RUNS:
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
            "branch_cka": meta.get("branch_cka"),
        }
        print(f"  [OK] {name:28s}: keys={len(keys):2d}, params={np_/1e6:.3f}M, forbidden=0, s/ep={meta.get('sec_per_epoch')}, vram={meta.get('peak_vram_gb')} GB, cka={meta.get('branch_cka')}")

    skus = list(csv.DictReader(open(data_dir / "skus.csv", encoding="utf-8")))
    va_crops = list(csv.DictReader(open(data_dir / "val_crops.csv", encoding="utf-8")))
    sku_meta = {s["sku_id"]: {"slice": s["slice"], "cluster_id": s["cluster_id"], "routing_type": s["routing_type"], "sku_name": s["sku_name"]} for s in skus}
    g_recs = [{"path": s["primary_catalog_path"], "sku_id": s["sku_id"], "cluster_id": s["cluster_id"], "routing_type": s["routing_type"], "is_catalog": True} for s in skus]
    g_ids = [r["sku_id"] for r in g_recs]

    # 2. Double-unseen 36-SKU audit (no diffusion teacher used in Stage 2!)
    print("\n=== 2. DOUBLE-UNSEEN 36-SKU SLICE AUDIT (coldstart_200, *_base800_cs200) ===")
    cs200 = set(json.loads((data_dir / "coldstart_200_skus.json").read_text())["sku_ids"])
    pairs384 = list(csv.DictReader(open(root / "results/1k/diffusion_full1k_384/pairs/pairs.csv", encoding="utf-8")))
    p384_tr = {r["ProductId"] for r in pairs384 if r["split"] == "train"}
    p384_all = {r["ProductId"] for r in pairs384}
    va200 = [r for r in va_crops if r["product_id"] in cs200]
    q_recs200 = [{"path": r["local_path"], "sku_id": r["product_id"], "cluster_id": r["cluster_id"], "routing_type": sku_meta[r["product_id"]]["routing_type"], "is_catalog": False} for r in va200]
    q_ids200 = [r["sku_id"] for r in q_recs200]

    model = VolDecNetV4SigLIP2(backbone_name=bb, ar_alpha=0.10, use_ar_meta=True).to(dev).eval()
    du_audit = {}
    for g in GROUPS:
        name = f"{g}_base800_cs200"
        cp = ckpt_root / name / "best.pt"
        if not cp.exists():
            continue
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(ck["trainable"])
        model.eval()
        gf = extract_features_v4(model, g_recs, dev, 384, 16, (128, 128, 128), norm_mean=(0.5, 0.5, 0.5), norm_std=(0.5, 0.5, 0.5))
        vf = extract_features_v4(model, q_recs200, dev, 384, 16, (128, 128, 128), norm_mean=(0.5, 0.5, 0.5), norm_std=(0.5, 0.5, 0.5))
        jp = ms_dir / f"{name}.json"
        rcfg = json.loads(jp.read_text())["meta"]["reranker_cfg"] if jp.exists() else {"w1": 0.25, "w2": 0.75, "tau": 0.06, "beta": 0.06, "top_k": 50}
        fin, _ = gated_rerank_v4(
            vf["z_series"] @ gf["z_series"].T,
            vf["z_vol"] @ gf["z_vol"].T,
            compute_maxsim_chunked(vf["z_detail"], vf["det_mask"], gf["z_detail"], gf["det_mask"], dev),
            top_k=rcfg.get("top_k", 50), w1=rcfg.get("w1", 0.25), w2=rcfg.get("w2", 0.75),
            tau=rcfg.get("tau", 0.06), beta=rcfg.get("beta", 0.06),
        )
        pred = [g_ids[i] for i in np.argmax(fin, axis=1)]
        seen_ok = [p == q for p, q in zip(pred, q_ids200) if q in p384_tr]
        unseen_ok = [p == q for p, q in zip(pred, q_ids200) if q not in p384_all]
        du_vol = [p == q for p, q in zip(pred, q_ids200) if (q not in p384_all and sku_meta[q]["slice"] == "volume")]
        du_flv = [p == q for p, q in zip(pred, q_ids200) if (q not in p384_all and sku_meta[q]["slice"] == "flavor")]
        ov_ok = [p == q for p, q in zip(pred, q_ids200)]
        du_audit[name] = {
            "overall_R1": round(float(np.mean(ov_ok) * 100), 2),
            "diff_seen_128_n": len(seen_ok),
            "diff_seen_128_R1": round(float(np.mean(seen_ok) * 100), 2),
            "double_unseen_36_n": len(unseen_ok),
            "double_unseen_36_R1": round(float(np.mean(unseen_ok) * 100), 2),
            "du_vol_R1": round(float(np.mean(du_vol) * 100), 2) if du_vol else None,
            "du_flv_R1": round(float(np.mean(du_flv) * 100), 2) if du_flv else None,
        }
        print(f"  {name:28s} | All={du_audit[name]['overall_R1']:5.2f}% | Diff-Seen 128={du_audit[name]['diff_seen_128_R1']:5.2f}% | Double-Unseen 36={du_audit[name]['double_unseen_36_R1']:5.2f}% (Vol={du_audit[name]['du_vol_R1']}%, Flv={du_audit[name]['du_flv_R1']}%)")

    # 3. Geometry stress test (600 Volume val crops)
    print("\n=== 3. GEOMETRY STRESS CHECK (600 Volume val crops) ===")
    prev_g = json.loads((root / "results/1k/metrics/v4_unlocked/counterfactual_stretch_unlocked.json").read_text())
    base_m20_gt = max(1e-4, abs(prev_g["models"]["b3p_forced_resize"]["vol_drop_m20_gt"]))
    va_vol = [r for r in va_crops if r["slice"] == "volume"][: args.max_queries]
    s2i = {s["sku_id"]: i for i, s in enumerate(skus)}
    q_recs_v = [{"path": r["local_path"], "sku_id": r["product_id"], "is_catalog": False} for r in va_vol]
    gt = np.array([s2i[r["sku_id"]] for r in q_recs_v])
    stretch_factors = [-0.20, -0.10, 0.0, 0.10, 0.20]
    tilt_factors = [0.0, 0.04, 0.08, 0.12]
    geom = {}
    for name in ALL_RUNS:
        cp = ckpt_root / name / "best.pt"
        if not cp.exists():
            continue
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(ck["trainable"])
        model.eval()
        gs, gv = encode_zv_zs(model, g_recs, dev, 0.0, 0.0, False, (128, 128, 128), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        st_v, st_r, cached = [], [], []
        for sf in stretch_factors:
            qs, qv = encode_zv_zs(model, q_recs_v, dev, sf, 0.0, False, (128, 128, 128), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            cached.append((qs, qv))
            sv = qv @ gv.T
            st_v.append(round(float(sv[np.arange(len(gt)), gt].mean()), 4))
            st_r.append(round(float((np.argmax(sv, axis=1) == gt).mean() * 100.0), 2))
        q0_s, _ = cached[2]
        self_s = [round(float((qs * q0_s).sum(axis=1).mean()), 4) for qs, _ in cached]
        ti_sim, ti_r1 = [st_v[2]], [st_r[2]]
        for tf in tilt_factors[1:]:
            _, qv = encode_zv_zs(model, q_recs_v, dev, 0.0, tf, False, (128, 128, 128), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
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
        }
        print(f"  {name:28s} | z_vol@0={st_r[2]:5.2f}% | -20%={dm20:.4f} ({sens:.2f}x) | s_m20={1-self_s[0]:.4f} | tilt12={-tdrop:+.2f} pp")

    out_json = m_dir / "subtraction_suite_audit.json"
    out_json.write_text(json.dumps({
        "stretch_factors": stretch_factors,
        "tilt_factors": tilt_factors,
        "audit": audit,
        "double_unseen_audit": du_audit,
        "geometry": geom,
    }, indent=2), encoding="utf-8")
    print(f"Saved {out_json}")

    # 4. 3-panel ablation comparison figure
    mul = root / "results/1k/metrics/v4_unlocked/stress"
    ms_v4 = root / "results/1k/metrics/v4_siglip2/stress"
    m_v4 = root / "results/1k/metrics/v4/stress"
    mws = root / "results/1k/metrics/v4_warmstart_b384/stress"
    van_u40 = {"overall": {"R@1": 68.63}, "volume": {"R@1": 60.04}, "flavor": {"R@1": 77.53}, "volume_type_microtext": {"R@1": 70.89}}
    van_cs200 = {"overall": {"R@1": 75.58}, "volume": {"R@1": 69.03}, "flavor": {"R@1": 70.77}, "volume_type_microtext": {"R@1": 63.14}}

    panels = [
        ("Unseen-40 (n=1,087): Subtraction vs Reference", [
            ("Vanilla\nLB", van_u40),
            ("Grp A\n(71.8)", load_j(ms_v4 / "unseen1k_s2l_v4_full.json")),
            ("UL-V1\n(73.1)", load_j(mul / "ulv1_unseen1k.json")),
            ("Base-V4\n(75.4)", load_j(ms_v4 / "unseen1k_s2_v4_full.json")),
            ("DINO-V5\n(76.1)", load_j(m_v4 / "unseen1k_voldec_v4_jepa.json")),
            ("Arch\nOnly", load_j(ms_dir / "s2l_arch_only_unseen1k.json")),
            ("JEPA\nOnly", load_j(ms_dir / "s2l_jepa_only_unseen1k.json")),
            ("JEPA\n+FRP", load_j(ms_dir / "s2l_jepa_frp_unseen1k.json")),
            ("V4\n+FRP", load_j(ms_dir / "s2l_v4_frp_unseen1k.json")),
        ]),
        ("coldstart_200 (800-Base 0-Shot, n=1,765)", [
            ("Vanilla\nLB", van_cs200),
            ("UL-V1\n800-Base", load_j(mws / "base800_ulv1_excl_cs200.json")),
            ("Arch\nOnly", load_j(ms_dir / "s2l_arch_only_base800_cs200.json")),
            ("JEPA\nOnly", load_j(ms_dir / "s2l_jepa_only_base800_cs200.json")),
            ("JEPA\n+FRP", load_j(ms_dir / "s2l_jepa_frp_base800_cs200.json")),
            ("V4\n+FRP", load_j(ms_dir / "s2l_v4_frp_base800_cs200.json")),
        ]),
        ("200-SKU 1-Shot (n=1,765, 0 RGB)", [
            ("UL-V1\nBase", load_j(mul / "ulv1_cs1_200.json")),
            ("Arch\nOnly", load_j(ms_dir / "s2l_arch_only_cs1_200.json")),
            ("JEPA\nOnly", load_j(ms_dir / "s2l_jepa_only_cs1_200.json")),
            ("JEPA\n+FRP", load_j(ms_dir / "s2l_jepa_frp_cs1_200.json")),
            ("V4\n+FRP", load_j(ms_dir / "s2l_v4_frp_cs1_200.json")),
        ]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(21.0, 6.2))
    for ax, (title, items) in zip(axes, panels):
        items = [(l, d) for l, d in items if d is not None]
        if not items:
            continue
        x = np.arange(len(items)); w = 0.20
        bo = ax.bar(x - 1.5 * w, [d["overall"]["R@1"] for _, d in items], w, label="Overall R@1", color="#2ca02c", alpha=0.9)
        bv = ax.bar(x - 0.5 * w, [d["volume"]["R@1"] for _, d in items], w, label="Volume R@1", color="#d62728", alpha=0.92)
        bf = ax.bar(x + 0.5 * w, [d["flavor"]["R@1"] for _, d in items], w, label="Flavor R@1", color="#1f77b4", alpha=0.9)
        bm = ax.bar(x + 1.5 * w, [d["volume_type_microtext"]["R@1"] for _, d in items], w, label="MicroText R@1", color="#ff7f0e", alpha=0.9)
        for rect, col in ((bo, "#145a14"), (bv, "#8b0000")):
            for r in rect:
                h = r.get_height()
                ax.text(r.get_x() + r.get_width() / 2, h + 0.4, f"{h:.1f}", ha="center", va="bottom", fontsize=6.0, color=col, fontweight="bold")
        lo = max(45, min(min(d["volume"]["R@1"], d["volume_type_microtext"]["R@1"]) for _, d in items) - 7)
        hi = min(102, max(max(d["overall"]["R@1"], d["flavor"]["R@1"]) for _, d in items) + 7)
        ax.set_ylim(lo, hi)
        ax.set_xticks(x); ax.set_xticklabels([l for l, _ in items], fontsize=7.2)
        ax.set_ylabel("R@1 (%)")
        ax.set_title(title, pad=28, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=4, fontsize=7.2, frameon=False)
    out_png = root / "results/1k/figures/subtraction_ablation.png"
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()
    print(f"Saved {out_png}")

    # 5. 2-panel geometry figure (Unseen-40 curves)
    fig, axes = plt.subplots(1, 2, figsize=(16.2, 6.8))
    curves = [
        ("B3' Forced-Resize", prev_g["models"]["b3p_forced_resize"], "#7f7f7f", ":"),
        ("UL-V1 Unseen-40", prev_g["models"]["ulv1_unseen1k"], "#17becf", "--"),
        ("ArchOnly Unseen-40", geom.get("s2l_arch_only_unseen1k"), "#8c564b", "-."),
        ("JEPA-Only Unseen-40", geom.get("s2l_jepa_only_unseen1k"), "#9467bd", "-"),
        ("JEPA+FRP Unseen-40", geom.get("s2l_jepa_frp_unseen1k"), "#2ca02c", "-"),
        ("V4+FRP Unseen-40", geom.get("s2l_v4_frp_unseen1k"), "#d62728", "-"),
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
    ax.set_title("±20% Counterfactual Stretch (Stage 2 Unseen-40)", pad=80, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.6, frameon=False)
    ax = axes[1]
    for l, d, c, ls in curves:
        ax.plot(xs_ti, d["tilt_r1"], marker="s", ms=4.5, lw=2.0, color=c, linestyle=ls,
                label=f"{l} ({-d['tilt_r1_drop_12']:+.2f} pp)")
    ax.set_xlabel("Overhead Perspective Tilt (%)")
    ax.set_ylabel("z_vol Top-1 Accuracy (%)")
    ax.set_title("0% → 12% Perspective Tilt (Stage 2 Unseen-40)", pad=80, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.6, frameon=False)
    out_geo = root / "results/1k/figures/subtraction_geometry.png"
    plt.tight_layout()
    plt.savefig(out_geo, dpi=180)
    plt.close()
    print(f"Saved {out_geo}")


if __name__ == "__main__":
    main()
