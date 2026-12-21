"""Evaluation & Plotting Suite for D-JEPA 384x384 Teacher & Two-Stage Hybrid (B->C) Matrix.

1. Runs ±20% horizontal stretch (both z_vol sensitivity AND z_series stability) + 0%->12%
   perspective tilt diagnostics on the new key checkpoints:
     - b3p_forced_resize (baseline reference)
     - unseen1k_s2l_v4_full (A), unseen1k_s2l_djepa (C-192), unseen1k_s2l_djepa_384 (C-384)
     - cs1_200_s2l_A, cs1_200_s2l_C (192), cs1_200_s2l_C_384 (384)
     - hyb_200_B2A, hyb_200_B2C_192, hyb_200_B2C_384
   Saves: results/1k/metrics/v4_siglip2_djepa/counterfactual_stretch_djepa_384.json

2. Generates clean 3-panel comparison figure:
     - results/1k/figures/djepa_384_and_hybrid.png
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
from voldec.models.voldec_v2 import VolDecNetV2
from voldec.models.voldec_v4_siglip2 import VolDecNetV4SigLIP2


def load_j(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def run_geom(root: Path, device: torch.device, max_queries: int = 600):
    data_dir = root / "data" / "mvp1000"
    ckpt_root = root / "results" / "1k" / "checkpoints"
    out_dir = root / "results" / "1k" / "metrics" / "v4_siglip2_djepa"
    out_dir.mkdir(parents=True, exist_ok=True)
    dino_bb = str(root / "models" / "Cat2Real-DINOv3-384")
    s2l_bb = str(root / "models" / "siglip2-large-patch16-384")

    # Reuse already computed base models from counterfactual_stretch_djepa.json when available
    prev_p = out_dir / "counterfactual_stretch_djepa.json"
    prev = json.loads(prev_p.read_text(encoding="utf-8")) if prev_p.exists() else {"models": {}}

    with open(data_dir / "skus.csv", encoding="utf-8") as f:
        skus = list(csv.DictReader(f))
    with open(data_dir / "val_crops.csv", encoding="utf-8") as f:
        va = list(csv.DictReader(f))
    va_vol = [r for r in va if r["slice"] == "volume"][:max_queries]

    g_recs = [{"path": s["primary_catalog_path"], "sku_id": s["sku_id"], "is_catalog": True} for s in skus]
    s2i = {s["sku_id"]: i for i, s in enumerate(skus)}
    q_recs = [{"path": r["local_path"], "sku_id": r["product_id"], "is_catalog": False} for r in va_vol]
    gt = np.array([s2i[r["sku_id"]] for r in q_recs])

    stretch_factors = [-0.20, -0.10, 0.0, 0.10, 0.20]
    tilt_factors = [0.0, 0.04, 0.08, 0.12]
    results = {"stretch_factors": stretch_factors, "tilt_factors": tilt_factors, "n_queries": len(q_recs), "models": {}}

    keep_prev = ["b3p_forced_resize", "unseen1k_s2l_v4_full", "unseen1k_s2l_djepa", "cs1_200_s2l_A", "cs1_200_s2l_C"]
    for k in keep_prev:
        if k in prev.get("models", {}):
            results["models"][k] = prev["models"][k]

    new_specs = [
        ("unseen1k_s2l_djepa_384", ckpt_root / "unseen1k_s2l_djepa_384" / "best.pt"),
        ("cs1_200_s2l_C_384", ckpt_root / "cs1_200_s2l_C_384" / "best.pt"),
        ("hyb_200_B2A", ckpt_root / "hyb_200_B2A" / "best.pt"),
        ("hyb_200_B2C_384", ckpt_root / "hyb_200_B2C_384" / "best.pt"),
    ]
    for name, ckpt_p in new_specs:
        if not ckpt_p.exists():
            print(f"[skip] missing {ckpt_p}")
            continue
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        ca = ck.get("args", {})
        model = VolDecNetV4SigLIP2(backbone_name=s2l_bb, ar_alpha=float(ca.get("ar_alpha", 0.10)), use_ar_meta=True).to(device)
        model.load_trainable_state_dict(ck["trainable"])
        model.eval()
        print(f"=== Diagnosing {name} ===", flush=True)
        gs, gv = encode_zv_zs(model, g_recs, device, 0.0, 0.0, False, (128, 128, 128), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))

        st_v_sim, st_s_sim, st_v_r1, cached_q = [], [], [], []
        for sf in stretch_factors:
            qs, qv = encode_zv_zs(model, q_recs, device, sf, 0.0, False, (128, 128, 128), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            cached_q.append((qs, qv))
            sv = qv @ gv.T
            ss = qs @ gs.T
            v_gt = float(sv[np.arange(len(gt)), gt].mean())
            s_gt = float(ss[np.arange(len(gt)), gt].mean())
            r1 = float((np.argmax(sv, axis=1) == gt).mean() * 100.0)
            st_v_sim.append(round(v_gt, 4))
            st_s_sim.append(round(s_gt, 4))
            st_v_r1.append(round(r1, 2))
            print(f"  stretch={sf:+.2f} | z_vol sim={v_gt:.4f} R@1={r1:.2f}% | z_series sim={s_gt:.4f}", flush=True)

        q0_s, q0_v = cached_q[2]
        self_s_sim = [round(float((qs * q0_s).sum(axis=1).mean()), 4) for qs, _ in cached_q]
        self_v_sim = [round(float((qv * q0_v).sum(axis=1).mean()), 4) for _, qv in cached_q]
        del cached_q

        ti_v_sim, ti_v_r1 = [st_v_sim[2]], [st_v_r1[2]]
        for tf in tilt_factors[1:]:
            _, qv = encode_zv_zs(model, q_recs, device, 0.0, tf, False, (128, 128, 128), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            sv = qv @ gv.T
            v_gt = float(sv[np.arange(len(gt)), gt].mean())
            r1 = float((np.argmax(sv, axis=1) == gt).mean() * 100.0)
            ti_v_sim.append(round(v_gt, 4))
            ti_v_r1.append(round(r1, 2))
            print(f"  tilt={tf:.2f}     | z_vol sim={v_gt:.4f} R@1={r1:.2f}%", flush=True)

        results["models"][name] = {
            "vol_stretch_sim_gt": st_v_sim,
            "series_stretch_sim_gt": st_s_sim,
            "vol_stretch_self_sim": self_v_sim,
            "series_stretch_self_sim": self_s_sim,
            "vol_stretch_r1": st_v_r1,
            "vol_drop_m20_gt": round(st_v_sim[2] - st_v_sim[0], 4),
            "vol_drop_p20_gt": round(st_v_sim[2] - st_v_sim[4], 4),
            "vol_drop_m20_self": round(1.0 - self_v_sim[0], 4),
            "vol_drop_p20_self": round(1.0 - self_v_sim[4], 4),
            "series_drop_m20_self": round(1.0 - self_s_sim[0], 4),
            "series_drop_p20_self": round(1.0 - self_s_sim[4], 4),
            "series_min_gt": round(min(st_s_sim), 4),
            "series_max_gt": round(max(st_s_sim), 4),
            "tilt_sim": ti_v_sim,
            "tilt_r1": ti_v_r1,
            "tilt_sim_drop_12": round(ti_v_sim[0] - ti_v_sim[-1], 4),
            "tilt_r1_drop_12": round(ti_v_r1[0] - ti_v_r1[-1], 2),
        }
        del model
        torch.cuda.empty_cache()

    if "b3p_forced_resize" in results["models"]:
        base_gt = max(1e-4, abs(results["models"]["b3p_forced_resize"]["vol_drop_m20_gt"]))
        base_self = max(1e-4, abs(results["models"]["b3p_forced_resize"]["vol_drop_m20_self"]))
        for d in results["models"].values():
            d["sensitivity_gt_vs_b3p"] = round(abs(d["vol_drop_m20_gt"]) / base_gt, 2)
            d["sensitivity_self_vs_b3p"] = round(abs(d["vol_drop_m20_self"]) / base_self, 2)

    out_json = out_dir / "counterfactual_stretch_djepa_384.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_json}", flush=True)
    return results


def make_fig(root: Path, geom: dict | None):
    md = root / "results" / "1k" / "metrics" / "v4_siglip2_djepa" / "stress"
    ms = root / "results" / "1k" / "metrics" / "v4_siglip2" / "stress"
    figs = root / "results" / "1k" / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(18.4, 6.2), gridspec_kw={"width_ratios": [1.15, 1.25, 1.0]})

    # Panel 1: 192 vs 384 Teacher Resolution (Unseen-40, 1-Shot-200, Warm-Start U40)
    res_groups = [
        ("Unseen-40\n(A)", load_j(ms / "unseen1k_s2l_v4_full.json")),
        ("Unseen-40\n(C-192)", load_j(md / "unseen1k_s2l_djepa.json")),
        ("Unseen-40\n(C-384)", load_j(md / "unseen1k_s2l_djepa_384.json")),
        ("1-Shot-200\n(A)", load_j(md / "cs1_200_s2l_A.json")),
        ("1-Shot-200\n(C-192)", load_j(md / "cs1_200_s2l_C.json")),
        ("1-Shot-200\n(C-384)", load_j(md / "cs1_200_s2l_C_384.json")),
        ("WS-U40\n(A)", load_j(md / "ws1_u40_s2l_A.json")),
        ("WS-U40\n(C-192)", load_j(md / "ws1_u40_s2l_C.json")),
        ("WS-U40\n(C-384)", load_j(md / "ws1_u40_s2l_C_384.json")),
    ]
    res_groups = [(l, d) for l, d in res_groups if d is not None]
    x0 = np.arange(len(res_groups)); w0 = 0.25
    axes[0].bar(x0 - w0, [d["overall"]["R@1"] for _, d in res_groups], w0, label="Overall R@1", color="#2ca02c", alpha=0.9)
    bv0 = axes[0].bar(x0, [d["volume"]["R@1"] for _, d in res_groups], w0, label="Volume R@1", color="#d62728", alpha=0.92)
    bm0 = axes[0].bar(x0 + w0, [d["volume_type_microtext"]["R@1"] for _, d in res_groups], w0, label="MicroText R@1", color="#ff7f0e", alpha=0.9)
    for r in bv0:
        h = r.get_height()
        axes[0].text(r.get_x() + r.get_width() / 2, h + 0.5, f"{h:.1f}", ha="center", va="bottom", fontsize=6.4, color="#8b0000", fontweight="bold")
    axes[0].axvline(2.5, color="#bbb", ls="--", lw=1); axes[0].axvline(5.5, color="#bbb", ls="--", lw=1)
    axes[0].set_xticks(x0); axes[0].set_xticklabels([l for l, _ in res_groups], fontsize=6.8)
    axes[0].set_ylim(48, 92); axes[0].set_ylabel("R@1 (%)")
    axes[0].set_title("Teacher Resolution: 192×192 vs 384×384\n(vs Group A No-Diff)", pad=34, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=7.2, frameon=False)

    # Panel 2: Two-Stage Hybrid Cold-Start Lifecycle (Day-0 B -> Day-1 A / C-192 / C-384)
    hyb = [
        ("200 Day-0\n(0-Shot B)", load_j(md / "cs0_200_s2l_B.json")),
        ("200 Day-1\n(B→A)", load_j(md / "hyb_200_B2A.json")),
        ("200 Day-1\n(B→C 192)", load_j(md / "hyb_200_B2C_192.json")),
        ("200 Day-1\n(B→C 384)", load_j(md / "hyb_200_B2C_384.json")),
        ("U40 Day-0\n(0-Shot B)", load_j(md / "hyb_u40_day0_B.json")),
        ("U40 Day-1\n(B→A)", load_j(md / "hyb_u40_B2A.json")),
        ("U40 Day-1\n(B→C 384)", load_j(md / "hyb_u40_B2C_384.json")),
    ]
    hyb = [(l, d) for l, d in hyb if d is not None]
    x1 = np.arange(len(hyb)); w1 = 0.25
    bo1 = axes[1].bar(x1 - w1, [d["overall"]["R@1"] for _, d in hyb], w1, label="Overall R@1", color="#2ca02c", alpha=0.9)
    bv1 = axes[1].bar(x1, [d["volume"]["R@1"] for _, d in hyb], w1, label="Volume R@1", color="#d62728", alpha=0.92)
    axes[1].bar(x1 + w1, [d["volume_type_microtext"]["R@1"] for _, d in hyb], w1, label="MicroText R@1", color="#ff7f0e", alpha=0.9)
    for r in bo1:
        h = r.get_height()
        axes[1].text(r.get_x() + r.get_width() / 2, h + 0.5, f"{h:.1f}", ha="center", va="bottom", fontsize=6.8, color="#145214", fontweight="bold")
    for r in bv1:
        h = r.get_height()
        axes[1].text(r.get_x() + r.get_width() / 2, h + 0.5, f"{h:.1f}", ha="center", va="bottom", fontsize=6.8, color="#8b0000", fontweight="bold")
    axes[1].axvline(3.5, color="#bbb", ls="--", lw=1)
    axes[1].set_xticks(x1); axes[1].set_xticklabels([l for l, _ in hyb], fontsize=7.0)
    axes[1].set_ylim(45, 95); axes[1].set_ylabel("R@1 (%)")
    axes[1].set_title("Two-Stage Hybrid Lifecycle\n(Day-0 Keep B → Day-1 Real Photo Switch to C)", pad=34, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=7.2, frameon=False)

    # Panel 3: ±20% Counterfactual Stretch (z_vol GT-Sim vs B3')
    if geom is not None:
        show = [
            ("b3p_forced_resize", "#7f7f7f", "^:", "B3' Forced-Resize"),
            ("unseen1k_s2l_v4_full", "#1f77b4", "s--", "Unseen A (No Diff)"),
            ("unseen1k_s2l_djepa", "#ff7f0e", "o-.", "Unseen C-192"),
            ("unseen1k_s2l_djepa_384", "#d62728", "P-", "Unseen C-384"),
            ("hyb_200_B2A", "#9467bd", "v--", "Hybrid 200 B→A"),
            ("hyb_200_B2C_384", "#2ca02c", "D-", "Hybrid 200 B→C(384)"),
        ]
        xs = [int(round(f * 100)) for f in geom["stretch_factors"]]
        for key, col, sty, lbl in show:
            if key not in geom["models"]:
                continue
            d = geom["models"][key]
            dv = [v - d["vol_stretch_sim_gt"][2] for v in d["vol_stretch_sim_gt"]]
            rt = d.get("sensitivity_gt_vs_b3p", 1.0)
            axes[2].plot(xs, dv, sty, color=col, lw=2.1, label=f"{lbl} ({rt:.1f}×)")
        axes[2].axvline(0, color="#ccc", ls="--", lw=1); axes[2].axhline(0, color="#ddd", lw=0.8)
        axes[2].set_xticks(xs); axes[2].set_xlabel("Horizontal Width Stretch (%)")
        axes[2].set_ylabel("Δ $z_{vol}$ GT Cosine Sim vs 0%")
        axes[2].set_title("±20% Stretch: $z_{vol}$ Sensitivity", pad=74, fontweight="bold")
        axes[2].grid(alpha=0.28)
        axes[2].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=1, fontsize=7.0, frameon=False)

    plt.tight_layout()
    out_png = figs / "djepa_384_and_hybrid.png"
    plt.savefig(out_png, dpi=180)
    plt.close()
    print(f"Saved {out_png}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/datadrive/haoyu/VolDec"))
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--max-queries", type=int, default=600)
    ap.add_argument("--skip-geom", action="store_true")
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    geom = None
    gp = args.root / "results" / "1k" / "metrics" / "v4_siglip2_djepa" / "counterfactual_stretch_djepa_384.json"
    if not args.skip_geom:
        geom = run_geom(args.root, device, args.max_queries)
    elif gp.exists():
        geom = json.loads(gp.read_text(encoding="utf-8"))
    make_fig(args.root, geom)


if __name__ == "__main__":
    main()
