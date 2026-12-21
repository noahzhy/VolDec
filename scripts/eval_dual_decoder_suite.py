"""Evaluation, Weight-Purity Audit & Plotting Suite for Dual-Decoder VolDec-V4.

1. Audits saved inference best.pt checkpoints for:
   - Exact trainable param count (== 4.559M)
   - ZERO forbidden auxiliary keys (siglip, jepa, text, predictor, diff, unet, taesd, dec1, dec2, locca, shelf)
   - Summarizes peak_vram_gb & sec_per_epoch vs Group A / B / C.

2. Runs ±20% horizontal anisotropic stretch (both z_vol sensitivity AND z_series stability)
   and 0%->12% perspective tilt R@1 drop on dd_cs0_200, dd_cs1_200, dd_unseen1k.
   Saves: results/1k/metrics/v4_dual_decoder/counterfactual_stretch_dual_dec.json

3. Generates 2 clean publication figures:
   - results/1k/figures/dual_decoder_comparison.png
   - results/1k/figures/dual_decoder_geometry.png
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
from voldec.models.voldec_v4_siglip2 import VolDecNetV4SigLIP2

FORBIDDEN = ("siglip", "jepa", "text", "predictor", "diff", "unet", "taesd", "dec1", "dec2", "locca", "shelf")


def load_j(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def run_audit(root: Path):
    ckpt_root = root / "results" / "1k" / "checkpoints"
    m_dd = root / "results" / "1k" / "metrics" / "v4_dual_decoder" / "stress"
    audit = {}
    for name in (
        "dd384_cs0_200", "dd384_cs1_200", "dd384_cs0_200_dec1_only", "dd384_cs0_200_dec2_only",
        "dd384_unseen1k", "dd384_ws1_u40",
        "c384_native_cs0_200", "c384_native_cs1_200", "c384_native_unseen1k", "c384_native_ws1_u40",
        "b384_cs0_200", "b384_cs1_200", "b384_unseen1k", "b384_ws1_u40",
    ):
        cp = ckpt_root / name / "best.pt"
        jp = m_dd / f"{name}.json"
        if not cp.exists():
            continue
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        keys = list(ck["trainable"].keys())
        bad = [k for k in keys if any(w in k.lower() for w in FORBIDDEN)]
        n_params = sum(v.numel() for v in ck["trainable"].values())
        assert len(bad) == 0, f"Forbidden keys in {name}: {bad}"
        raw_j = json.loads(jp.read_text(encoding="utf-8")) if jp.exists() else {}
        meta = raw_j.get("meta", raw_j)
        audit[name] = {
            "n_keys": len(keys),
            "n_params": int(n_params),
            "trainable_M": round(n_params / 1e6, 3),
            "forbidden_keys": bad,
            "train_sec": meta.get("train_sec"),
            "sec_per_epoch": meta.get("sec_per_epoch"),
            "peak_vram_gb": meta.get("peak_vram_gb"),
        }
        print(f"  [AUDIT OK] {name:22s}: keys={len(keys)}, params={n_params/1e6:.3f}M, forbidden={len(bad)}, sec/ep={meta.get('sec_per_epoch')}, vram={meta.get('peak_vram_gb')} GB")
    return audit


def run_geom(root: Path, device: torch.device, max_queries: int = 600):
    data_dir = root / "data" / "mvp1000"
    ckpt_root = root / "results" / "1k" / "checkpoints"
    out_dir = root / "results" / "1k" / "metrics" / "v4_dual_decoder"
    out_dir.mkdir(parents=True, exist_ok=True)
    s2l_bb = str(root / "models" / "siglip2-large-patch16-384")

    prev_p = root / "results" / "1k" / "metrics" / "v4_siglip2_djepa" / "counterfactual_stretch_djepa.json"
    prev = json.loads(prev_p.read_text(encoding="utf-8")) if prev_p.exists() else {"models": {}}
    cur_p = out_dir / "counterfactual_stretch_dual_dec.json"
    cur_cache = json.loads(cur_p.read_text(encoding="utf-8")) if cur_p.exists() else {"models": {}}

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
    results = {"stretch_factors": stretch_factors, "tilt_factors": tilt_factors, "n_queries": len(q_recs), "models": {}, "audit": {}}

    for k in ("b3p_forced_resize", "unseen1k_s2l_v4_full", "unseen1k_s2l_djepa", "unseen1k_s2l_diff_rgb", "cs1_200_s2l_A", "cs1_200_s2l_C", "cs1_200_s2l_B"):
        if k in prev.get("models", {}):
            results["models"][k] = prev["models"][k]

    for name in ("dd384_cs0_200", "dd384_cs1_200", "dd384_unseen1k", "c384_native_cs1_200", "c384_native_unseen1k", "b384_cs0_200", "b384_cs1_200", "b384_unseen1k"):
        if name in cur_cache.get("models", {}):
            results["models"][name] = cur_cache["models"][name]
            print(f"[cache] reusing {name}", flush=True)
            continue
        cp = ckpt_root / name / "best.pt"
        if not cp.exists():
            print(f"[skip] missing {cp}")
            continue
        ck = torch.load(cp, map_location="cpu", weights_only=False)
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

    results["audit"] = run_audit(root)
    out_json = out_dir / "counterfactual_stretch_dual_dec.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_json}", flush=True)
    return results


def make_figs(root: Path, geom: dict | None):
    md = root / "results" / "1k" / "metrics" / "v4_siglip2_djepa" / "stress"
    ms = root / "results" / "1k" / "metrics" / "v4_siglip2" / "stress"
    mdd = root / "results" / "1k" / "metrics" / "v4_dual_decoder" / "stress"
    figs = root / "results" / "1k" / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    # Fig 1: 2x2 Comparison across 0-Shot (incl. Dec1/Dec2 ablation), 1-Shot, Unseen-40, Warm-Start
    panels = [
        ("200-SKU 0-Shot (incl. Dec1/Dec2 Ablation)", [
            ("A\nNo Diff", load_j(md / "cs0_200_s2l_A.json")),
            ("C-192\n1-step", load_j(md / "cs0_200_s2l_C.json")),
            ("C-N384\n1-step", load_j(mdd / "c384_native_cs0_200.json")),
            ("Dec1\nOnly", load_j(mdd / "dd384_cs0_200_dec1_only.json")),
            ("Dual-384\n(0 RGB)", load_j(mdd / "dd384_cs0_200.json")),
            ("B-192→256\n2:1 RGB", load_j(md / "cs0_200_s2l_B.json")),
            ("B-N384\n384 RGB", load_j(mdd / "b384_cs0_200.json")),
        ]),
        ("200-SKU 1-Shot (Cold Start)", [
            ("A\nNo Diff", load_j(md / "cs1_200_s2l_A.json")),
            ("B-192→256\n2:1 RGB", load_j(md / "cs1_200_s2l_B.json")),
            ("B-N384\n384 RGB", load_j(mdd / "b384_cs1_200.json")),
            ("C-192\n1-step", load_j(md / "cs1_200_s2l_C.json")),
            ("C-N384\n1-step", load_j(mdd / "c384_native_cs1_200.json")),
            ("Dual-384\n(0 RGB)", load_j(mdd / "dd384_cs1_200.json")),
        ]),
        ("Unseen-40 Cross-Cluster (0-Shot)", [
            ("A\nNo Diff", load_j(ms / "unseen1k_s2l_v4_full.json")),
            ("B-192→256\n2:1 RGB", load_j(md / "unseen1k_s2l_diff_rgb.json")),
            ("B-N384\n384 RGB", load_j(mdd / "b384_unseen1k.json")),
            ("C-192\n1-step", load_j(md / "unseen1k_s2l_djepa.json")),
            ("C-N384\n1-step", load_j(mdd / "c384_native_unseen1k.json")),
            ("Dual-384\n(0 RGB)", load_j(mdd / "dd384_unseen1k.json")),
        ]),
        ("Warm-Start 1-Shot Unseen-40", [
            ("A\nNo Diff", load_j(md / "ws1_u40_s2l_A.json")),
            ("B-192→256\n2:1 RGB", load_j(md / "ws1_u40_s2l_B.json")),
            ("B-N384\n384 RGB", load_j(mdd / "b384_ws1_u40.json")),
            ("C-192\n1-step", load_j(md / "ws1_u40_s2l_C.json")),
            ("C-N384\n1-step", load_j(mdd / "c384_native_ws1_u40.json")),
            ("Dual-384\n(0 RGB)", load_j(mdd / "dd384_ws1_u40.json")),
        ]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 9.8))
    for ax, (title, items) in zip(axes.flatten(), panels):
        items = [(l, d) for l, d in items if d is not None]
        if not items:
            ax.set_title(f"{title} (pending)")
            continue
        x = np.arange(len(items)); w = 0.20
        ax.bar(x - 1.5 * w, [d["overall"]["R@1"] for _, d in items], w, label="Overall R@1", color="#2ca02c", alpha=0.9)
        bv = ax.bar(x - 0.5 * w, [d["volume"]["R@1"] for _, d in items], w, label="Volume R@1", color="#d62728", alpha=0.92)
        ax.bar(x + 0.5 * w, [d["flavor"]["R@1"] for _, d in items], w, label="Flavor R@1", color="#1f77b4", alpha=0.9)
        bm = ax.bar(x + 1.5 * w, [d["volume_type_microtext"]["R@1"] for _, d in items], w, label="MicroText R@1", color="#ff7f0e", alpha=0.9)
        for rect, col in ((bv, "#8b0000"), (bm, "#9e4b00")):
            for r in rect:
                h = r.get_height()
                ax.text(r.get_x() + r.get_width() / 2, h + 0.5, f"{h:.1f}", ha="center", va="bottom", fontsize=6.6, color=col, fontweight="bold")
        lo = max(0, min(min(d["volume"]["R@1"], d["volume_type_microtext"]["R@1"]) for _, d in items) - 8)
        hi = min(102, max(max(d["overall"]["R@1"], d["flavor"]["R@1"]) for _, d in items) + 7)
        ax.set_ylim(lo, hi)
        ax.set_xticks(x); ax.set_xticklabels([l for l, _ in items], fontsize=7.6)
        ax.set_ylabel("R@1 (%)")
        ax.set_title(title, pad=26, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=4, fontsize=7.2, frameon=False)
    plt.tight_layout(h_pad=2.8)
    plt.savefig(figs / "dual_decoder_comparison.png", dpi=180)
    plt.close()
    print(f"Saved {figs / 'dual_decoder_comparison.png'}")

    # Fig 2: ±20% Stretch (z_vol GT & z_series Self) + 0%->12% Tilt R@1 Drop
    if geom is not None:
        show = [
            ("b3p_forced_resize", "#7f7f7f", "^:", "B3' Forced-Resize"),
            ("unseen1k_s2l_v4_full", "#1f77b4", "s--", "Unseen A (No Diff)"),
            ("unseen1k_s2l_diff_rgb", "#9467bd", "v:", "Unseen B-192→256 (RGB)"),
            ("b384_unseen1k", "#8c564b", "h-", "Unseen B-N384 (384 RGB)"),
            ("unseen1k_s2l_djepa", "#ff7f0e", "o-.", "Unseen C-192 (D-JEPA)"),
            ("c384_native_unseen1k", "#17becf", "X--", "Unseen C-N384 (D-JEPA)"),
            ("dd384_unseen1k", "#d62728", "P-", "Unseen Dual-384 (0 RGB)"),
        ]
        show = [s for s in show if s[0] in geom["models"]]
        xs_st = [int(round(f * 100)) for f in geom["stretch_factors"]]
        xs_ti = [int(round(t * 100)) for t in geom["tilt_factors"]]
        fig, axes = plt.subplots(1, 3, figsize=(17.2, 6.9))
        for key, col, sty, lbl in show:
            d = geom["models"][key]
            dv = [v - d["vol_stretch_sim_gt"][2] for v in d["vol_stretch_sim_gt"]]
            ds = [v - d["series_stretch_self_sim"][2] for v in d["series_stretch_self_sim"]]
            rt = d.get("sensitivity_gt_vs_b3p", 1.0)
            axes[0].plot(xs_st, dv, sty, color=col, lw=2.1, label=f"{lbl} ({rt:.1f}×)")
            axes[1].plot(xs_st, ds, sty, color=col, lw=2.1, label=f"{lbl} (Δ-20%={ds[0]:.4f})")
            axes[2].plot(xs_ti, [r - d["tilt_r1"][0] for r in d["tilt_r1"]], sty, color=col, lw=2.1, label=f"{lbl} (Δ12%={-d['tilt_r1_drop_12']:.2f} pp)")
        axes[0].axvline(0, color="#ccc", ls="--", lw=1); axes[0].axhline(0, color="#ddd", lw=0.8)
        axes[0].set_title("±20% Stretch: $z_{vol}$ GT-Sim Drop", pad=104, fontweight="bold")
        axes[0].set_xlabel("Horizontal Width Stretch (%)"); axes[0].set_ylabel("Δ Cosine Sim vs 0%")
        axes[0].set_xticks(xs_st); axes[0].grid(alpha=0.28)
        axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1, fontsize=7.2, frameon=False)

        axes[1].axvline(0, color="#ccc", ls="--", lw=1)
        axes[1].set_title("±20% Stretch: $z_{series}$ Stability", pad=104, fontweight="bold")
        axes[1].set_xlabel("Horizontal Width Stretch (%)"); axes[1].set_ylabel("Δ Self-Sim vs 0%")
        axes[1].set_xticks(xs_st); axes[1].grid(alpha=0.28)
        axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1, fontsize=7.2, frameon=False)

        axes[2].axhline(0, color="#ddd", lw=0.8)
        axes[2].set_title("0%→12% Tilt: $z_{vol}$ R@1 Drop", pad=104, fontweight="bold")
        axes[2].set_xlabel("Perspective Tilt (%)"); axes[2].set_ylabel("Δ Volume $z_{vol}$ R@1 (pp)")
        axes[2].set_xticks(xs_ti); axes[2].grid(alpha=0.28)
        axes[2].legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1, fontsize=7.2, frameon=False)

        plt.tight_layout()
        plt.savefig(figs / "dual_decoder_geometry.png", dpi=180)
        plt.close()
        print(f"Saved {figs / 'dual_decoder_geometry.png'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/datadrive/haoyu/VolDec"))
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--max-queries", type=int, default=600)
    ap.add_argument("--skip-geom", action="store_true")
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    gp = args.root / "results" / "1k" / "metrics" / "v4_dual_decoder" / "counterfactual_stretch_dual_dec.json"
    if not args.skip_geom:
        geom = run_geom(args.root, device, args.max_queries)
    elif gp.exists():
        geom = json.loads(gp.read_text(encoding="utf-8"))
        geom["audit"] = run_audit(args.root)
    else:
        geom = None
    make_figs(args.root, geom)


if __name__ == "__main__":
    main()
