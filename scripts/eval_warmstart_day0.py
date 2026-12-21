"""Audit, 36-SKU Double-Unseen Slice Verification, Geometry Stress & Plot for Warm-Start Day-0 B-N384.

1. Audits all 8 new checkpoints (90 keys / 4.559M / forbidden=0).
2. Splits coldstart_200 models on strict DOUBLE-UNSEEN 36 SKUs (n=313, unseen by BOTH
   base800_ulv1_excl_cs200 AND refiner_384) vs 128 Diff-Seen SKUs (n=1,124).
3. Runs ±20% stretch & 0%->12% tilt geometry check on all 8 new models.
4. Generates clean 2-panel figure: results/1k/figures/warmstart_day0_b384.png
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

FORBIDDEN = ("siglip", "jepa", "text", "predictor", "diff", "unet", "taesd", "dec1", "dec2", "locca", "shelf", "app_dec", "appearance")
NEW_RUNS = (
    "base800_ulv1_excl_cs200",
    "ws0_cs200_from_base800_B384",
    "ws0_cs200_from_base800_A",
    "ws0_cs200_from_base800_ulv1",
    "ws0_u40_from_ulv1_B384",
    "ws0_u40_from_A_B384",
    "ws0_u40_from_ulv1_A",
    "ws0_u40_from_ulv1_ulv1",
)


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
    m_dir = root / "results" / "1k" / "metrics" / "v4_warmstart_b384"
    ms_dir = m_dir / "stress"
    bb = str(root / "models" / "siglip2-large-patch16-384")

    # 1. Purity audit
    print("=== 1. CHECKPOINT PURITY AUDIT ===")
    audit = {}
    for name in NEW_RUNS:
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
        }
        print(f"  [OK] {name:28s}: keys={len(keys)}, params={np_/1e6:.3f}M, forbidden=0, s/ep={meta.get('sec_per_epoch')}, vram={meta.get('peak_vram_gb')} GB")

    # 2. Double-unseen 36-SKU vs 128 Diff-Seen SKU audit on coldstart_200
    print("\n=== 2. DOUBLE-UNSEEN 36-SKU SLICE AUDIT (coldstart_200) ===")
    skus = list(csv.DictReader(open(data_dir / "skus.csv", encoding="utf-8")))
    va_crops = list(csv.DictReader(open(data_dir / "val_crops.csv", encoding="utf-8")))
    cs200 = set(json.loads((data_dir / "coldstart_200_skus.json").read_text())["sku_ids"])
    pairs384 = list(csv.DictReader(open(root / "results/1k/diffusion_full1k_384/pairs/pairs.csv", encoding="utf-8")))
    p384_tr = {r["ProductId"] for r in pairs384 if r["split"] == "train"}
    p384_all = {r["ProductId"] for r in pairs384}

    sku_meta = {s["sku_id"]: {"slice": s["slice"], "cluster_id": s["cluster_id"], "routing_type": s["routing_type"], "sku_name": s["sku_name"]} for s in skus}
    g_recs = [{"path": s["primary_catalog_path"], "sku_id": s["sku_id"], "cluster_id": s["cluster_id"], "routing_type": s["routing_type"], "is_catalog": True} for s in skus]
    va200 = [r for r in va_crops if r["product_id"] in cs200]
    q_recs200 = [{"path": r["local_path"], "sku_id": r["product_id"], "cluster_id": r["cluster_id"], "routing_type": sku_meta[r["product_id"]]["routing_type"], "is_catalog": False} for r in va200]
    g_ids = [r["sku_id"] for r in g_recs]
    q_ids200 = [r["sku_id"] for r in q_recs200]

    model = VolDecNetV4SigLIP2(backbone_name=bb, ar_alpha=0.10, use_ar_meta=True).to(dev).eval()
    slice_audit = {}
    for name in ("base800_ulv1_excl_cs200", "ws0_cs200_from_base800_B384", "ws0_cs200_from_base800_A", "ws0_cs200_from_base800_ulv1"):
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
        ov_ok = [p == q for p, q in zip(pred, q_ids200)]
        slice_audit[name] = {
            "overall_R1": round(float(np.mean(ov_ok) * 100), 2),
            "diff_seen_128_n": len(seen_ok),
            "diff_seen_128_R1": round(float(np.mean(seen_ok) * 100), 2),
            "double_unseen_36_n": len(unseen_ok),
            "double_unseen_36_R1": round(float(np.mean(unseen_ok) * 100), 2),
        }
        print(f"  {name:28s} | All={slice_audit[name]['overall_R1']:5.2f}% | Diff-Seen 128={slice_audit[name]['diff_seen_128_R1']:5.2f}% (n={len(seen_ok)}) | Double-Unseen 36={slice_audit[name]['double_unseen_36_R1']:5.2f}% (n={len(unseen_ok)})")

    # 3. Geometry stress test (600 volume val crops)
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
    for name in NEW_RUNS:
        cp = ckpt_root / name / "best.pt"
        if not cp.exists():
            continue
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(ck["trainable"])
        model.eval()
        gs, gv = encode_zv_zs(model, g_recs, dev, 0.0, 0.0, False, (128, 128, 128), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        st_v, st_s, st_r, cached = [], [], [], []
        for sf in stretch_factors:
            qs, qv = encode_zv_zs(model, q_recs_v, dev, sf, 0.0, False, (128, 128, 128), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            cached.append((qs, qv))
            sv = qv @ gv.T
            ss = qs @ gs.T
            st_v.append(round(float(sv[np.arange(len(gt)), gt].mean()), 4))
            st_s.append(round(float(ss[np.arange(len(gt)), gt].mean()), 4))
            st_r.append(round(float((np.argmax(sv, axis=1) == gt).mean() * 100.0), 2))
        q0_s, q0_v = cached[2]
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
        print(f"  {name:28s} | z_vol@0={st_r[2]:5.2f}% | -20% drop={dm20:.4f} ({sens:.2f}x) | s_m20={1-self_s[0]:.4f} | tilt12={-tdrop:+.2f} pp")

    out_json = m_dir / "warmstart_day0_audit.json"
    out_json.write_text(json.dumps({"audit": audit, "slice_audit": slice_audit, "geometry": geom}, indent=2), encoding="utf-8")
    print(f"Saved {out_json}")

    # 4. Two-panel comparison figure
    mdd = root / "results/1k/metrics/v4_dual_decoder/stress"
    mul = root / "results/1k/metrics/v4_unlocked/stress"
    ms = root / "results/1k/metrics/v4_siglip2/stress"
    mdj = root / "results/1k/metrics/v4_siglip2_djepa/stress"

    # Untuned vanilla SigLIP2-L-384 Letterbox baselines (measured on exact splits)
    van_cs200 = {"overall": {"R@1": 75.58}, "volume": {"R@1": 69.03}, "flavor": {"R@1": 70.77}, "volume_type_microtext": {"R@1": 63.14}}
    van_u40 = {"overall": {"R@1": 68.63}, "volume": {"R@1": 60.04}, "flavor": {"R@1": 77.53}, "volume_type_microtext": {"R@1": 70.89}}

    panels = [
        ("coldstart_200 (n=1,765): Disjoint 800-Base vs Warm-Start", [
            ("Vanilla\nLB (0-ep)", van_cs200),
            ("Scratch\nB-N384", load_j(mdd / "b384_cs0_200.json")),
            ("800-Base\n0-Shot", load_j(ms_dir / "base800_ulv1_excl_cs200.json")),
            ("WS +\nCat-Only A", load_j(ms_dir / "ws0_cs200_from_base800_A.json")),
            ("WS +\nUnlocked-V1", load_j(ms_dir / "ws0_cs200_from_base800_ulv1.json")),
            ("WS +\nB-N384 RGB", load_j(ms_dir / "ws0_cs200_from_base800_B384.json")),
        ]),
        ("Unseen-40 (n=1,087): Double Zero-Leakage Base vs Warm-Start", [
            ("Vanilla\nLB (0-ep)", van_u40),
            ("880-Base A\n(0-Shot)", load_j(ms / "unseen1k_s2l_v4_full.json")),
            ("880-Base V1\n(0-Shot)", load_j(mul / "ulv1_unseen1k.json")),
            ("WS(V1) +\nCat-Only A", load_j(ms_dir / "ws0_u40_from_ulv1_A.json")),
            ("WS(V1) +\nUnlocked-V1", load_j(ms_dir / "ws0_u40_from_ulv1_ulv1.json")),
            ("WS(A) +\nB-N384 RGB", load_j(ms_dir / "ws0_u40_from_A_B384.json")),
            ("WS(V1) +\nB-N384 RGB", load_j(ms_dir / "ws0_u40_from_ulv1_B384.json")),
        ]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(16.8, 5.9))
    for ax, (title, items) in zip(axes, panels):
        items = [(l, d) for l, d in items if d is not None]
        x = np.arange(len(items)); w = 0.20
        bo = ax.bar(x - 1.5 * w, [d["overall"]["R@1"] for _, d in items], w, label="Overall R@1", color="#2ca02c", alpha=0.9)
        bv = ax.bar(x - 0.5 * w, [d["volume"]["R@1"] for _, d in items], w, label="Volume R@1", color="#d62728", alpha=0.92)
        bf = ax.bar(x + 0.5 * w, [d["flavor"]["R@1"] for _, d in items], w, label="Flavor R@1", color="#1f77b4", alpha=0.9)
        bm = ax.bar(x + 1.5 * w, [d["volume_type_microtext"]["R@1"] for _, d in items], w, label="MicroText R@1", color="#ff7f0e", alpha=0.9)
        for rect, col in ((bo, "#145a14"), (bv, "#8b0000")):
            for r in rect:
                h = r.get_height()
                ax.text(r.get_x() + r.get_width() / 2, h + 0.5, f"{h:.1f}", ha="center", va="bottom", fontsize=6.6, color=col, fontweight="bold")
        lo = max(45, min(min(d["volume"]["R@1"], d["volume_type_microtext"]["R@1"]) for _, d in items) - 8)
        hi = min(100, max(max(d["overall"]["R@1"], d["flavor"]["R@1"]) for _, d in items) + 7)
        ax.set_ylim(lo, hi)
        ax.set_xticks(x); ax.set_xticklabels([l for l, _ in items], fontsize=7.6)
        ax.set_ylabel("R@1 (%)")
        ax.set_title(title, pad=28, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=4, fontsize=7.4, frameon=False)
    out_png = root / "results/1k/figures/warmstart_day0_b384.png"
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
