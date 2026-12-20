"""Defense Experiment 4: 1-Shot-1K Cold-Start & Unseen-40-Cluster Generalization Summary.

Also keeps backwards compatibility for full V4 suite evaluation via --splits.
Usage:
  python scripts/eval_voldec_v4_suite.py --splits 1shot,unseen
  python scripts/eval_voldec_v4_suite.py --splits all --device cuda:0
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_j(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def summarize_entry(lbl: str, d: dict):
    if d is None:
        return None
    ov = d.get("overall", {})
    e = d.get("easy", {})
    v = d.get("volume", {})
    f = d.get("flavor", {})
    ar = d.get("volume_type_ar", {})
    mt = d.get("volume_type_microtext", {})
    return {
        "label": lbl,
        "overall_r1": ov.get("R@1"),
        "overall_r5": ov.get("R@5"),
        "overall_tsr": ov.get("TSR"),
        "easy_r1": e.get("R@1"),
        "volume_r1": v.get("R@1"),
        "volume_r5": v.get("R@5"),
        "volume_tsr": v.get("TSR"),
        "volume_twin_r1": v.get("TwinOnly_R@1"),
        "volume_ar_r1": ar.get("R@1"),
        "volume_mt_r1": mt.get("R@1"),
        "flavor_r1": f.get("R@1"),
        "flavor_tsr": f.get("TSR"),
    }


def run_stress_summary(root: Path, splits: set[str]):
    m1k = root / "results" / "1k" / "metrics"
    mv4 = m1k / "v4"
    out_dir = m1k / "defense"
    fig_dir = root / "results" / "1k" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    oneshot_raw = [
        ("B3 Single\n(LoRA)", "b3_single", load_j(m1k / "stress" / "cs1_1k_b3_single.json")),
        ("B3' Forced\nResize", "b3p_resize", load_j(m1k / "stress" / "cs1_1k_b3p_forced_resize.json")),
        ("VolDec-v3\nHomog", "v3_homog", load_j(m1k / "stress" / "cs1_1k_voldec_v3_homog.json")),
        ("V4 (+SigLIP2\n+JEPA)", "v4_siglip_jepa", load_j(mv4 / "stress" / "cs1_1k_voldec_v4_nodiff.json")),
        ("V4-JEPA\n(Pure Vision)", "v4_jepa", load_j(mv4 / "stress" / "cs1_1k_voldec_v4_jepa.json")),
    ]
    unseen_raw = [
        ("Cat2Real\nResize (ZS)", "zs_resize", load_j(m1k / "stress" / "unseen1k_b1_resize.json")),
        ("Cat2Real\nLetterbox (ZS)", "zs_letterbox", load_j(m1k / "stress" / "unseen1k_b1_letterbox.json")),
        ("B3 Single\n(LoRA)", "b3_single", load_j(m1k / "stress" / "unseen1k_b3_single.json")),
        ("B3' Forced\nResize", "b3p_resize", load_j(m1k / "stress" / "unseen1k_b3p_forced_resize.json")),
        ("VolDec-v3\nHomog", "v3_homog", load_j(m1k / "stress" / "unseen1k_voldec_v3_homog.json")),
        ("VolDec-v3\n+Diff1K", "v3_diff1k", load_j(m1k / "stress" / "unseen1k_voldec_v3_homog_diff1k.json")),
        ("V4 (+SigLIP2\n+JEPA)", "v4_siglip_jepa", load_j(mv4 / "stress" / "unseen1k_voldec_v4_full.json")),
        ("V4-JEPA\n(Pure Vision)", "v4_jepa", load_j(mv4 / "stress" / "unseen1k_voldec_v4_jepa.json")),
    ]

    oneshot_raw = [(l, k, d) for l, k, d in oneshot_raw if d is not None]
    unseen_raw = [(l, k, d) for l, k, d in unseen_raw if d is not None]

    payload = {"splits": sorted(splits)}
    if "1shot" in splits or "all" in splits:
        payload["oneshot_1k"] = {k: summarize_entry(l.replace("\n", " "), d) for l, k, d in oneshot_raw}
        print("=== 1-SHOT-1K SUMMARY ===")
        for k, s in payload["oneshot_1k"].items():
            print(f"  {k:16s} | O={s['overall_r1']:5.2f}% | V={s['volume_r1']:5.2f}% (TSR={s['volume_tsr']:5.2f}%, Twin={s['volume_twin_r1']:5.2f}%, AR={s['volume_ar_r1']:5.2f}%, MT={s['volume_mt_r1']:5.2f}%) | F={s['flavor_r1']:5.2f}%")

    if "unseen" in splits or "all" in splits:
        payload["unseen_40_cluster"] = {k: summarize_entry(l.replace("\n", " "), d) for l, k, d in unseen_raw}
        print("=== UNSEEN-40-CLUSTER SUMMARY ===")
        for k, s in payload["unseen_40_cluster"].items():
            print(f"  {k:16s} | O={s['overall_r1']:5.2f}% | V={s['volume_r1']:5.2f}% (TSR={s['volume_tsr']:5.2f}%, Twin={s['volume_twin_r1']:5.2f}%, AR={s['volume_ar_r1']:5.2f}%, MT={s['volume_mt_r1']:5.2f}%) | F={s['flavor_r1']:5.2f}%")

    out_json = out_dir / "stress_1shot_unseen_v4_jepa.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_json}")

    # 2-panel figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 5.6), gridspec_kw={"width_ratios": [1.0, 1.3]})

    x1 = np.arange(len(oneshot_raw))
    w1 = 0.20
    ax1.bar(x1 - 1.5 * w1, [d["overall"]["R@1"] for _, _, d in oneshot_raw], w1, label="Overall R@1", color="#2ca02c", alpha=0.9)
    ax1.bar(x1 - 0.5 * w1, [d["flavor"]["R@1"] for _, _, d in oneshot_raw], w1, label="Flavor-250 R@1", color="#1f77b4", alpha=0.9)
    bv1 = ax1.bar(x1 + 0.5 * w1, [d["volume"]["R@1"] for _, _, d in oneshot_raw], w1, label="Volume-250 R@1", color="#d62728", alpha=0.92)
    ax1.bar(x1 + 1.5 * w1, [d["volume_type_microtext"]["R@1"] for _, _, d in oneshot_raw], w1, label="MicroText R@1", color="#ff7f0e", alpha=0.88)
    for rect in bv1:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom",
                 fontsize=7.6, color="#8b0000", fontweight="bold")
    ax1.axhline(79.5, color="#8b0000", ls=":", lw=1.2, alpha=0.7, label="Target Vol 79.5%")
    ax1.set_xticks(x1)
    ax1.set_xticklabels([l for l, _, _ in oneshot_raw], fontsize=7.9)
    ax1.set_ylim(60, 102)
    ax1.set_ylabel("Retrieval Accuracy R@1 (%)")
    ax1.set_title("1-Shot-1K Cold-Start (8,559 Queries)\n1 Real Training Crop / SKU vs 1,000 Catalog", pad=42)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=7.0, frameon=False)

    x2 = np.arange(len(unseen_raw))
    w2 = 0.24
    ax2.bar(x2 - w2, [d["overall"]["R@1"] for _, _, d in unseen_raw], w2, label="Overall R@1 (n=1,087)", color="#2ca02c", alpha=0.9)
    ax2.bar(x2, [d["flavor"]["R@1"] for _, _, d in unseen_raw], w2, label="Unseen Flavor (n=534)", color="#1f77b4", alpha=0.9)
    bv2 = ax2.bar(x2 + w2, [d["volume"]["R@1"] for _, _, d in unseen_raw], w2, label="Unseen Volume (n=553)", color="#d62728", alpha=0.92)
    for rect in bv2:
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom",
                 fontsize=7.3, color="#8b0000", fontweight="bold")
    ax2.axhline(66.0, color="#8b0000", ls=":", lw=1.2, alpha=0.7, label="Target Vol 66.0%")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([l for l, _, _ in unseen_raw], fontsize=7.4)
    ax2.set_ylim(50, 98)
    ax2.set_ylabel("Retrieval Accuracy R@1 (%)")
    ax2.set_title("Unseen-40-Cluster-1K Generalization (20 Vol + 20 Flav Clusters)\nFull 1,000-SKU Catalog Gallery", pad=30)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, fontsize=7.0, frameon=False)

    plt.tight_layout()
    out_fig = fig_dir / "defense_4_stress_1shot_unseen.png"
    plt.savefig(out_fig, dpi=180)
    plt.close()
    print(f"Saved {out_fig}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/datadrive/haoyu/VolDec"))
    ap.add_argument("--splits", default="1shot,unseen", help="Comma-separated: 1shot,unseen,all")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    splits = {s.strip().lower() for s in args.splits.split(",") if s.strip()}
    run_stress_summary(args.root, splits)


if __name__ == "__main__":
    main()
