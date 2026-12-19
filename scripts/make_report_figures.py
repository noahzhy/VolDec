"""Generate publication-grade summary figures for VolDec MVP Report:
1. results/figures/twin_cliff_comparison.png
2. results/figures/stress_tests_comparison.png
3. results/figures/qualitative_cases.png
"""

import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path("/datadrive/haoyu/VolDec")
METRICS = ROOT / "results" / "metrics"
STRESS = METRICS / "stress"
FIGS = ROOT / "results" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)


def load_json(p: Path):
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def make_twin_cliff_fig():
    ocr = load_json(METRICS / "reviewer_defense_ocr_cascade.json")
    entries = [
        ("DINOv2-S/14\n(Zero-Shot)", load_json(METRICS / "b2_dinov2_vits14_zeroshot.json")),
        ("Cat2Real\nDINOv3-384", load_json(METRICS / "b1_cat2real_dinov3_zeroshot.json")),
        ("Cat2Real\n(Letterbox)", load_json(METRICS / "b1_cat2real_dinov3_letterbox_zeroshot.json")),
        ("B3 Single\n(Fine-Tuned)", load_json(METRICS / "b3_single.json")),
        ("B3' Forced\nResize", load_json(METRICS / "b3_forced_resize.json")),
        ("VolDec\n(No Diff)", load_json(METRICS / "voldec_no_diff.json")),
        ("VolDec +\nFT-Diff (P1)", load_json(METRICS / "voldec_plus_diff.json")),
        ("VolDec +\nP1+P2 Distill", load_json(METRICS / "voldec_plus_diff_p2_distill.json")),
    ]
    entries = [(lbl, d) for lbl, d in entries if d is not None]
    labels = [e[0] for e in entries]
    x = np.arange(len(labels))
    w = 0.21

    easy_r1 = [e[1]["easy"]["R@1"] for e in entries]
    vol_r1 = [e[1]["volume"]["R@1"] for e in entries]
    flav_r1 = [e[1]["flavor"]["R@1"] for e in entries]
    vol_r5 = [e[1]["volume"]["R@5"] for e in entries]
    vol_tsr = [e[1]["volume"]["TSR"] for e in entries]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw={"width_ratios": [1.45, 1.0]})

    b1 = ax1.bar(x - w, easy_r1, w, label="Easy-50 R@1", color="#2ca02c", alpha=0.9)
    b2 = ax1.bar(x, flav_r1, w, label="Flavor-25 R@1", color="#1f77b4", alpha=0.9)
    b3 = ax1.bar(x + w, vol_r1, w, label="Volume-25 R@1", color="#d62728", alpha=0.92)
    ax1.plot(x + w, vol_r5, "k^--", ms=5.5, lw=1.2, label="Volume-25 R@5 (Recall Ceiling)")
    if ocr:
        ax1.axhline(ocr["estimated_cascade_volume_r1_pct"], color="#ff7f0e", ls=":", lw=1.8,
                    label=f"Cat2Real + RapidOCR Vol ({ocr['estimated_cascade_volume_r1_pct']:.1f}%)")

    for rect in b3:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0, color="#8b0000", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylim(35, 108)
    ax1.set_ylabel("Retrieval Accuracy (%)")
    ax1.set_title("MVP-100 Seen-SKU Benchmark: The Volume 'Twin Cliff'")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=7.8, framealpha=0.92)

    bars_tsr = ax2.bar(x, vol_tsr, 0.58, color=["#7f7f7f", "#d62728", "#e377c2", "#ff7f0e", "#9467bd", "#17becf", "#2ca02c", "#1f77b4"][:len(x)])
    for rect in bars_tsr:
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 0.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.6, rotation=18, ha="right")
    ax2.set_ylim(0, max(vol_tsr) + 6)
    ax2.set_ylabel("Twin Substitution Rate (%) ↓")
    ax2.set_title("Volume-25 Twin Substitution Rate (TSR)\n(Wrong Sibling Inside Same Cluster)")
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out = FIGS / "twin_cliff_comparison.png"
    plt.savefig(out, dpi=180)
    plt.close()
    print(f"Saved {out}")


def make_stress_fig():
    # Left panel: 0-Shot & 1-Shot Cold-Start Volume R@1 & Overall R@1
    cs_specs = [
        ("Cat2Real\n0-Shot", METRICS / "b1_cat2real_dinov3_zeroshot.json"),
        ("VolDec\n+Sim (0S)", STRESS / "cs0_voldec_sim.json"),
        ("VolDec\n+POSM (0S)", STRESS / "cs0_voldec_posm.json"),
        ("VolDec\n+FT-Diff (0S)", STRESS / "cs0_voldec_ftdiff.json"),
        ("B3 Single\n(1-Shot)", STRESS / "cs1_b3_single.json"),
        ("B3' Resize\n(1-Shot)", STRESS / "cs1_b3_forced_resize.json"),
        ("VolDec\nNo-Diff (1S)", STRESS / "cs1_voldec_no_diff.json"),
        ("VolDec\n+POSM (1S)", STRESS / "cs1_voldec_posm.json"),
        ("VolDec\n+FT-Diff (1S)", STRESS / "cs1_voldec_ftdiff.json"),
    ]
    cs_specs = [(lbl, load_json(p)) for lbl, p in cs_specs]
    cs_specs = [(lbl, d) for lbl, d in cs_specs if d is not None]

    # Right panel: Unseen Twin-Cluster Generalization
    un_specs = [
        ("Cat2Real\nResize", STRESS / "unseen_b1_resize.json"),
        ("Cat2Real\nLetterbox", STRESS / "unseen_b1_letterbox.json"),
        ("B3 Single\n(Unseen)", STRESS / "unseen_b3_single.json"),
        ("B3' Resize\n(Unseen)", STRESS / "unseen_b3_forced_resize.json"),
        ("VolDec\nNo-Diff", STRESS / "unseen_voldec_no_diff.json"),
        ("VolDec\n+FT-Diff", STRESS / "unseen_voldec_ftdiff.json"),
    ]
    un_specs = [(lbl, load_json(p)) for lbl, p in un_specs]
    un_specs = [(lbl, d) for lbl, d in un_specs if d is not None]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.2), gridspec_kw={"width_ratios": [1.45, 1.0]})

    if cs_specs:
        x = np.arange(len(cs_specs))
        w = 0.27
        ov = [d["overall"]["R@1"] for _, d in cs_specs]
        vo = [d["volume"]["R@1"] for _, d in cs_specs]
        mt = [d["volume_type_microtext"]["R@1"] for _, d in cs_specs]
        b_ov = ax1.bar(x - w, ov, w, label="Overall R@1", color="#1f77b4", alpha=0.9)
        b_vo = ax1.bar(x, vo, w, label="Volume-25 R@1", color="#d62728", alpha=0.92)
        b_mt = ax1.bar(x + w, mt, w, label="MicroText R@1", color="#ff7f0e", alpha=0.9)
        for rect in b_vo:
            h = rect.get_height()
            ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#8b0000")
        ax1.axvline(3.5, color="#555555", ls="--", lw=1.2)
        ax1.text(1.5, 102.5, "0-Shot (0 real crops)", ha="center", fontsize=8.5, fontweight="bold", color="#333333")
        ax1.text(6.0, 102.5, "1-Shot (1 real crop/SKU)", ha="center", fontsize=8.5, fontweight="bold", color="#333333")
        ax1.set_xticks(x)
        ax1.set_xticklabels([l for l, _ in cs_specs], fontsize=7.5)
        ax1.set_ylim(65, 106)
        ax1.set_ylabel("R@1 (%)")
        ax1.set_title("Cold-Start Stress Test: 0-Shot & 1-Shot Diffusion Gains")
        ax1.grid(axis="y", alpha=0.25)
        ax1.legend(loc="lower right", fontsize=8.0)

    if un_specs:
        x2 = np.arange(len(un_specs))
        w2 = 0.27
        ov2 = [d["overall"]["R@1"] for _, d in un_specs]
        vo2 = [d["volume"]["R@1"] for _, d in un_specs]
        fl2 = [d["flavor"]["R@1"] for _, d in un_specs]
        ax2.bar(x2 - w2, ov2, w2, label="Unseen Overall R@1", color="#1f77b4", alpha=0.9)
        bv2 = ax2.bar(x2, vo2, w2, label="Unseen Volume R@1", color="#d62728", alpha=0.92)
        ax2.bar(x2 + w2, fl2, w2, label="Unseen Flavor R@1", color="#2ca02c", alpha=0.9)
        for rect in bv2:
            h = rect.get_height()
            ax2.text(rect.get_x() + rect.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#8b0000")
        ax2.set_xticks(x2)
        ax2.set_xticklabels([l for l, _ in un_specs], fontsize=7.8)
        ax2.set_ylim(60, 105)
        ax2.set_ylabel("R@1 (%)")
        ax2.set_title("Unseen Twin-Cluster Generalization\n(8 Held-Out Clusters: 4 Vol + 4 Flav, n=376)")
        ax2.grid(axis="y", alpha=0.25)
        ax2.legend(loc="lower right", fontsize=8.0)

    plt.tight_layout()
    out = FIGS / "stress_tests_comparison.png"
    plt.savefig(out, dpi=180)
    plt.close()
    print(f"Saved {out}")


def make_qualitative_fig():
    """Find real val crops where Cat2Real-DINOv3-384 fails (TSR swap) but VolDec+Diff gets it RIGHT!"""
    with open(ROOT / "data" / "mvp100" / "skus.csv", encoding="utf-8") as f:
        skus = {r["sku_id"]: r for r in csv.DictReader(f)}
    with open(ROOT / "data" / "mvp100" / "val_crops.csv", encoding="utf-8") as f:
        va = list(csv.DictReader(f))

    # Load saved VolDec+Diff arrays
    vd_npz = ROOT / "results" / "checkpoints" / "voldec_plus_diff" / "val_eval_arrays.npz"
    b3_npz = ROOT / "results" / "checkpoints" / "b3_single" / "val_eval_arrays.npz"
    if not vd_npz.exists() or not b3_npz.exists():
        print("Missing val_eval_arrays.npz; skipping qualitative grid.")
        return

    vd = np.load(vd_npz, allow_pickle=True)
    b3 = np.load(b3_npz, allow_pickle=True)
    g_ids = vd["g_ids"].tolist()
    q_ids = vd["q_ids"].tolist()
    g_to_i = {s: i for i, s in enumerate(g_ids)}

    b3_sim = b3["q_series"] @ b3["g_series"].T
    b3_pred = [g_ids[i] for i in np.argmax(b3_sim, axis=1)]

    # VolDec combined score (canonical weights)
    ss = vd["q_series"] @ vd["g_series"].T
    sv = vd["q_vol"] @ vd["g_vol"].T
    sd = vd["s_detail"]
    comb = ss + 0.5 * (0.4 * sv + 0.8 * sd)
    vd_pred = [g_ids[i] for i in np.argmax(comb, axis=1)]

    # Collect diverse wins where B3 single-vector swapped to a wrong twin sibling, VolDec got it RIGHT!
    wins_by_cluster = {}
    for i, r in enumerate(va):
        gt = r["product_id"]
        cid = skus[gt]["cluster_id"]
        if r["slice"] in ("volume", "flavor") and b3_pred[i] != gt and vd_pred[i] == gt:
            if cid not in wins_by_cluster or len(wins_by_cluster[cid]) < 2:
                wins_by_cluster.setdefault(cid, []).append((r, b3_pred[i], vd_pred[i]))

    cases = []
    for cid, items in sorted(wins_by_cluster.items()):
        cases.extend(items[:2])
    cases = cases[:10]
    if not cases:
        print("No B3->VolDec win cases found.")
        return

    cell = 128
    pad = 8
    headers = ["Query (Real Crop)", "True Catalog SKU", "B3 Wrong Pred (Twin!)", "VolDec+Diff Pred (OK)"]
    W = 240 + len(headers) * (cell + pad) + 12
    H = 38 + len(cases) * (cell + pad) + 12
    canvas = Image.new("RGB", (W, H), (250, 251, 252))
    draw = ImageDraw.Draw(canvas)
    for ci, htxt in enumerate(headers):
        col = (20, 120, 40) if ci == 3 else ((180, 30, 30) if ci == 2 else (25, 45, 80))
        draw.text((246 + ci * (cell + pad), 10), htxt, fill=col)

    for ri, (r, bp, vp) in enumerate(cases):
        gt = r["product_id"]
        y = 38 + ri * (cell + pad)
        info = f"{skus[gt]['slice'].upper()} | {skus[gt]['cluster_id']}\nGT: {gt}\n{skus[gt]['sku_name'][:30]}\nB3-> {bp}\nVolDec-> {vp}"
        draw.text((8, y + 14), info, fill=(20, 20, 20))
        paths = [r["local_path"], skus[gt]["primary_catalog_path"], skus[bp]["primary_catalog_path"], skus[vp]["primary_catalog_path"]]
        outlines = [(120, 120, 130), (0, 120, 215), (210, 40, 40), (30, 155, 50)]
        for ci, (p, ol) in enumerate(zip(paths, outlines)):
            x = 240 + ci * (cell + pad)
            im = Image.open(p).convert("RGB")
            im.thumbnail((cell, cell), Image.BICUBIC)
            tile = Image.new("RGB", (cell, cell), (255, 255, 255))
            tile.paste(im, ((cell - im.width) // 2, (cell - im.height) // 2))
            canvas.paste(tile, (x, y))
            draw.rectangle([x, y, x + cell - 1, y + cell - 1], outline=ol, width=3 if ci >= 2 else 2)

    out = FIGS / "qualitative_cases.png"
    canvas.save(out, quality=92)
    print(f"Saved {out} ({len(cases)} win cases)")


def main():
    make_twin_cliff_fig()
    make_stress_fig()
    make_qualitative_fig()


if __name__ == "__main__":
    main()
