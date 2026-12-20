"""Generate publication-grade summary figures for VolDec 1,000-SKU Report:
1. results/1k/figures/twin_cliff_1k.png
2. results/1k/figures/qualitative_1k_cases.png
"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path("/datadrive/haoyu/VolDec")
METRICS = ROOT / "results" / "1k" / "metrics"
FIGS = ROOT / "results" / "1k" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def make_twin_cliff_1k():
    ocr = load_json(METRICS / "ocr_cascade_1k.json")
    entries = [
        ("DINOv2-S/14\n(Zero-Shot)", load_json(METRICS / "b2_1k_dinov2_zeroshot.json")),
        ("Cat2Real\nResize", load_json(METRICS / "b1_1k_cat2real_resize.json")),
        ("Cat2Real\nLetterbox", load_json(METRICS / "b1_1k_cat2real_letterbox.json")),
        ("B3 Single\n(LoRA FT)", load_json(METRICS / "b3_1k_single.json")),
        ("VolDec-v2\n(GrayDrop 12ep)", load_json(METRICS / "voldec_1k_no_diff.json")),
        ("B3' Forced\nResize (16ep)", load_json(METRICS / "b3p_1k_forced_resize.json")),
        ("VolDec-v2\nNo-CD (16ep)", load_json(METRICS / "voldec_1k_nocd_matched.json")),
        ("VolDec-v2\n+FT-Diff (16ep)", load_json(METRICS / "voldec_1k_nocd_plus_diff.json")),
    ]
    entries = [(lbl, d) for lbl, d in entries if d is not None]
    labels = [e[0] for e in entries]
    x = np.arange(len(labels))
    w = 0.22

    easy_r1 = [e[1]["easy"]["R@1"] for e in entries]
    flav_r1 = [e[1]["flavor"]["R@1"] for e in entries]
    vol_r1 = [e[1]["volume"]["R@1"] for e in entries]
    vol_r5 = [e[1]["volume"]["R@5"] for e in entries]
    vol_tsr = [e[1]["volume"]["TSR"] for e in entries]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.4), gridspec_kw={"width_ratios": [1.45, 1.0]})

    ax1.bar(x - w, easy_r1, w, label="Easy-500 R@1", color="#2ca02c", alpha=0.9)
    ax1.bar(x, flav_r1, w, label="Flavor-250 R@1", color="#1f77b4", alpha=0.9)
    b3 = ax1.bar(x + w, vol_r1, w, label="Volume-250 R@1", color="#d62728", alpha=0.92)
    ax1.plot(x + w, vol_r5, "k^--", ms=5.5, lw=1.2, label="Volume-250 R@5 (Recall Ceiling)")
    if ocr:
        ax1.axhline(ocr["estimated_cascade_volume_r1_pct"], color="#ff7f0e", ls=":", lw=1.8,
                    label=f"Cat2Real + RapidOCR Vol ({ocr['estimated_cascade_volume_r1_pct']:.1f}%)")

    for rect in b3:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom",
                 fontsize=7.2, color="#8b0000", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.8)
    ax1.set_ylim(10, 108)
    ax1.set_ylabel("Retrieval Accuracy (%)")
    ax1.set_title("1,000-SKU Seen Benchmark (8,559 Queries): Volume 'Twin Cliff'")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=7.8, framealpha=0.92)

    bars_tsr = ax2.bar(x, vol_tsr, 0.58, color=["#7f7f7f", "#d62728", "#e377c2", "#ff7f0e", "#9467bd", "#17becf", "#2ca02c", "#1f77b4"][:len(x)])
    for rect in bars_tsr:
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 0.5, f"{h:.1f}%", ha="center", va="bottom",
                 fontsize=7.8, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.5, rotation=18, ha="right")
    ax2.set_ylim(0, max(vol_tsr) + 5)
    ax2.set_ylabel("Twin Substitution Rate (%) ↓")
    ax2.set_title("Volume-250 Twin Substitution Rate (TSR)\n(Wrong Sibling Inside Same Cluster)")
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out = FIGS / "twin_cliff_1k.png"
    plt.savefig(out, dpi=180)
    plt.close()
    print(f"Saved {out}")


def make_qualitative_1k():
    with open(ROOT / "data" / "mvp1000" / "skus.csv", encoding="utf-8") as f:
        skus = {r["sku_id"]: r for r in csv.DictReader(f)}
    with open(ROOT / "data" / "mvp1000" / "val_crops.csv", encoding="utf-8") as f:
        va = list(csv.DictReader(f))

    vd_p = ROOT / "results" / "1k" / "checkpoints" / "voldec_1k_nocd_plus_diff" / "val_preds.npz"
    b3_p = ROOT / "results" / "1k" / "checkpoints" / "b3_1k_single" / "val_preds.npz"
    if not vd_p.exists() or not b3_p.exists():
        print("Missing 1K val_preds.npz; skipping qualitative_1k_cases.png")
        return

    vd_pred = np.load(vd_p, allow_pickle=True)["pred"].tolist()
    b3_pred = np.load(b3_p, allow_pickle=True)["pred"].tolist()

    wins = {}
    fails = []
    for i, r in enumerate(va):
        gt = r["product_id"]
        cid = skus[gt]["cluster_id"]
        if r["slice"] in ("volume", "flavor") and b3_pred[i] != gt and vd_pred[i] == gt:
            if cid not in wins:
                wins[cid] = (r, b3_pred[i], vd_pred[i])
        elif r["slice"] == "volume" and vd_pred[i] != gt and len(fails) < 2:
            fails.append((r, b3_pred[i], vd_pred[i]))

    # Pick 6 diverse wins (4 volume + 2 flavor) + 2 honest failure cases
    vol_wins = [v for v in wins.values() if skus[v[0]["product_id"]]["slice"] == "volume"][:4]
    flav_wins = [v for v in wins.values() if skus[v[0]["product_id"]]["slice"] == "flavor"][:2]
    cases = [(c, "WIN") for c in (vol_wins + flav_wins)] + [(c, "FAIL") for c in fails]
    if not cases:
        return

    cell, pad = 120, 8
    headers = ["Query (Real Crop)", "True Catalog SKU", "B3 Single Pred", "VolDec+Diff Pred"]
    W = 245 + len(headers) * (cell + pad) + 12
    H = 38 + len(cases) * (cell + pad) + 12
    canvas = Image.new("RGB", (W, H), (250, 251, 252))
    draw = ImageDraw.Draw(canvas)
    for ci, htxt in enumerate(headers):
        draw.text((250 + ci * (cell + pad), 10), htxt, fill=(25, 45, 80))

    for ri, ((r, bp, vp), kind) in enumerate(cases):
        gt = r["product_id"]
        y = 38 + ri * (cell + pad)
        info = f"[{kind}] {skus[gt]['slice'].upper()} | {skus[gt]['cluster_id']}\nGT: {gt}\n{skus[gt]['sku_name'][:30]}\nB3-> {bp}\nVolDec-> {vp}"
        draw.text((8, y + 12), info, fill=(20, 20, 20) if kind == "WIN" else (160, 20, 20))
        paths = [r["local_path"], skus[gt]["primary_catalog_path"], skus[bp]["primary_catalog_path"], skus[vp]["primary_catalog_path"]]
        outlines = [
            (120, 120, 130),
            (0, 120, 215),
            (30, 155, 50) if bp == gt else (210, 40, 40),
            (30, 155, 50) if vp == gt else (210, 40, 40),
        ]
        for ci, (p, ol) in enumerate(zip(paths, outlines)):
            x = 245 + ci * (cell + pad)
            im = Image.open(p).convert("RGB")
            im.thumbnail((cell, cell), Image.BICUBIC)
            tile = Image.new("RGB", (cell, cell), (255, 255, 255))
            tile.paste(im, ((cell - im.width) // 2, (cell - im.height) // 2))
            canvas.paste(tile, (x, y))
            draw.rectangle([x, y, x + cell - 1, y + cell - 1], outline=ol, width=3 if ci >= 2 else 2)

    out = FIGS / "qualitative_1k_cases.png"
    canvas.save(out, quality=92)
    print(f"Saved {out} ({len(cases)} cases)")


def main():
    make_twin_cliff_1k()
    make_qualitative_1k()


if __name__ == "__main__":
    main()
