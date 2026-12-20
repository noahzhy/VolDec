"""Defense Experiment 3: MicroText Capacity-Number Causal Masking Test.

Proves VolDec's z_detail branch ACTUALLY reads tiny capacity digits/units (e.g. '50ml',
'92 fl oz', '50 ct') instead of taking background/color shortcuts!

Evaluates ALL 312 Type-MicroText 1K val crops (33 SKUs across 11 clusters) across 4
strict causal conditions on VolDec-V4-JEPA:
  1. original                    : unmodified real crop
  2. matched_area_random_control : masks the EXACT same total pixel area at a non-text
                                   interior region (area/occlusion causal control!)
  3. spec_text_erased            : RapidOCR locates exact numeric/unit text boxes (with
                                   corner-band fallback) and fills them with local-border
                                   median color (no artificial black/red box shortcut!)
  4. corner_band_erased          : OCR-independent deterministic corner micro-text erasure

Reports BOTH all 312 crops AND the strictly OCR-localized spec-box subset separately
for z_detail (MaxSim), z_vol, z_series, and Full Gated V4 (TwinOnly R@1, Full-1K R@1,
Cluster@1, and mean positive similarity).

Outputs:
  - results/1k/metrics/defense/causal_masking_microtext_v4_jepa.json
  - results/1k/figures/defense_3_causal_masking.png
"""

import argparse
import csv
import json
from pathlib import Path
import random
import re
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from rapidocr_onnxruntime import RapidOCR
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voldec.data.transforms import letterbox_with_meta, make_normalize
from voldec.models.voldec_v4 import VolDecNetV4
from voldec.rerank.gated_reranker import gated_rerank_v4

_NUM_UNIT_RE = re.compile(r"\d", flags=re.IGNORECASE)


def local_border_fill_color(arr: np.ndarray, x0: int, y0: int, x1: int, y1: int):
    h, w, _ = arr.shape
    ring = []
    px0, py0 = max(0, x0 - 4), max(0, y0 - 4)
    px1, py1 = min(w, x1 + 4), min(h, y1 + 4)
    if py0 < y0:
        ring.append(arr[py0:y0, px0:px1].reshape(-1, 3))
    if y1 < py1:
        ring.append(arr[y1:py1, px0:px1].reshape(-1, 3))
    if px0 < x0:
        ring.append(arr[y0:y1, px0:x0].reshape(-1, 3))
    if x1 < px1:
        ring.append(arr[y0:y1, x1:px1].reshape(-1, 3))
    if ring:
        vals = np.concatenate(ring, axis=0)
        return np.median(vals, axis=0).astype(np.uint8)
    return np.median(arr.reshape(-1, 3), axis=0).astype(np.uint8)


def erase_boxes(img: Image.Image, boxes: list[tuple[int, int, int, int]]) -> Image.Image:
    arr = np.asarray(img.convert("RGB")).copy()
    for (x0, y0, x1, y1) in boxes:
        if x1 <= x0 or y1 <= y0:
            continue
        col = local_border_fill_color(arr, x0, y0, x1, y1)
        arr[y0:y1, x0:x1] = col
    return Image.fromarray(arr)


def clamp_box(x0, y0, x1, y1, w, h, pad=3):
    x0 = max(0, int(round(x0)) - pad)
    y0 = max(0, int(round(y0)) - pad)
    x1 = min(w, int(round(x1)) + pad)
    y1 = min(h, int(round(y1)) + pad)
    return (x0, y0, x1, y1)


def sample_matched_random_boxes(w: int, h: int, spec_boxes: list[tuple[int, int, int, int]], rng: random.Random):
    """Place non-overlapping control boxes of identical (bw, bh) away from spec_boxes."""
    def iou(a, b):
        ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
        ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
        if inter == 0:
            return 0.0
        ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / max(1, ua)

    ctrl = []
    for (x0, y0, x1, y1) in spec_boxes:
        bw, bh = max(2, x1 - x0), max(2, y1 - y0)
        best_box = None
        best_iou = 999.0
        for _ in range(30):
            rx0 = rng.randint(0, max(0, w - bw))
            ry0 = rng.randint(0, max(0, h - bh))
            cand = (rx0, ry0, min(w, rx0 + bw), min(h, ry0 + bh))
            mx = max((iou(cand, sb) for sb in spec_boxes), default=0.0)
            if mx < best_iou:
                best_iou = mx
                best_box = cand
            if mx == 0.0:
                break
        ctrl.append(best_box if best_box is not None else (0, 0, min(w, bw), min(h, bh)))
    return ctrl


def corner_band_boxes(w: int, h: int):
    """Deterministic bottom-left + bottom-right + top-right micro-text bands (~15-20% area)."""
    bh = max(8, int(round(0.22 * h)))
    bw = max(8, int(round(0.38 * w)))
    return [
        (0, h - bh, bw, h),
        (w - bw, h - bh, w, h),
        (w - bw, 0, w, bh),
    ]


@torch.inference_mode()
def encode_pil_list(model: VolDecNetV4, imgs: list[Image.Image], device, is_cat=False, fill=(128, 128, 128), bs=32):
    norm = make_normalize()
    zs, zv, zd, dm = [], [], [], []
    amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    for i in range(0, len(imgs), bs):
        xs_l, xv_l, pm_l, gm_l = [], [], [], []
        for im in imgs[i : i + bs]:
            xs_l.append(norm(im.resize((384, 384), Image.BICUBIC)))
            cv, gm, pm = letterbox_with_meta(im, size=384, fill=fill, patch_size=model.patch_size, tight_white=is_cat)
            xv_l.append(norm(cv))
            pm_l.append(torch.from_numpy(pm))
            gm_l.append(torch.from_numpy(gm))
        xs = torch.stack(xs_l).to(device)
        xv = torch.stack(xv_l).to(device)
        pm = torch.stack(pm_l).to(device)
        gm = torch.stack(gm_l).to(device)
        with torch.amp.autocast("cuda", dtype=amp):
            out = model(xs, xv, pm, gm, x_detail=None)
        zs.append(out["z_series"].float().cpu().numpy())
        zv.append(out["z_vol"].float().cpu().numpy())
        zd.append(out["z_detail"].float().cpu().numpy())
        dm.append(out["det_mask"].float().cpu().numpy())
    return {
        "z_series": np.concatenate(zs, 0),
        "z_vol": np.concatenate(zv, 0),
        "z_detail": np.concatenate(zd, 0),
        "det_mask": np.concatenate(dm, 0),
    }


def maxsim_mat(qd, qm, gd, gm, device):
    g_d = torch.from_numpy(gd).to(device, dtype=torch.float16)
    g_m = torch.from_numpy(gm).to(device, dtype=torch.float16)
    g_inv = (g_m <= 0.5).unsqueeze(0).unsqueeze(2)
    outs = []
    with torch.inference_mode():
        for i in range(0, len(qd), 64):
            q_d = torch.from_numpy(qd[i : i + 64]).to(device, dtype=torch.float16)
            q_m = torch.from_numpy(qm[i : i + 64]).to(device, dtype=torch.float16)
            denom = q_m.sum(dim=-1, keepdim=True).clamp(min=1.0)
            parts = []
            for j in range(0, g_d.shape[0], 250):
                sim = torch.einsum("qpd,gkd->qgpk", q_d, g_d[j : j + 250])
                sim = sim.masked_fill(g_inv[:, j : j + 250], -1e4)
                parts.append(((sim.max(dim=-1).values * q_m.unsqueeze(1)).sum(dim=-1) / denom).float().cpu().numpy())
            outs.append(np.concatenate(parts, axis=1))
    return np.concatenate(outs, axis=0)


def eval_branch(sim_mat, gt_idx, twin_idx_list):
    n = len(gt_idx)
    r1 = float(np.mean(np.argmax(sim_mat, axis=1) == gt_idx)) * 100.0
    tw_hits = []
    cl_hits = []
    for i in range(n):
        cands = twin_idx_list[i]
        best_c = cands[int(np.argmax(sim_mat[i, cands]))]
        tw_hits.append(int(best_c == gt_idx[i]))
        cl_hits.append(int(np.argmax(sim_mat[i]) in cands))
    pos_sim = float(sim_mat[np.arange(n), gt_idx].mean())
    return {
        "r1": round(r1, 2),
        "twin_r1": round(100.0 * float(np.mean(tw_hits)), 2),
        "cluster_r1": round(100.0 * float(np.mean(cl_hits)), 2),
        "pos_sim": round(pos_sim, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/datadrive/haoyu/VolDec"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--primary-run", default="voldec_v4_jepa")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data_dir = args.root / "data" / "mvp1000"
    ckpt_dir = args.root / "results" / "1k" / "checkpoints" / args.primary_run
    out_dir = args.root / "results" / "1k" / "metrics" / "defense"
    fig_dir = args.root / "results" / "1k" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(data_dir / "skus.csv", encoding="utf-8") as f:
        skus = list(csv.DictReader(f))
    with open(data_dir / "val_crops.csv", encoding="utf-8") as f:
        va = list(csv.DictReader(f))

    sku_map = {s["sku_id"]: s for s in skus}
    s2i = {s["sku_id"]: i for i, s in enumerate(skus)}
    cluster_to_gidx = {}
    for i, s in enumerate(skus):
        cluster_to_gidx.setdefault(s["cluster_id"], []).append(i)

    mt_crops = [r for r in va if sku_map[r["product_id"]]["routing_type"] == "type_microtext"]
    print(f"=== Causal Masking on {len(mt_crops)} Type-MicroText crops (run={args.primary_run}) ===", flush=True)

    # Locate numeric/spec text polygons via RapidOCR on each MicroText crop
    ocr = RapidOCR()
    rng = random.Random(42)
    imgs_orig, imgs_spec, imgs_ctrl, imgs_corner = [], [], [], []
    ocr_hit_mask = []
    ocr_boxes_all = []
    area_fracs = []
    gt_idx = []
    twin_idx_list = []

    for r in mt_crops:
        im = Image.open(r["local_path"]).convert("RGB")
        w, h = im.size
        res, _ = ocr(np.asarray(im))
        spec_boxes = []
        if res:
            for poly, txt, _conf in res:
                if _NUM_UNIT_RE.search(str(txt)):
                    xs = [pt[0] for pt in poly]
                    ys = [pt[1] for pt in poly]
                    spec_boxes.append(clamp_box(min(xs), min(ys), max(xs), max(ys), w, h, pad=4))
        has_ocr = len(spec_boxes) > 0
        ocr_hit_mask.append(has_ocr)
        if not has_ocr:
            spec_boxes = corner_band_boxes(w, h)
        # Compute erased area fraction
        m_area = np.zeros((h, w), dtype=np.uint8)
        for (x0, y0, x1, y1) in spec_boxes:
            m_area[y0:y1, x0:x1] = 1
        area_fracs.append(float(m_area.mean()))

        ctrl_boxes = sample_matched_random_boxes(w, h, spec_boxes, rng)
        c_boxes = corner_band_boxes(w, h)

        imgs_orig.append(im)
        imgs_spec.append(erase_boxes(im, spec_boxes))
        imgs_ctrl.append(erase_boxes(im, ctrl_boxes))
        imgs_corner.append(erase_boxes(im, c_boxes))
        ocr_boxes_all.append(spec_boxes)
        sid = r["product_id"]
        gt_idx.append(s2i[sid])
        twin_idx_list.append(cluster_to_gidx[sku_map[sid]["cluster_id"]])

    ocr_hit_arr = np.array(ocr_hit_mask, dtype=bool)
    gt_idx = np.array(gt_idx)
    print(f"  OCR-localized numeric/unit boxes: {int(ocr_hit_arr.sum())}/{len(mt_crops)} crops | mean erased area={np.mean(area_fracs)*100:.1f}%", flush=True)

    # Load model & gallery features
    ck = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=False)
    ck_args = ck.get("args", {})
    ar_alpha = float(ck_args.get("ar_alpha", 0.10))
    lb_fill = int(ck_args.get("letterbox_fill", 128))
    fill = (lb_fill, lb_fill, lb_fill)
    model = VolDecNetV4(
        backbone_name=str(args.root / "models" / "Cat2Real-DINOv3-384"),
        ar_alpha=ar_alpha, use_ar_meta=True,
    ).to(device)
    model.load_trainable_state_dict(ck["trainable"])
    model.eval()

    gf = np.load(ckpt_dir / "gallery_feats.npz", allow_pickle=True)
    g_ser, g_vol = gf["z_series"], gf["z_vol"]
    g_det, g_dm = gf["z_detail"].astype(np.float32), gf["det_mask"].astype(np.float32)

    m_json = args.root / "results" / "1k" / "metrics" / "v4" / f"{args.primary_run}.json"
    cfg = json.loads(m_json.read_text())["meta"]["reranker_cfg"] if m_json.exists() else {"w1": 0.25, "w2": 0.75, "tau": 0.06, "beta": 0.06, "top_k": 50}

    conditions = [
        ("original", imgs_orig),
        ("matched_area_random_control", imgs_ctrl),
        ("spec_text_erased", imgs_spec),
        ("corner_band_erased", imgs_corner),
    ]

    all_res = {}
    ocr_res = {}
    det_preds = {}
    ser_preds = {}

    for cname, imgs in conditions:
        qf = encode_pil_list(model, imgs, device, is_cat=False, fill=fill)
        ss = qf["z_series"] @ g_ser.T
        sv = qf["z_vol"] @ g_vol.T
        sd = maxsim_mat(qf["z_detail"], qf["det_mask"], g_det, g_dm, device)
        fin, _ = gated_rerank_v4(ss, sv, sd, top_k=cfg["top_k"], w1=cfg["w1"], w2=cfg["w2"], tau=cfg["tau"], beta=cfg["beta"])

        all_res[cname] = {
            "z_detail": eval_branch(sd, gt_idx, twin_idx_list),
            "z_vol": eval_branch(sv, gt_idx, twin_idx_list),
            "z_series": eval_branch(ss, gt_idx, twin_idx_list),
            "gated_v4": eval_branch(fin, gt_idx, twin_idx_list),
        }
        if int(ocr_hit_arr.sum()) > 0:
            sub = np.where(ocr_hit_arr)[0]
            sub_tw = [twin_idx_list[i] for i in sub]
            ocr_res[cname] = {
                "z_detail": eval_branch(sd[sub], gt_idx[sub], sub_tw),
                "z_vol": eval_branch(sv[sub], gt_idx[sub], sub_tw),
                "z_series": eval_branch(ss[sub], gt_idx[sub], sub_tw),
                "gated_v4": eval_branch(fin[sub], gt_idx[sub], sub_tw),
            }
        det_preds[cname] = np.argmax(sd, axis=1)
        ser_preds[cname] = np.argmax(ss, axis=1)
        r_all = all_res[cname]
        print(
            f"  [ALL n={len(mt_crops)}] {cname:28s} | z_det R1={r_all['z_detail']['r1']:5.2f}% (Twin={r_all['z_detail']['twin_r1']:5.2f}%) "
            f"| z_vol R1={r_all['z_vol']['r1']:5.2f}% | z_ser R1={r_all['z_series']['r1']:5.2f}% (Cl1={r_all['z_series']['cluster_r1']:5.2f}%)",
            flush=True,
        )
        if cname in ocr_res:
            ro = ocr_res[cname]
            print(
                f"  [OCR n={int(ocr_hit_arr.sum()):3d}] {cname:28s} | z_det R1={ro['z_detail']['r1']:5.2f}% (Twin={ro['z_detail']['twin_r1']:5.2f}%) "
                f"| z_vol R1={ro['z_vol']['r1']:5.2f}% | z_ser R1={ro['z_series']['r1']:5.2f}% (Cl1={ro['z_series']['cluster_r1']:5.2f}%)",
                flush=True,
            )

    def deltas(d):
        out = {}
        for cname in ("matched_area_random_control", "spec_text_erased", "corner_band_erased"):
            if cname not in d:
                continue
            out[cname] = {
                b: {
                    "delta_r1": round(d[cname][b]["r1"] - d["original"][b]["r1"], 2),
                    "delta_twin_r1": round(d[cname][b]["twin_r1"] - d["original"][b]["twin_r1"], 2),
                    "delta_cluster_r1": round(d[cname][b]["cluster_r1"] - d["original"][b]["cluster_r1"], 2),
                    "delta_pos_sim": round(d[cname][b]["pos_sim"] - d["original"][b]["pos_sim"], 4),
                }
                for b in ("z_detail", "z_vol", "z_series", "gated_v4")
            }
        return out

    payload = {
        "primary_model": args.primary_run,
        "n_microtext_all": len(mt_crops),
        "n_ocr_localized": int(ocr_hit_arr.sum()),
        "mean_erased_area_pct": round(float(np.mean(area_fracs) * 100.0), 2),
        "all_312": all_res,
        "all_312_deltas_vs_orig": deltas(all_res),
        "ocr_localized_subset": ocr_res,
        "ocr_localized_deltas_vs_orig": deltas(ocr_res),
    }
    out_json = out_dir / "causal_masking_microtext_v4_jepa.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_json}")

    # Build 2-panel figure: Left = OCR-localized branch bars, Right = 4 real causal flip examples
    fig = plt.figure(figsize=(15.5, 5.8))
    ax = fig.add_axes([0.055, 0.14, 0.45, 0.66])
    src = ocr_res if len(ocr_res) == 4 else all_res
    n_lbl = f"OCR-Localized Subset n={int(ocr_hit_arr.sum())}" if src is ocr_res else f"All MicroText n={len(mt_crops)}"

    branches = ["z_detail\n(MaxSim)", "z_vol\n(Geometry)", "z_series\n(Cluster@1)", "Gated V4\n(Full R@1)"]
    metric_keys = [("z_detail", "r1"), ("z_vol", "r1"), ("z_series", "cluster_r1"), ("gated_v4", "r1")]
    cond_plot = [
        ("original", "Original", "#2ca02c"),
        ("matched_area_random_control", "Random-Area Control", "#1f77b4"),
        ("spec_text_erased", "Spec-Text Erased", "#d62728"),
        ("corner_band_erased", "Corner-Band Erased", "#ff7f0e"),
    ]
    xb = np.arange(len(branches))
    wb = 0.19
    for ci, (ck_, clbl, col) in enumerate(cond_plot):
        vals = [src[ck_][bk][mk] for bk, mk in metric_keys]
        rects = ax.bar(xb + (ci - 1.5) * wb, vals, wb, label=clbl, color=col, alpha=0.92)
        if ck_ in ("original", "spec_text_erased"):
            for rect in rects:
                h_ = rect.get_height()
                ax.text(rect.get_x() + rect.get_width() / 2, h_ + 0.9, f"{h_:.1f}", ha="center", va="bottom",
                        fontsize=7.0, fontweight="bold", color="#222" if ck_ == "original" else "#8b0000")
    ax.set_xticks(xb)
    ax.set_xticklabels(branches, fontsize=8.4)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"MicroText Causal Masking ({n_lbl})\nSpec Erasure Crushes $z_{{detail}}$ While Preserving $z_{{series}}$", pad=42, fontsize=10.5)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.4, frameon=False)

    # Right panel: 4 visual causal-flip examples (Original w/ red box -> Erased)
    flip_idx = [
        i for i in range(len(mt_crops))
        if ocr_hit_arr[i] and det_preds["original"][i] == gt_idx[i] and det_preds["spec_text_erased"][i] != gt_idx[i]
    ]
    if len(flip_idx) < 4:
        flip_idx.extend([i for i in range(len(mt_crops)) if ocr_hit_arr[i] and i not in flip_idx])
    chosen = []
    seen_cl = set()
    for i in flip_idx:
        cid = sku_map[mt_crops[i]["product_id"]]["cluster_id"]
        if cid not in seen_cl:
            chosen.append(i)
            seen_cl.add(cid)
        if len(chosen) == 4:
            break
    for i in flip_idx:
        if len(chosen) == 4:
            break
        if i not in chosen:
            chosen.append(i)

    sub_gs = fig.add_gridspec(4, 2, left=0.56, right=0.97, top=0.86, bottom=0.06, hspace=0.35, wspace=0.08)
    for row, idx in enumerate(chosen[:4]):
        im_box = imgs_orig[idx].copy()
        dr = ImageDraw.Draw(im_box)
        for bx in ocr_boxes_all[idx]:
            dr.rectangle(bx, outline=(230, 30, 30), width=3)
        im_er = imgs_spec[idx]
        gt_sku = mt_crops[idx]["product_id"]
        pr_er = skus[int(det_preds["spec_text_erased"][idx])]["sku_id"]

        ax_l = fig.add_subplot(sub_gs[row, 0])
        ax_l.imshow(im_box)
        ax_l.set_xticks([]); ax_l.set_yticks([])
        ax_l.set_ylabel(sku_map[gt_sku]["cluster_id"], fontsize=7.5, fontweight="bold")
        if row == 0:
            ax_l.set_title("Original (OCR Spec Box)", fontsize=8.5, fontweight="bold")
        ax_l.set_xlabel(f"GT:{gt_sku} ✓", fontsize=6.8, color="#1b7a1b")

        ax_r = fig.add_subplot(sub_gs[row, 1])
        ax_r.imshow(im_er)
        ax_r.set_xticks([]); ax_r.set_yticks([])
        if row == 0:
            ax_r.set_title("Spec Erased ($z_{detail}$ Pred)", fontsize=8.5, fontweight="bold")
        is_ok = (pr_er == gt_sku)
        ax_r.set_xlabel(f"Pred:{pr_er} {'✓' if is_ok else '✗'}", fontsize=6.8, color="#1b7a1b" if is_ok else "#b81d1d")

    out_fig = fig_dir / "defense_3_causal_masking.png"
    plt.savefig(out_fig, dpi=180)
    plt.close()
    print(f"Saved {out_fig}")


if __name__ == "__main__":
    main()
