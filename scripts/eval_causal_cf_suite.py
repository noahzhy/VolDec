"""Phase E Dual Acceptance Audit, Independent Causal Masking Re-Check & Plots for v4_causal_cf.

Acceptance 1 (Standard Retrieval, Conflict & Geometry):
  - Purity audit all 6 checkpoints (cf_pure_* = 4.559M/90 keys, cf_clip_blora_* = 4.953M/186 keys, forbidden=0).
  - Double-Unseen 36-SKU audit (n=313) on {cf_pure, cf_clip_blora}_base800_cs200.
  - ±20% stretch sensitivity & 0%->12% perspective tilt R@1 drop on all 6 checkpoints.
  - Cross-branch Linear CKA summary.

Acceptance 2 (Independent Causal Masking Re-Verification, n=164 OCR-localized / n=312 all MT):
  - Reuses exact RapidOCR + regex + erase_boxes + matched_area_random_control + corner_band_erased
    from scripts/eval_causal_masking.py with SigLIP 2 normalization (0.5, 0.5, 0.5).
  - Evaluates 4 baseline-vs-causal pairs:
      1. s2l_jepa_frp_unseen1k      vs cf_pure_unseen1k
      2. s2l_v4_frp_unseen1k        vs cf_clip_blora_unseen1k
      3. s2l_jepa_frp_base800_cs200 vs cf_pure_base800_cs200      (100% unseen 33 MT SKUs!)
      4. s2l_v4_frp_base800_cs200   vs cf_clip_blora_base800_cs200 (100% unseen 33 MT SKUs!)

Outputs:
  - results/1k/metrics/v4_causal_cf/causal_cf_suite_audit.json
  - results/1k/figures/causal_cf_comparison.png
  - results/1k/figures/causal_cf_masking_check.png
  - results/1k/figures/causal_cf_geometry.png
"""

import argparse
import csv
import json
from pathlib import Path
import random
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from rapidocr_onnxruntime import RapidOCR
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_causal_masking import (
    _NUM_UNIT_RE,
    clamp_box,
    corner_band_boxes,
    erase_boxes,
    eval_branch,
    maxsim_mat,
    sample_matched_random_boxes,
)
from eval_djepa_suite import encode_zv_zs
from scripts.train_voldec_v4 import compute_maxsim_chunked, extract_features_v4
from voldec.data.transforms import letterbox_with_meta, make_normalize
from voldec.models.voldec_v4_siglip2 import VolDecNetV4SigLIP2
from voldec.rerank.gated_reranker import gated_rerank_v4

FORBIDDEN = (
    "siglip", "jepa", "text", "predictor", "diff", "unet",
    "taesd", "dec1", "dec2", "locca", "shelf", "app_dec", "appearance",
)
CF_RUNS = (
    "cf_pure_unseen1k", "cf_pure_base800_cs200", "cf_pure_cs1_200",
    "cf_clip_blora_unseen1k", "cf_clip_blora_base800_cs200", "cf_clip_blora_cs1_200",
)
MASK_MODELS = (
    ("s2l_jepa_frp_unseen1k", "v4_subtraction"),
    ("cf_pure_unseen1k", "v4_causal_cf"),
    ("s2l_v4_frp_unseen1k", "v4_subtraction"),
    ("cf_clip_blora_unseen1k", "v4_causal_cf"),
    ("s2l_jepa_frp_base800_cs200", "v4_subtraction"),
    ("cf_pure_base800_cs200", "v4_causal_cf"),
    ("s2l_v4_frp_base800_cs200", "v4_subtraction"),
    ("cf_clip_blora_base800_cs200", "v4_causal_cf"),
)


def load_j(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def load_s2l_model(ckpt_path: Path, bb: str, dev: torch.device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ca = ck.get("args", {})
    m = VolDecNetV4SigLIP2(
        backbone_name=bb,
        ar_alpha=float(ca.get("ar_alpha", 0.10)),
        use_ar_meta=True,
        branch_lora=bool(ca.get("branch_lora", False)),
        branch_lora_rank=int(ca.get("branch_lora_rank", 8)),
    ).to(dev)
    m.load_trainable_state_dict(ck["trainable"])
    m.eval()
    return m, ck


@torch.inference_mode()
def encode_pil_list_s2l(model: VolDecNetV4SigLIP2, imgs: list[Image.Image], device, is_cat=False, fill=(128, 128, 128), bs=32):
    norm = make_normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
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
    m_dir = root / "results" / "1k" / "metrics" / "v4_causal_cf"
    ms_dir = m_dir / "stress"
    bb = str(root / "models" / "siglip2-large-patch16-384")

    # 1. Purity audit
    print("=== 1. PHASE D CHECKPOINT PURITY AUDIT ===")
    audit = {}
    for name in CF_RUNS:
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
            "branch_lora": bool(ck.get("args", {}).get("branch_lora", False)),
            "dual_gran_siglip": bool(ck.get("args", {}).get("dual_gran_siglip", False)),
        }
        print(f"  [OK] {name:28s}: keys={len(keys):3d}, params={np_/1e6:.3f}M, forbidden=0, s/ep={meta.get('sec_per_epoch')}, vram={meta.get('peak_vram_gb')} GB, cka={meta.get('branch_cka')}")

    skus = list(csv.DictReader(open(data_dir / "skus.csv", encoding="utf-8")))
    va_crops = list(csv.DictReader(open(data_dir / "val_crops.csv", encoding="utf-8")))
    sku_meta = {s["sku_id"]: {"slice": s["slice"], "cluster_id": s["cluster_id"], "routing_type": s["routing_type"], "sku_name": s["sku_name"]} for s in skus}
    g_recs = [{"path": s["primary_catalog_path"], "sku_id": s["sku_id"], "cluster_id": s["cluster_id"], "routing_type": s["routing_type"], "is_catalog": True} for s in skus]
    g_ids = [r["sku_id"] for r in g_recs]
    s2i = {s["sku_id"]: i for i, s in enumerate(skus)}

    # 2. Double-unseen 36-SKU audit
    print("\n=== 2. DOUBLE-UNSEEN 36-SKU SLICE AUDIT (coldstart_200) ===")
    cs200 = set(json.loads((data_dir / "coldstart_200_skus.json").read_text())["sku_ids"])
    pairs384 = list(csv.DictReader(open(root / "results/1k/diffusion_full1k_384/pairs/pairs.csv", encoding="utf-8")))
    p384_tr = {r["ProductId"] for r in pairs384 if r["split"] == "train"}
    p384_all = {r["ProductId"] for r in pairs384}
    va200 = [r for r in va_crops if r["product_id"] in cs200]
    q_recs200 = [{"path": r["local_path"], "sku_id": r["product_id"], "cluster_id": r["cluster_id"], "routing_type": sku_meta[r["product_id"]]["routing_type"], "is_catalog": False} for r in va200]
    q_ids200 = [r["sku_id"] for r in q_recs200]

    du_audit = {}
    for name in ("cf_pure_base800_cs200", "cf_clip_blora_base800_cs200"):
        cp = ckpt_root / name / "best.pt"
        if not cp.exists():
            continue
        model, _ = load_s2l_model(cp, bb, dev)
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
        du_audit[name] = {
            "overall_R1": round(float(np.mean([p == q for p, q in zip(pred, q_ids200)]) * 100), 2),
            "diff_seen_128_R1": round(float(np.mean(seen_ok) * 100), 2),
            "double_unseen_36_R1": round(float(np.mean(unseen_ok) * 100), 2),
            "du_vol_R1": round(float(np.mean(du_vol) * 100), 2) if du_vol else None,
            "du_flv_R1": round(float(np.mean(du_flv) * 100), 2) if du_flv else None,
        }
        print(f"  {name:28s} | All={du_audit[name]['overall_R1']:5.2f}% | Diff-Seen 128={du_audit[name]['diff_seen_128_R1']:5.2f}% | Double-Unseen 36={du_audit[name]['double_unseen_36_R1']:5.2f}% (Vol={du_audit[name]['du_vol_R1']}%, Flv={du_audit[name]['du_flv_R1']}%)")
        del model
        torch.cuda.empty_cache()

    # 3. Geometry stress test (600 Volume val crops)
    print("\n=== 3. GEOMETRY STRESS CHECK (600 Volume val crops) ===")
    prev_g = json.loads((root / "results/1k/metrics/v4_unlocked/counterfactual_stretch_unlocked.json").read_text())
    sub_g = json.loads((root / "results/1k/metrics/v4_subtraction/subtraction_suite_audit.json").read_text())["geometry"]
    base_m20_gt = max(1e-4, abs(prev_g["models"]["b3p_forced_resize"]["vol_drop_m20_gt"]))
    va_vol = [r for r in va_crops if r["slice"] == "volume"][: args.max_queries]
    q_recs_v = [{"path": r["local_path"], "sku_id": r["product_id"], "is_catalog": False} for r in va_vol]
    gt_v = np.array([s2i[r["sku_id"]] for r in q_recs_v])
    stretch_factors = [-0.20, -0.10, 0.0, 0.10, 0.20]
    tilt_factors = [0.0, 0.04, 0.08, 0.12]
    geom = {}
    for name in CF_RUNS:
        cp = ckpt_root / name / "best.pt"
        if not cp.exists():
            continue
        model, _ = load_s2l_model(cp, bb, dev)
        gs, gv = encode_zv_zs(model, g_recs, dev, 0.0, 0.0, False, (128, 128, 128), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        st_v, st_r, cached = [], [], []
        for sf in stretch_factors:
            qs, qv = encode_zv_zs(model, q_recs_v, dev, sf, 0.0, False, (128, 128, 128), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            cached.append((qs, qv))
            sv = qv @ gv.T
            st_v.append(round(float(sv[np.arange(len(gt_v)), gt_v].mean()), 4))
            st_r.append(round(float((np.argmax(sv, axis=1) == gt_v).mean() * 100.0), 2))
        q0_s, _ = cached[2]
        self_s = [round(float((qs * q0_s).sum(axis=1).mean()), 4) for qs, _ in cached]
        ti_sim, ti_r1 = [st_v[2]], [st_r[2]]
        for tf in tilt_factors[1:]:
            _, qv = encode_zv_zs(model, q_recs_v, dev, 0.0, tf, False, (128, 128, 128), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            sv = qv @ gv.T
            ti_sim.append(round(float(sv[np.arange(len(gt_v)), gt_v].mean()), 4))
            ti_r1.append(round(float((np.argmax(sv, axis=1) == gt_v).mean() * 100.0), 2))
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
        del model
        torch.cuda.empty_cache()

    # 4. Acceptance 2: Independent Causal Masking Re-Verification (n=164 OCR / n=312 all MT)
    print("\n=== 4. CAUSAL MASKING RE-VERIFICATION (Type-MicroText n=312, OCR-localized subset) ===")
    cluster_to_gidx = {}
    for i, s in enumerate(skus):
        cluster_to_gidx.setdefault(s["cluster_id"], []).append(i)
    mt_crops = [r for r in va_crops if sku_meta[r["product_id"]]["routing_type"] == "type_microtext"]

    ocr = RapidOCR()
    rng = random.Random(42)
    imgs_orig, imgs_spec, imgs_ctrl, imgs_corner = [], [], [], []
    ocr_hit_mask, gt_idx, twin_idx_list = [], [], []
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
        ctrl_boxes = sample_matched_random_boxes(w, h, spec_boxes, rng)
        c_boxes = corner_band_boxes(w, h)
        imgs_orig.append(im)
        imgs_spec.append(erase_boxes(im, spec_boxes))
        imgs_ctrl.append(erase_boxes(im, ctrl_boxes))
        imgs_corner.append(erase_boxes(im, c_boxes))
        sid = r["product_id"]
        gt_idx.append(s2i[sid])
        twin_idx_list.append(cluster_to_gidx[sku_meta[sid]["cluster_id"]])
    ocr_hit_arr = np.array(ocr_hit_mask, dtype=bool)
    sub_idx = np.where(ocr_hit_arr)[0]
    sub_tw = [twin_idx_list[i] for i in sub_idx]
    gt_idx = np.array(gt_idx)
    cat_imgs = [Image.open(s["primary_catalog_path"]).convert("RGB") for s in skus]
    print(f"  OCR-localized: {len(sub_idx)}/{len(mt_crops)} crops", flush=True)

    causal_check = {}
    for mname, subdir in MASK_MODELS:
        cp = ckpt_root / mname / "best.pt"
        if not cp.exists():
            continue
        model, _ = load_s2l_model(cp, bb, dev)
        gf = encode_pil_list_s2l(model, cat_imgs, dev, is_cat=True, fill=(128, 128, 128))
        jp = root / "results/1k/metrics" / subdir / "stress" / f"{mname}.json"
        rcfg = json.loads(jp.read_text())["meta"]["reranker_cfg"] if jp.exists() else {"w1": 0.25, "w2": 0.75, "tau": 0.06, "beta": 0.06, "top_k": 50}
        res_all, res_ocr = {}, {}
        for cname, imgs in (("original", imgs_orig), ("spec_text_erased", imgs_spec), ("matched_area_random_control", imgs_ctrl), ("corner_band_erased", imgs_corner)):
            qf = encode_pil_list_s2l(model, imgs, dev, is_cat=False, fill=(128, 128, 128))
            ss = qf["z_series"] @ gf["z_series"].T
            sv = qf["z_vol"] @ gf["z_vol"].T
            sd = maxsim_mat(qf["z_detail"], qf["det_mask"], gf["z_detail"], gf["det_mask"], dev)
            fin, _ = gated_rerank_v4(ss, sv, sd, top_k=rcfg.get("top_k", 50), w1=rcfg.get("w1", 0.25), w2=rcfg.get("w2", 0.75), tau=rcfg.get("tau", 0.06), beta=rcfg.get("beta", 0.06))
            res_all[cname] = {"z_detail": eval_branch(sd, gt_idx, twin_idx_list), "z_vol": eval_branch(sv, gt_idx, twin_idx_list), "z_series": eval_branch(ss, gt_idx, twin_idx_list), "gated_v4": eval_branch(fin, gt_idx, twin_idx_list)}
            res_ocr[cname] = {"z_detail": eval_branch(sd[sub_idx], gt_idx[sub_idx], sub_tw), "z_vol": eval_branch(sv[sub_idx], gt_idx[sub_idx], sub_tw), "z_series": eval_branch(ss[sub_idx], gt_idx[sub_idx], sub_tw), "gated_v4": eval_branch(fin[sub_idx], gt_idx[sub_idx], sub_tw)}

        def _deltas(d):
            return {
                b: {
                    "orig_r1": d["original"][b]["r1"],
                    "erased_r1": d["spec_text_erased"][b]["r1"],
                    "delta_r1": round(d["spec_text_erased"][b]["r1"] - d["original"][b]["r1"], 2),
                    "delta_twin_r1": round(d["spec_text_erased"][b]["twin_r1"] - d["original"][b]["twin_r1"], 2),
                    "delta_pos_sim": round(d["spec_text_erased"][b]["pos_sim"] - d["original"][b]["pos_sim"], 4),
                    "ctrl_delta_r1": round(d["matched_area_random_control"][b]["r1"] - d["original"][b]["r1"], 2),
                }
                for b in ("z_detail", "z_vol", "z_series", "gated_v4")
            }

        causal_check[mname] = {"ocr_n": int(len(sub_idx)), "ocr_spec_deltas": _deltas(res_ocr), "all_n": int(len(mt_crops)), "all_spec_deltas": _deltas(res_all)}
        od = causal_check[mname]["ocr_spec_deltas"]
        print(f"  [OCR n={len(sub_idx)}] {mname:28s} | z_vol Δ={od['z_vol']['delta_r1']:+6.2f} (sim={od['z_vol']['delta_pos_sim']:+.4f}) | z_ser Δ={od['z_series']['delta_r1']:+6.2f} | z_det Δ={od['z_detail']['delta_r1']:+6.2f} | Gated Δ={od['gated_v4']['delta_r1']:+6.2f}")
        del model
        torch.cuda.empty_cache()

    out_json = m_dir / "causal_cf_suite_audit.json"
    out_json.write_text(json.dumps({
        "stretch_factors": stretch_factors,
        "tilt_factors": tilt_factors,
        "audit": audit,
        "double_unseen_audit": du_audit,
        "geometry": geom,
        "causal_masking_check": causal_check,
    }, indent=2), encoding="utf-8")
    print(f"Saved {out_json}")

    # 5. Figure 1: 3-panel retrieval + Stage-1/z_vol comparison
    msub = root / "results/1k/metrics/v4_subtraction/stress"
    mul = root / "results/1k/metrics/v4_unlocked/stress"
    mws = root / "results/1k/metrics/v4_warmstart_b384/stress"
    panels = [
        ("Unseen-40 (n=1,087)", [
            ("UL-V1", load_j(mul / "ulv1_unseen1k.json")),
            ("JEPA\n+FRP", load_j(msub / "s2l_jepa_frp_unseen1k.json")),
            ("Exp1\nCausalCF", load_j(ms_dir / "cf_pure_unseen1k.json")),
            ("V4\n+FRP", load_j(msub / "s2l_v4_frp_unseen1k.json")),
            ("Exp2\nCLIP+BL", load_j(ms_dir / "cf_clip_blora_unseen1k.json")),
        ]),
        ("coldstart_200 (800-Base 0-Shot, n=1,765)", [
            ("UL-V1", load_j(mws / "base800_ulv1_excl_cs200.json")),
            ("JEPA\n+FRP", load_j(msub / "s2l_jepa_frp_base800_cs200.json")),
            ("Exp1\nCausalCF", load_j(ms_dir / "cf_pure_base800_cs200.json")),
            ("V4\n+FRP", load_j(msub / "s2l_v4_frp_base800_cs200.json")),
            ("Exp2\nCLIP+BL", load_j(ms_dir / "cf_clip_blora_base800_cs200.json")),
        ]),
        ("200-SKU 1-Shot (n=1,765)", [
            ("UL-V1", load_j(mul / "ulv1_cs1_200.json")),
            ("JEPA\n+FRP", load_j(msub / "s2l_jepa_frp_cs1_200.json")),
            ("Exp1\nCausalCF", load_j(ms_dir / "cf_pure_cs1_200.json")),
            ("V4\n+FRP", load_j(msub / "s2l_v4_frp_cs1_200.json")),
            ("Exp2\nCLIP+BL", load_j(ms_dir / "cf_clip_blora_cs1_200.json")),
        ]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(19.8, 6.2))
    for ax, (title, items) in zip(axes, panels):
        items = [(l, d) for l, d in items if d is not None]
        if not items:
            continue
        x = np.arange(len(items)); w = 0.20
        bg = ax.bar(x - 1.5 * w, [d["overall"]["R@1"] for _, d in items], w, label="Gated Ov R@1", color="#2ca02c", alpha=0.92)
        bs = ax.bar(x - 0.5 * w, [d["meta"]["stage1_only"]["overall"]["R@1"] for _, d in items], w, label="Stage-1 z_series", color="#1f77b4", alpha=0.88)
        bv = ax.bar(x + 0.5 * w, [d["meta"]["vol_only"]["volume"]["R@1"] for _, d in items], w, label="z_vol Only (Vol)", color="#d62728", alpha=0.9)
        bm = ax.bar(x + 1.5 * w, [d["volume_type_microtext"]["R@1"] for _, d in items], w, label="Gated MT R@1", color="#ff7f0e", alpha=0.9)
        for rect, col in ((bg, "#145a14"), (bv, "#8b0000")):
            for r in rect:
                h = r.get_height()
                ax.text(r.get_x() + r.get_width() / 2, h + 0.5, f"{h:.1f}", ha="center", va="bottom", fontsize=6.4, color=col, fontweight="bold")
        lo = max(30, min(min(d["meta"]["vol_only"]["volume"]["R@1"], d["volume_type_microtext"]["R@1"]) for _, d in items) - 8)
        hi = min(100, max(max(d["overall"]["R@1"], d["meta"]["stage1_only"]["overall"]["R@1"]) for _, d in items) + 7)
        ax.set_ylim(lo, hi)
        ax.set_xticks(x); ax.set_xticklabels([l for l, _ in items], fontsize=7.8)
        ax.set_ylabel("R@1 (%)")
        ax.set_title(title, pad=28, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=2, fontsize=7.3, frameon=False)
    out_cmp = root / "results/1k/figures/causal_cf_comparison.png"
    plt.tight_layout()
    plt.savefig(out_cmp, dpi=180)
    plt.close()
    print(f"Saved {out_cmp}")

    # 6. Figure 2: Causal Masking Verification (n=164 OCR subset)
    fig, axes = plt.subplots(1, 2, figsize=(15.6, 5.8))
    for ax, (title, keys) in zip(axes, [
        ("Unseen-40 (OCR-Localized MicroText, n=164)", [
            ("DINOv3\nRef", {"z_vol": {"delta_r1": -10.37}, "z_series": {"delta_r1": -7.92}, "z_detail": {"delta_r1": -14.64}}),
            ("JEPA+FRP\n(Base)", causal_check.get("s2l_jepa_frp_unseen1k", {}).get("ocr_spec_deltas")),
            ("Exp1\nCausalCF", causal_check.get("cf_pure_unseen1k", {}).get("ocr_spec_deltas")),
            ("V4+FRP\n(Base)", causal_check.get("s2l_v4_frp_unseen1k", {}).get("ocr_spec_deltas")),
            ("Exp2\nCLIP+BL", causal_check.get("cf_clip_blora_unseen1k", {}).get("ocr_spec_deltas")),
        ]),
        ("coldstart_200 800-Base (100% Unseen MT, n=164)", [
            ("DINOv3\nRef", {"z_vol": {"delta_r1": -10.37}, "z_series": {"delta_r1": -7.92}, "z_detail": {"delta_r1": -14.64}}),
            ("JEPA+FRP\n(Base)", causal_check.get("s2l_jepa_frp_base800_cs200", {}).get("ocr_spec_deltas")),
            ("Exp1\nCausalCF", causal_check.get("cf_pure_base800_cs200", {}).get("ocr_spec_deltas")),
            ("V4+FRP\n(Base)", causal_check.get("s2l_v4_frp_base800_cs200", {}).get("ocr_spec_deltas")),
            ("Exp2\nCLIP+BL", causal_check.get("cf_clip_blora_base800_cs200", {}).get("ocr_spec_deltas")),
        ]),
    ]):
        keys = [(l, d) for l, d in keys if d is not None]
        x = np.arange(len(keys)); w = 0.25
        b1 = ax.bar(x - w, [d["z_vol"]["delta_r1"] for _, d in keys], w, label="z_vol Δ (want → 0)", color="#d62728", alpha=0.9)
        b2 = ax.bar(x, [d["z_series"]["delta_r1"] for _, d in keys], w, label="z_series Δ (want → 0)", color="#1f77b4", alpha=0.9)
        b3 = ax.bar(x + w, [d["z_detail"]["delta_r1"] for _, d in keys], w, label="z_detail Δ (keep strong)", color="#ff7f0e", alpha=0.9)
        for rect in (b1, b2, b3):
            for r in rect:
                h = r.get_height()
                va = "top" if h < 0 else "bottom"
                off = -0.35 if h < 0 else 0.35
                ax.text(r.get_x() + r.get_width() / 2, h + off, f"{h:+.1f}", ha="center", va=va, fontsize=6.4, fontweight="bold")
        ax.axhline(0.0, color="#222", lw=0.9)
        ax.set_xticks(x); ax.set_xticklabels([l for l, _ in keys], fontsize=8.0)
        ax.set_ylabel("Spec-Text Erasure Δ R@1 (pp)")
        ax.set_title(title, pad=30, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=3, fontsize=7.5, frameon=False)
    out_cm = root / "results/1k/figures/causal_cf_masking_check.png"
    plt.tight_layout()
    plt.savefig(out_cm, dpi=180)
    plt.close()
    print(f"Saved {out_cm}")

    # 7. Figure 3: Geometry stress curves
    fig, axes = plt.subplots(1, 2, figsize=(16.2, 6.8))
    curves = [
        ("B3' Forced-Resize", prev_g["models"]["b3p_forced_resize"], "#7f7f7f", ":"),
        ("JEPA+FRP Unseen-40", sub_g.get("s2l_jepa_frp_unseen1k"), "#17becf", "--"),
        ("V4+FRP Unseen-40", sub_g.get("s2l_v4_frp_unseen1k"), "#9467bd", "--"),
        ("Exp1 CausalCF Unseen-40", geom.get("cf_pure_unseen1k"), "#2ca02c", "-"),
        ("Exp2 CLIP+BL Unseen-40", geom.get("cf_clip_blora_unseen1k"), "#d62728", "-"),
        ("Exp2 CLIP+BL 800-Base", geom.get("cf_clip_blora_base800_cs200"), "#ff7f0e", "-."),
    ]
    curves = [(l, d, c, ls) for l, d, c, ls in curves if d is not None]
    xs_st = np.array(stretch_factors) * 100.0
    xs_ti = np.array(tilt_factors) * 100.0
    ax = axes[0]
    for l, d, c, ls in curves:
        ax.plot(xs_st, d["vol_stretch_sim_gt"], marker="o", ms=4.5, lw=2.0, color=c, linestyle=ls, label=f"{l} ({d['sensitivity_gt_vs_b3p']:.1f}×)")
    ax.set_xlabel("Horizontal Anisotropic Stretch (%)")
    ax.set_ylabel("z_vol Cosine Similarity vs GT Catalog")
    ax.set_title("±20% Counterfactual Stretch (Phase E)", pad=80, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.6, frameon=False)
    ax = axes[1]
    for l, d, c, ls in curves:
        ax.plot(xs_ti, d["tilt_r1"], marker="s", ms=4.5, lw=2.0, color=c, linestyle=ls, label=f"{l} ({-d['tilt_r1_drop_12']:+.2f} pp)")
    ax.set_xlabel("Overhead Perspective Tilt (%)")
    ax.set_ylabel("z_vol Top-1 Accuracy (%)")
    ax.set_title("0% → 12% Perspective Tilt (Phase E)", pad=80, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.6, frameon=False)
    out_geo = root / "results/1k/figures/causal_cf_geometry.png"
    plt.tight_layout()
    plt.savefig(out_geo, dpi=180)
    plt.close()
    print(f"Saved {out_geo}")


if __name__ == "__main__":
    main()
