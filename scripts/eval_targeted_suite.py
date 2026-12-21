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

from collections import defaultdict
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
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_voldec_v4 import compute_maxsim_chunked, extract_features_v4
from voldec.data.transforms import (
    apply_anisotropic_stretch,
    apply_perspective_tilt,
    compute_vol_geo_map,
    letterbox_with_meta,
    make_normalize,
)
from voldec.eval.metrics import compute_retrieval_metrics
from voldec.models.voldec_v4_siglip2 import VolDecNetV4SigLIP2
from voldec.rerank.gated_reranker import ScalePrior, gated_rerank_v4, tune_reranker_params_v4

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


def identify_type_scale_skus(skus: list, ar_log_span_thresh: float = 0.15) -> set:
    """Volume-slice SKUs in clusters with near-identical catalog aspect ratios (max log(ar) - min log(ar) < thresh)."""
    by_cl = defaultdict(list)
    for s in skus:
        if s["slice"] == "volume":
            try:
                ar = float(s.get("cat_fg_ar") or 0.0)
            except ValueError:
                ar = 0.0
            if ar > 0.0:
                by_cl[s["cluster_id"]].append((s["sku_id"], float(np.log(ar))))
    ts_skus = set()
    for cid, items in by_cl.items():
        if len(items) >= 2:
            vals = [v for _, v in items]
            if (max(vals) - min(vals)) < ar_log_span_thresh:
                for sid, _ in items:
                    ts_skus.add(sid)
    return ts_skus


def _subset_r1(sim: np.ndarray, q_ids: list, g_ids: list, keep_mask: list) -> dict:
    idx = [i for i, k in enumerate(keep_mask) if k]
    if not idx:
        return {"n": 0, "R@1": None}
    preds = np.argmax(sim[idx], axis=1)
    ok = [g_ids[p] == q_ids[i] for p, i in zip(preds, idx)]
    return {"n": len(idx), "R@1": round(100.0 * float(np.mean(ok)), 2)}


def _summarize_scale_pair(fin_off, fin_on, q_ids, g_ids, sku_meta, type_scale_skus):
    m_off = compute_retrieval_metrics(fin_off, q_ids, g_ids, sku_meta)
    m_on = compute_retrieval_metrics(fin_on, q_ids, g_ids, sku_meta)
    ts_mask = [q in type_scale_skus for q in q_ids]
    ts_off = _subset_r1(fin_off, q_ids, g_ids, ts_mask)
    ts_on = _subset_r1(fin_on, q_ids, g_ids, ts_mask)
    keys = ("overall", "volume", "volume_type_ar", "volume_type_microtext", "flavor")
    out = {"off": {}, "on": {}, "delta_pp": {}}
    for k in keys:
        out["off"][k] = m_off[k]["R@1"]
        out["on"][k] = m_on[k]["R@1"]
        out["delta_pp"][k] = round(m_on[k]["R@1"] - m_off[k]["R@1"], 2)
    out["off"]["type_scale"] = ts_off["R@1"]
    out["on"]["type_scale"] = ts_on["R@1"]
    out["delta_pp"]["type_scale"] = round(ts_on["R@1"] - ts_off["R@1"], 2) if (ts_off["R@1"] is not None and ts_on["R@1"] is not None) else None
    out["off"]["TSR"] = m_off["overall"]["TSR"]
    out["on"]["TSR"] = m_on["overall"]["TSR"]
    out["delta_pp"]["TSR"] = round(m_on["overall"]["TSR"] - m_off["overall"]["TSR"], 2)
    out["n_queries"] = len(q_ids)
    out["n_type_scale_queries"] = ts_off["n"]
    out["n_type_scale_skus_in_eval"] = len({q for q, m in zip(q_ids, ts_mask) if m})
    return out


def run_scale_prior_audit(root: Path, dev: torch.device, skus: list, tr_crops: list, va_crops: list, ms_dir: Path) -> dict:
    """Zero-leakage ScalePrior s_scale(q, g) ON/OFF audit across 3 slices."""
    print("\n=== 3. HISTORICAL SCALE PRIOR s_scale(q,g) ZERO-LEAKAGE AUDIT ===")
    data_dir = root / "data" / "mvp1000"
    ckpt_root = root / "results" / "1k" / "checkpoints"
    bb = str(root / "models" / "siglip2-large-patch16-384")
    sku_meta = {
        s["sku_id"]: {
            "slice": s["slice"], "cluster_id": s["cluster_id"],
            "routing_type": s["routing_type"], "sku_name": s["sku_name"],
        }
        for s in skus
    }
    g_recs = [
        {"path": s["primary_catalog_path"], "sku_id": s["sku_id"], "cluster_id": s["cluster_id"], "routing_type": s["routing_type"], "is_catalog": True}
        for s in skus
    ]
    g_ids = [r["sku_id"] for r in g_recs]
    type_scale_skus = identify_type_scale_skus(skus, ar_log_span_thresh=0.15)
    print(f"  Identified Type-Scale SKUs (cluster max-min log(cat_fg_ar) < 0.15): {len(type_scale_skus)} / 250 Volume SKUs")

    by_sku_tr = defaultdict(list)
    for r in tr_crops:
        by_sku_tr[r["product_id"]].append(r)

    audit_out = {"type_scale_def": "volume slice, cluster max(log(cat_fg_ar))-min(log(cat_fg_ar)) < 0.15", "n_type_scale_skus_total": len(type_scale_skus)}

    # --- Slice A: Multi-Shot Historical Reference (Seen-880 held-out val_crops, seed=42) ---
    cp_u = ckpt_root / "cmb_unseen1k" / "best.pt"
    if cp_u.exists():
        unseen_set = set(json.loads((data_dir / "unseen_40_clusters.json").read_text())["unseen_clusters"])
        rng = random.Random(42)
        fit_sids, fit_diags, dev_records = [], [], []
        fit_paths, dev_paths = set(), set()
        seen_skus = set()
        for s in skus:
            sid, cid, rt = s["sku_id"], s["cluster_id"], s["routing_type"]
            if cid in unseen_set:
                continue
            seen_skus.add(sid)
            crops = list(by_sku_tr[sid])
            rng.shuffle(crops)
            n_dev = max(1, int(0.15 * len(crops)))
            for r in crops[:n_dev]:
                dev_paths.add(r["local_path"])
                dev_records.append({
                    "path": r["local_path"], "sku_id": sid, "cluster_id": cid,
                    "routing_type": rt, "is_catalog": False,
                    "bbox_diag": float(r["bbox_diag"]) if r.get("bbox_diag") else 0.0,
                })
            for r in crops[n_dev:]:
                fit_paths.add(r["local_path"])
                bd = float(r["bbox_diag"]) if r.get("bbox_diag") else 0.0
                fit_sids.append(sid)
                fit_diags.append(bd)
        va_seen = [
            {
                "path": r["local_path"], "sku_id": r["product_id"], "cluster_id": r["cluster_id"],
                "routing_type": sku_meta[r["product_id"]]["routing_type"], "is_catalog": False,
                "bbox_diag": float(r["bbox_diag"]) if r.get("bbox_diag") else 0.0,
            }
            for r in va_crops if r["product_id"] in seen_skus
        ]
        val_paths = {r["path"] for r in va_seen}
        assert val_paths.isdisjoint(fit_paths | dev_paths), "LEAKAGE: val_crops overlapped fit/dev!"
        sp_a = ScalePrior().fit(fit_sids, fit_diags)
        assert set(sp_a.params.keys()).issubset(seen_skus), "LEAKAGE: unseen SKU in ScalePrior!"

        ck = torch.load(cp_u, map_location="cpu", weights_only=False)
        ca = ck.get("args", {})
        use_stem = bool(ca.get("vol_pure_geo", False))
        model = VolDecNetV4SigLIP2(backbone_name=bb, ar_alpha=float(ca.get("ar_alpha", 0.10)), use_ar_meta=True, use_contour_stem=use_stem).to(dev)
        model.load_trainable_state_dict(ck["trainable"])
        model.eval()
        gf = extract_features_v4(model, g_recs, dev, 384, 16, (128, 128, 128), norm_mean=(0.5, 0.5, 0.5), norm_std=(0.5, 0.5, 0.5))
        df_ = extract_features_v4(model, dev_records, dev, 384, 16, (128, 128, 128), norm_mean=(0.5, 0.5, 0.5), norm_std=(0.5, 0.5, 0.5))
        vf = extract_features_v4(model, va_seen, dev, 384, 16, (128, 128, 128), norm_mean=(0.5, 0.5, 0.5), norm_std=(0.5, 0.5, 0.5))
        d_ids = [r["sku_id"] for r in dev_records]
        q_ids = [r["sku_id"] for r in va_seen]
        ds_sim, dv_sim = df_["z_series"] @ gf["z_series"].T, df_["z_vol"] @ gf["z_vol"].T
        dd_sim = compute_maxsim_chunked(df_["z_detail"], df_["det_mask"], gf["z_detail"], gf["det_mask"], dev)
        vs_sim, vv_sim = vf["z_series"] @ gf["z_series"].T, vf["z_vol"] @ gf["z_vol"].T
        vd_sim = compute_maxsim_chunked(vf["z_detail"], vf["det_mask"], gf["z_detail"], gf["det_mask"], dev)
        d_sc = sp_a.score_matrix([r["bbox_diag"] for r in dev_records], g_ids)
        v_sc = sp_a.score_matrix([r["bbox_diag"] for r in va_seen], g_ids)
        assert not np.isnan(v_sc).any() and not np.isnan(d_sc).any(), "NaN in ScalePrior score matrix!"

        cfg_off = tune_reranker_params_v4(ds_sim, dv_sim, dd_sim, d_ids, g_ids, top_k=50, use_scale=False)
        cfg_on = tune_reranker_params_v4(ds_sim, dv_sim, dd_sim, d_ids, g_ids, top_k=50, s_scale=d_sc, use_scale=True)
        fin_off, _ = gated_rerank_v4(vs_sim, vv_sim, vd_sim, top_k=50, w1=cfg_off["w1"], w2=cfg_off["w2"], tau=cfg_off["tau"], beta=cfg_off["beta"])
        fin_on, _ = gated_rerank_v4(vs_sim, vv_sim, vd_sim, top_k=50, w1=cfg_on["w1"], w2=cfg_on["w2"], tau=cfg_on["tau"], beta=cfg_on["beta"], s_scale=v_sc, lam_scale=cfg_on["lam_scale"])
        res_a = _summarize_scale_pair(fin_off, fin_on, q_ids, g_ids, sku_meta, type_scale_skus)
        res_a["fitted_skus"] = len(sp_a.params)
        res_a["cfg_off"] = cfg_off
        res_a["cfg_on"] = cfg_on
        audit_out["seen880_multishot"] = res_a
        print(f"  [Slice A Seen-880 Multi-Shot, n={len(q_ids)}, TS_n={res_a['n_type_scale_queries']}, lam={cfg_on['lam_scale']}] "
              f"Ov: {res_a['off']['overall']:.2f}->{res_a['on']['overall']:.2f} ({res_a['delta_pp']['overall']:+.2f}) | "
              f"Vol: {res_a['off']['volume']:.2f}->{res_a['on']['volume']:.2f} ({res_a['delta_pp']['volume']:+.2f}) | "
              f"Type-Scale: {res_a['off']['type_scale']:.2f}->{res_a['on']['type_scale']:.2f} ({res_a['delta_pp']['type_scale']:+.2f}) | "
              f"AR: {res_a['delta_pp']['volume_type_ar']:+.2f} | MT: {res_a['delta_pp']['volume_type_microtext']:+.2f} | TSR: {res_a['delta_pp']['TSR']:+.2f}")
        del model
        torch.cuda.empty_cache()

    # --- Slice B: 1-Shot Historical Reference (coldstart_200, n=1,765, seed=42) ---
    cp_c1 = ckpt_root / "cmb_cs1_200" / "best.pt"
    if cp_c1.exists():
        cs200 = set(json.loads((data_dir / "coldstart_200_skus.json").read_text())["sku_ids"])
        rng = random.Random(42)
        fit_sids, fit_diags, fit_paths = [], [], set()
        for s in skus:
            sid = s["sku_id"]
            if sid not in cs200:
                continue
            crops = list(by_sku_tr[sid])
            rng.shuffle(crops)
            r = crops[0]
            fit_paths.add(r["local_path"])
            fit_sids.append(sid)
            fit_diags.append(float(r["bbox_diag"]) if r.get("bbox_diag") else 0.0)
        va_200 = [
            {
                "path": r["local_path"], "sku_id": r["product_id"], "cluster_id": r["cluster_id"],
                "routing_type": sku_meta[r["product_id"]]["routing_type"], "is_catalog": False,
                "bbox_diag": float(r["bbox_diag"]) if r.get("bbox_diag") else 0.0,
            }
            for r in va_crops if r["product_id"] in cs200
        ]
        assert {r["path"] for r in va_200}.isdisjoint(fit_paths), "LEAKAGE: val_crops overlapped 1-shot fit!"
        sp_b = ScalePrior().fit(fit_sids, fit_diags)
        ck = torch.load(cp_c1, map_location="cpu", weights_only=False)
        ca = ck.get("args", {})
        use_stem = bool(ca.get("vol_pure_geo", False))
        model = VolDecNetV4SigLIP2(backbone_name=bb, ar_alpha=float(ca.get("ar_alpha", 0.10)), use_ar_meta=True, use_contour_stem=use_stem).to(dev)
        model.load_trainable_state_dict(ck["trainable"])
        model.eval()
        gf = extract_features_v4(model, g_recs, dev, 384, 16, (128, 128, 128), norm_mean=(0.5, 0.5, 0.5), norm_std=(0.5, 0.5, 0.5))
        vf = extract_features_v4(model, va_200, dev, 384, 16, (128, 128, 128), norm_mean=(0.5, 0.5, 0.5), norm_std=(0.5, 0.5, 0.5))
        q_ids = [r["sku_id"] for r in va_200]
        vs_sim, vv_sim = vf["z_series"] @ gf["z_series"].T, vf["z_vol"] @ gf["z_vol"].T
        vd_sim = compute_maxsim_chunked(vf["z_detail"], vf["det_mask"], gf["z_detail"], gf["det_mask"], dev)
        v_sc = sp_b.score_matrix([r["bbox_diag"] for r in va_200], g_ids)
        assert not np.isnan(v_sc).any(), "NaN in 1-Shot ScalePrior score matrix!"
        jp = ms_dir / "cmb_cs1_200.json"
        rcfg = json.loads(jp.read_text())["meta"]["reranker_cfg"] if jp.exists() else {"w1": 0.25, "w2": 0.75, "tau": 0.06, "beta": 0.06, "top_k": 50}
        fin_off, _ = gated_rerank_v4(vs_sim, vv_sim, vd_sim, top_k=50, w1=rcfg["w1"], w2=rcfg["w2"], tau=rcfg["tau"], beta=rcfg["beta"])
        fin_on, _ = gated_rerank_v4(vs_sim, vv_sim, vd_sim, top_k=50, w1=rcfg["w1"], w2=rcfg["w2"], tau=rcfg["tau"], beta=rcfg["beta"], s_scale=v_sc, lam_scale=0.08)
        res_b = _summarize_scale_pair(fin_off, fin_on, q_ids, g_ids, sku_meta, type_scale_skus)
        res_b["fitted_skus"] = len(sp_b.params)
        res_b["lam_scale"] = 0.08
        audit_out["coldstart200_1shot"] = res_b
        print(f"  [Slice B CS200 1-Shot, n={len(q_ids)}, TS_n={res_b['n_type_scale_queries']}, lam=0.08] "
              f"Ov: {res_b['off']['overall']:.2f}->{res_b['on']['overall']:.2f} ({res_b['delta_pp']['overall']:+.2f}) | "
              f"Vol: {res_b['off']['volume']:.2f}->{res_b['on']['volume']:.2f} ({res_b['delta_pp']['volume']:+.2f}) | "
              f"Type-Scale: {res_b['off']['type_scale']:.2f}->{res_b['on']['type_scale']:.2f} ({res_b['delta_pp']['type_scale']:+.2f}) | "
              f"AR: {res_b['delta_pp']['volume_type_ar']:+.2f} | MT: {res_b['delta_pp']['volume_type_microtext']:+.2f} | TSR: {res_b['delta_pp']['TSR']:+.2f}")
        del model
        torch.cuda.empty_cache()

    # --- Slice C: Unseen-40 Zero-Reference Guard ---
    j_uoff = load_j(ms_dir / "cmb_unseen1k.json")
    j_uon = load_j(ms_dir / "cmb_unseen1k_plus_scale.json")
    if j_uoff and j_uon:
        audit_out["unseen40_zero_ref_guard"] = {
            "fitted_skus_in_seen880": j_uoff.get("meta", {}).get("scale_prior_fitted_skus"),
            "unseen_target_skus_fitted": 0,
            "net_gain_pp": j_uoff.get("meta", {}).get("scale_prior_net_gain"),
            "off_overall": j_uoff["overall"]["R@1"],
            "on_overall": j_uon["overall"]["R@1"],
        }
        print(f"  [Slice C Unseen-40 Zero-Ref Guard] Ov: {j_uoff['overall']['R@1']:.2f}->{j_uon['overall']['R@1']:.2f} | net_gain={j_uoff.get('meta', {}).get('scale_prior_net_gain')}")
    return audit_out


def run_double_unseen_audit(root: Path, dev: torch.device, skus: list, va_crops: list, ms_dir: Path) -> dict:
    """Split base800_cs200 models on strict DOUBLE-UNSEEN 36 SKUs (n=313) vs Diff-Seen 128 (n=1,124)."""
    print("\n=== 4. DOUBLE-UNSEEN 36-SKU SLICE AUDIT (coldstart_200) ===")
    data_dir = root / "data" / "mvp1000"
    ckpt_root = root / "results" / "1k" / "checkpoints"
    bb = str(root / "models" / "siglip2-large-patch16-384")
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

    out = {}
    for name in ("vpg_base800_cs200", "frp_base800_cs200", "cmb_base800_cs200"):
        cp = ckpt_root / name / "best.pt"
        if not cp.exists():
            continue
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        ca = ck.get("args", {})
        use_stem = bool(ca.get("vol_pure_geo", False))
        model = VolDecNetV4SigLIP2(backbone_name=bb, ar_alpha=float(ca.get("ar_alpha", 0.10)), use_ar_meta=True, use_contour_stem=use_stem).to(dev)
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
        # Also break down Double-Unseen 36 by slice (volume / flavor / easy)
        du_vol = [p == q for p, q in zip(pred, q_ids200) if (q not in p384_all and sku_meta[q]["slice"] == "volume")]
        du_flv = [p == q for p, q in zip(pred, q_ids200) if (q not in p384_all and sku_meta[q]["slice"] == "flavor")]
        out[name] = {
            "overall_R1": round(float(np.mean(ov_ok) * 100), 2),
            "diff_seen_128_n": len(seen_ok),
            "diff_seen_128_R1": round(float(np.mean(seen_ok) * 100), 2),
            "double_unseen_36_n": len(unseen_ok),
            "double_unseen_36_R1": round(float(np.mean(unseen_ok) * 100), 2),
            "du_vol_n": len(du_vol),
            "du_vol_R1": round(float(np.mean(du_vol) * 100), 2) if du_vol else None,
            "du_flv_n": len(du_flv),
            "du_flv_R1": round(float(np.mean(du_flv) * 100), 2) if du_flv else None,
        }
        print(
            f"  {name:22s} | All={out[name]['overall_R1']:5.2f}% | Diff-Seen 128={out[name]['diff_seen_128_R1']:5.2f}% (n={len(seen_ok)}) "
            f"| Double-Unseen 36={out[name]['double_unseen_36_R1']:5.2f}% (n={len(unseen_ok)}, Vol={out[name]['du_vol_R1']}%, Flv={out[name]['du_flv_R1']}%)"
        )
        del model
        torch.cuda.empty_cache()
    return out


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

    tr_crops = list(csv.DictReader(open(data_dir / "train_crops.csv", encoding="utf-8")))
    scale_prior_audit = run_scale_prior_audit(root, dev, skus, tr_crops, va_crops, ms_dir)
    double_unseen_audit = run_double_unseen_audit(root, dev, skus, va_crops, ms_dir)

    out_json = m_dir / "targeted_suite_audit.json"
    out_json.write_text(json.dumps({
        "stretch_factors": stretch_factors,
        "tilt_factors": tilt_factors,
        "audit": audit,
        "geometry": geom,
        "scale_prior_audit": scale_prior_audit,
        "double_unseen_audit": double_unseen_audit,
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
    fig, axes = plt.subplots(1, 2, figsize=(16.2, 6.8))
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
    ax.set_title("±20% Counterfactual Stretch (z_vol Sensitivity)", pad=84, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.6, frameon=False)

    ax = axes[1]
    for l, d, c, ls in curves:
        ax.plot(xs_ti, d["tilt_r1"], marker="s", ms=4.5, lw=2.0, color=c, linestyle=ls,
                label=f"{l} ({-d['tilt_r1_drop_12']:+.2f} pp)")
    ax.set_xlabel("Overhead Perspective Tilt (%)")
    ax.set_ylabel("z_vol Top-1 Accuracy (%)")
    ax.set_title("0% → 12% Perspective Tilt Robustness", pad=84, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.6, frameon=False)

    out_geo = root / "results/1k/figures/targeted_geometry.png"
    plt.tight_layout()
    plt.savefig(out_geo, dpi=180)
    plt.close()
    print(f"Saved {out_geo}")


if __name__ == "__main__":
    main()
