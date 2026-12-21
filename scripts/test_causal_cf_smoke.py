"""Phase C Smoke Test & Hyperparameter Calibration for:
  - Counterfactual erasure & invariance losses (l_cf_vol, l_cf_ser)
  - Causal-guided JEPA target masking (causal_patch_mask)
  - DualGranularitySigLIP2Aux (ZERO grad to z_vol / vol LoRA!)
  - MultiBranchLoRALinear (EXACT 3-way backbone LoRA gradient isolation!)
  - Calibrates lambda_cf_vol, lambda_cf_ser, lambda_cov on trained s2l_jepa_frp_unseen1k/best.pt
"""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_voldec_v4 import VolDecV4Dataset
from voldec.models.jepa_aux import LatentJEPAPredictor, sample_jepa_block_mask
from voldec.models.siglip2_aux import DualGranularitySigLIP2Aux, build_dual_granularity_prompts
from voldec.models.voldec_net import decorrelation_loss, maxsim_score_matrix, patch_detail_infonce, supcon_loss
from voldec.models.voldec_v2 import MultiBranchLoRALinear
from voldec.models.voldec_v4_siglip2 import VolDecNetV4SigLIP2

FORBIDDEN = (
    "siglip", "jepa", "text", "predictor", "diff", "unet",
    "taesd", "dec1", "dec2", "locca", "shelf", "app_dec", "appearance",
)


def max_grad(params):
    vals = [p.grad.detach().abs().max().item() for p in params if p.grad is not None]
    return max(vals) if vals else 0.0


def grad_norm(params):
    sq = sum(float(p.grad.detach().float().pow(2).sum().item()) for p in params if p.grad is not None)
    return sq ** 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/datadrive/haoyu/VolDec"))
    ap.add_argument("--device", default="cuda:1")
    args = ap.parse_args()

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    root = args.root
    bb = str(root / "models" / "siglip2-large-patch16-384")
    data_dir = root / "data" / "mvp1000"
    skus = list(csv.DictReader(open(data_dir / "skus.csv", encoding="utf-8")))
    sku_meta = {s["sku_id"]: {"slice": s["slice"], "cluster_id": s["cluster_id"], "routing_type": s["routing_type"], "sku_name": s["sku_name"]} for s in skus}
    cb_all = json.loads((data_dir / "causal_boxes_catalog.json").read_text())["boxes"]

    # Pick 4 twin clusters (8 SKUs) with boxes
    s_sub = [s["sku_id"] for s in skus if cb_all.get(s["sku_id"], {}).get("union_boxes")][:8]
    s2i = {s: i for i, s in enumerate(sorted(s_sub))}
    c2i = {c: i for i, c in enumerate(sorted({sku_meta[s]["cluster_id"] for s in s_sub}))}
    r2i = {"easy": 0, "flavor": 1, "type_ar": 2, "type_microtext": 3}

    # --- 1. Dataset + Causal JEPA mask test ---
    print("=== 1. Dataset CF Pair + Causal JEPA Mask ===")
    recs = [{"path": sku_meta[s]["cluster_id"] and next(x["primary_catalog_path"] for x in skus if x["sku_id"] == s),
             "sku_id": s, "cluster_id": sku_meta[s]["cluster_id"], "routing_type": sku_meta[s]["routing_type"], "is_catalog": True}
            for s in s_sub]
    ds = VolDecV4Dataset(
        recs, size=384, patch_size=16, is_train=True, homog_max_warp=0.12,
        sku_to_idx=s2i, cluster_to_idx=c2i, route_to_idx=r2i,
        norm_mean=(0.5, 0.5, 0.5), norm_std=(0.5, 0.5, 0.5),
        causal_boxes={s: cb_all[s] for s in s_sub}, cf_prob=1.0,
    )
    items = [ds[i] for i in range(4)]
    assert all(it["has_cf"] == 1 for it in items), "Expected has_cf==1 with cf_prob=1.0!"
    diffs_s = [float((it["x_series"] - it["x_series_cf"]).abs().mean()) for it in items]
    diffs_v = [float((it["x_vol"] - it["x_vol_cf"]).abs().mean()) for it in items]
    c_sums = [int(it["causal_patch_mask"].sum()) for it in items]
    print(f"  [OK] cf_ser mean|diff|={[round(d,4) for d in diffs_s]} | cf_vol mean|diff|={[round(d,4) for d in diffs_v]} | causal_patches={c_sums}")
    assert max(diffs_v) > 1e-4 and max(c_sums) > 0, "Counterfactual erasure had zero effect!"

    # --- 2. Exp 1 param count & purity ---
    m1 = VolDecNetV4SigLIP2(backbone_name=bb, branch_lora=False).to(dev)
    sd1 = m1.trainable_state_dict()
    p1 = sum(v.numel() for v in sd1.values())
    print(f"\n=== 2. Param Counts & Purity ===")
    print(f"  Exp 1 (shared LoRA): keys={len(sd1)}, params={p1/1e6:.3f}M, forbidden={len([k for k in sd1 if any(w in k.lower() for w in FORBIDDEN)])}")
    assert abs(p1 / 1e6 - 4.559) < 0.005
    del m1

    # --- 3. Exp 2 MultiBranchLoRA + DualGranularitySigLIP2Aux 3-way LoRA isolation ---
    print("\n=== 3. Exact 3-Way Backbone LoRA Isolation + disable_lora() ===")
    m2 = VolDecNetV4SigLIP2(backbone_name=bb, branch_lora=True, branch_lora_rank=8).to(dev)
    sd2 = m2.trainable_state_dict()
    bad2 = [k for k in sd2 if any(w in k.lower() for w in FORBIDDEN)]
    p2 = sum(v.numel() for v in sd2.values())
    print(f"  Exp 2 (branch LoRA r=8): keys={len(sd2)}, params={p2/1e6:.3f}M, forbidden={len(bad2)}")
    assert len(bad2) == 0, f"Forbidden keys: {bad2}"

    ser_lora = [p for n, p in m2.named_parameters() if p.requires_grad and "lora_" in n and ".series." in n]
    vol_lora = [p for n, p in m2.named_parameters() if p.requires_grad and "lora_" in n and ".vol." in n]
    det_lora = [p for n, p in m2.named_parameters() if p.requires_grad and "lora_" in n and ".detail." in n]
    vol_head_p = [p for p in m2.vol_head.parameters() if p.requires_grad]
    det_head_p = [p for p in m2.detail_head.parameters() if p.requires_grad]
    ser_head_p = [p for p in m2.series_adapter.parameters() if p.requires_grad]
    assert len(ser_lora) > 0 and len(vol_lora) > 0 and len(det_lora) > 0

    # disable_lora bypass test with perturbed branch adapters
    xt = torch.randn(2, 3, 384, 384, device=dev)
    m2.eval()
    with torch.no_grad():
        base_o, _ = m2.extract_tokens(xt, branch="series")
        for mod in m2.backbone.modules():
            if isinstance(mod, MultiBranchLoRALinear):
                for br in mod.branches:
                    mod.lora_b[br].weight.data.normal_(0.0, 0.2)
        pert_o, _ = m2.extract_tokens(xt, branch="vol")
        with m2.disable_lora():
            byp_o, _ = m2.extract_tokens(xt, branch="vol")
    dp = float((pert_o - base_o).abs().max())
    db = float((byp_o - base_o).abs().max())
    print(f"  [disable_lora] perturbed max|diff|={dp:.4e} | bypass max|diff|={db:.4e}")
    assert dp > 1e-2 and db < 1e-5
    # Restore zeros
    for mod in m2.backbone.modules():
        if isinstance(mod, MultiBranchLoRALinear):
            for br in mod.branches:
                mod.lora_b[br].weight.data.normal_(0.0, 0.01)

    m2.train()
    mp, dpr = build_dual_granularity_prompts(sorted(s_sub), sku_meta)
    dg_aux = DualGranularitySigLIP2Aux(bb, mp, dpr, device=dev, series_dim=m2.series_dim, detail_dim=m2.detail_dim, twin_weight=4.0).to(dev)
    jepa_aux = LatentJEPAPredictor(in_dim=m2.hidden_dim, pred_dim=384, depth=2, heads=6, grid=24).to(dev)

    xs = torch.stack([it["x_series"] for it in items]).to(dev)
    xs_cf = torch.stack([it["x_series_cf"] for it in items]).to(dev)
    xv = torch.stack([it["x_vol"] for it in items]).to(dev)
    xv_cf = torch.stack([it["x_vol_cf"] for it in items]).to(dev)
    xd = torch.stack([it["x_detail"] for it in items]).to(dev)
    pm = torch.stack([it["patch_mask"] for it in items]).to(dev)
    cpm = torch.stack([it["causal_patch_mask"] for it in items]).to(dev)
    gm = torch.stack([it["geo_meta"] for it in items]).to(dev)
    ys = torch.tensor([0, 1, 2, 3], device=dev)
    yc = torch.tensor([0, 0, 1, 1], device=dev)
    amp = torch.bfloat16

    # Path A: l_ser + l_replay + l_cf_ser + dual_siglip_macro -> vol/detail LoRA == 0
    m2.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=amp):
        out = m2(xs, xv, pm, gm, x_detail=xd, return_raw_patches=True)
        zs_cf = m2.encode_series(xs_cf)
        with torch.no_grad(), m2.disable_lora():
            za = F.normalize(m2.extract_tokens(xs)[0].float(), dim=-1)
        l_m_txt, _ = dg_aux(out["z_series"], out["z_detail"], out["det_mask"], ys, yc, return_parts=True)
        l_a = supcon_loss(out["z_series"], yc, 0.10) + 0.15 * (1 - (out["z_series"].float() * za).sum(-1)).mean() + 0.5 * (1 - (out["z_series"].float() * zs_cf.float()).sum(-1)).mean() + 0.14 * l_m_txt
    l_a.backward()
    print(f"  [ISO A ser+rp+cf_s+mac] -> ser_L={max_grad(ser_lora):.2e}, vol_L={max_grad(vol_lora):.2e}, det_L={max_grad(det_lora):.2e}, vol_H={max_grad(vol_head_p):.2e}, det_H={max_grad(det_head_p):.2e}")
    assert max_grad(vol_lora) == 0.0 and max_grad(det_lora) == 0.0 and max_grad(vol_head_p) == 0.0 and max_grad(det_head_p) == 0.0 and max_grad(ser_lora) > 0.0

    # Path B: l_vol + l_cf_vol -> series/detail LoRA == 0
    m2.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=amp):
        out = m2(xs, xv, pm, gm, x_detail=xd, return_raw_patches=True)
        zv_cf = m2.encode_vol_only(xv_cf, pm, gm)
        l_b = supcon_loss(out["z_vol"], ys, 0.08) + 0.5 * (1 - (out["z_vol"].float() * zv_cf.float()).sum(-1)).mean()
    l_b.backward()
    print(f"  [ISO B vol+cf_v]        -> ser_L={max_grad(ser_lora):.2e}, vol_L={max_grad(vol_lora):.2e}, det_L={max_grad(det_lora):.2e}, ser_H={max_grad(ser_head_p):.2e}, det_H={max_grad(det_head_p):.2e}")
    assert max_grad(ser_lora) == 0.0 and max_grad(det_lora) == 0.0 and max_grad(ser_head_p) == 0.0 and max_grad(det_head_p) == 0.0 and max_grad(vol_lora) > 0.0

    # Path C: l_det + l_jepa + dual_siglip_diff -> series/vol LoRA == 0
    m2.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=amp):
        out = m2(xs, xv, pm, gm, x_detail=xd, return_raw_patches=True)
        jmask = sample_jepa_block_mask(xd, pm, patch_size=16, causal_patch_mask=cpm)
        _, ctx_pt = m2.extract_tokens(xd, bool_masked_pos=jmask, mask_token=jepa_aux.input_mask_token, branch="detail")
        l_j = jepa_aux(ctx_pt, out["raw_patches"], jmask, pm)
        _, l_d_txt = dg_aux(out["z_series"], out["z_detail"], out["det_mask"], ys, yc, return_parts=True)
        l_c = patch_detail_infonce(maxsim_score_matrix(out["z_detail"], out["det_mask"], out["z_detail"], out["det_mask"]), ys, 0.07) + 0.5 * l_j + 0.4 * l_d_txt
    l_c.backward()
    print(f"  [ISO C det+jepa+diff]   -> ser_L={max_grad(ser_lora):.2e}, vol_L={max_grad(vol_lora):.2e}, det_L={max_grad(det_lora):.2e}, ser_H={max_grad(ser_head_p):.2e}, vol_H={max_grad(vol_head_p):.2e}")
    assert max_grad(ser_lora) == 0.0 and max_grad(vol_lora) == 0.0 and max_grad(ser_head_p) == 0.0 and max_grad(vol_head_p) == 0.0 and max_grad(det_lora) > 0.0

    # DualGranularitySigLIP2Aux text -> z_vol == 0
    m2.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=amp):
        out = m2(xs, xv, pm, gm, x_detail=xd, return_raw_patches=True)
        lm, ld = dg_aux(out["z_series"], out["z_detail"], out["det_mask"], ys, yc, return_parts=True)
    (ld + 0.35 * lm).backward()
    assert max_grad(vol_lora) == 0.0 and max_grad(vol_head_p) == 0.0
    print(f"  [ISO D dual_siglip->vol] -> vol_L={max_grad(vol_lora):.2e}, vol_H={max_grad(vol_head_p):.2e}")

    # B=60 VRAM check (with B_cf=30 simulating cf_prob=0.5)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    B60 = 60
    xs60 = torch.randn(B60, 3, 384, 384, device=dev)
    xv60 = torch.randn(B60, 3, 384, 384, device=dev)
    xd60 = torch.randn(B60, 3, 384, 384, device=dev)
    xs30 = torch.randn(30, 3, 384, 384, device=dev)
    xv30 = torch.randn(30, 3, 384, 384, device=dev)
    pm60 = torch.ones(B60, 24, 24, device=dev)
    gm60 = torch.tensor([[0.0, 0.5, 0.5, 1.0]] * B60, device=dev)
    ys60 = torch.arange(B60, device=dev) % len(s_sub)
    yc60 = ys60 // 2
    m2.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=amp):
        out = m2(xs60, xv60, pm60, gm60, x_detail=xd60, return_raw_patches=True)
        zv_cf = m2.encode_vol_only(xv30, pm60[:30], gm60[:30])
        zs_cf = m2.encode_series(xs30)
        jm = sample_jepa_block_mask(xd60, pm60, patch_size=16)
        _, cp_ = m2.extract_tokens(xd60, bool_masked_pos=jm, mask_token=jepa_aux.input_mask_token, branch="detail")
        lj = jepa_aux(cp_, out["raw_patches"], jm, pm60)
        lm, ld = dg_aux(out["z_series"], out["z_detail"], out["det_mask"], ys60, yc60, return_parts=True)
        lt = (supcon_loss(out["z_series"], yc60, 0.10) + supcon_loss(out["z_vol"], ys60, 0.08) + 2.5 * decorrelation_loss(out["z_series"], out["z_vol"])
              + patch_detail_infonce(maxsim_score_matrix(out["z_detail"], out["det_mask"], out["z_detail"], out["det_mask"]), ys60, 0.07)
              + 0.5 * lj + 0.4 * (ld + 0.35 * lm)
              + 1.0 * (1 - (out["z_vol"][:30].float() * zv_cf.float()).sum(-1)).mean()
              + 0.5 * (1 - (out["z_series"][:30].float() * zs_cf.float()).sum(-1)).mean())
    lt.backward()
    peak = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
    print(f"  [VRAM] Exp 2 B=60 (B_cf=30) peak VRAM = {peak:.2f} GB (<14 GB target)")
    assert peak < 14.0, f"VRAM too high: {peak:.2f} GB"
    del m2, dg_aux, jepa_aux
    torch.cuda.empty_cache()

    # --- 4. Calibrate lambda_cf_vol, lambda_cf_ser, lambda_cov on trained s2l_jepa_frp_unseen1k ---
    print("\n=== 4. Calibrating λ_cf_vol, λ_cf_ser, λ_cov on s2l_jepa_frp_unseen1k ===")
    mc = VolDecNetV4SigLIP2(backbone_name=bb, branch_lora=False).to(dev)
    ck = torch.load(root / "results/1k/checkpoints/s2l_jepa_frp_unseen1k/best.pt", map_location="cpu", weights_only=False)
    mc.load_trainable_state_dict(ck["trainable"])
    mc.train()
    lp = [p for n, p in mc.named_parameters() if p.requires_grad and "lora_" in n]
    ds_cal = VolDecV4Dataset(
        recs, size=384, patch_size=16, is_train=True, homog_max_warp=0.12,
        sku_to_idx=s2i, cluster_to_idx=c2i, route_to_idx=r2i,
        norm_mean=(0.5, 0.5, 0.5), norm_std=(0.5, 0.5, 0.5),
        causal_boxes={s: cb_all[s] for s in s_sub}, cf_prob=1.0,
    )
    it8 = [ds_cal[i] for i in range(8)]
    xs_c = torch.stack([x["x_series"] for x in it8]).to(dev)
    xsc_c = torch.stack([x["x_series_cf"] for x in it8]).to(dev)
    xv_c = torch.stack([x["x_vol"] for x in it8]).to(dev)
    xvc_c = torch.stack([x["x_vol_cf"] for x in it8]).to(dev)
    xd_c = torch.stack([x["x_detail"] for x in it8]).to(dev)
    pm_c = torch.stack([x["patch_mask"] for x in it8]).to(dev)
    gm_c = torch.stack([x["geo_meta"] for x in it8]).to(dev)
    ys_c = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], device=dev)
    yc_c = ys_c // 2

    mc.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=amp):
        oc = mc(xs_c, xv_c, pm_c, gm_c, x_detail=xd_c)
        l_main = supcon_loss(oc["z_series"], yc_c, 0.10) + supcon_loss(oc["z_vol"], ys_c, 0.08) + patch_detail_infonce(maxsim_score_matrix(oc["z_detail"], oc["det_mask"], oc["z_detail"], oc["det_mask"]), ys_c, 0.07)
    l_main.backward()
    gn_main = grad_norm(lp)

    def cal(name, lam_list, fn):
        for lam in lam_list:
            mc.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp):
                oc = mc(xs_c, xv_c, pm_c, gm_c, x_detail=xd_c)
                lv = fn(oc)
            (lam * lv).backward()
            print(f"  {name:10s} lam={lam:5.2f} | raw={float(lv.item()):.4f} | lora_ratio={grad_norm(lp)/max(1e-9,gn_main)*100:5.2f}%")

    cal("cf_vol", [0.5, 1.0, 2.0, 3.0], lambda o: (1 - (o["z_vol"].float() * mc.encode_vol_only(xvc_c, pm_c, gm_c).float()).sum(-1)).mean())
    cal("cf_ser", [0.5, 1.0, 2.0, 3.0], lambda o: (1 - (o["z_series"].float() * mc.encode_series(xsc_c).float()).sum(-1)).mean())
    cal("b3e_cov", [0.25, 1.0, 2.5, 5.0, 10.0], lambda o: decorrelation_loss(o["z_series"], o["z_vol"]))
    print("\nALL PHASE C SMOKE ASSERTIONS PASSED!")


if __name__ == "__main__":
    main()
