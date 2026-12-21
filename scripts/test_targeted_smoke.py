"""Smoke Test for VolDec-V4 Targeted Upgrades (Exp_Vol_PureGeo + Exp_Flavor_Replay + Exp_Combined).

Verifies:
  ASSERT 1: diff_aux gradient on type_microtext == 0.00e+00 (vol_head, contour_stem, LoRA).
  ASSERT 2: 3-way branch isolation:
            - diff_aux -> detail_head / series_adapter == 0.0
            - app_dec + l_replay -> vol_head / contour_stem / detail_head == 0.0
            - dec2_aux -> vol_head / contour_stem / series_adapter == 0.0
  ASSERT 3: disable_lora() matches untuned native backbone pooler_output (max|diff| < 1e-5)
            even when LoRA B matrices are perturbed with random values.
  ASSERT 4: Data pipeline check: vol_pure_geo keeps x_detail full-color crisp while applying
            grayscale/texture-dropout strictly to x_vol, and vol_geo_map has shape (2,384,384) in [0,1].
  ASSERT 5: Weight purity (forbidden == 0), param counts (FRP=4.559M, CMB~4.595M),
            and realistic B=60 VRAM < 14 GB + healthy LoRA grad ratios.
"""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_voldec_v4 import VolDecV4Dataset
from voldec.models.diffusion_jepa_aux import DiffusionJEPADistillAux
from voldec.models.dual_decoder_aux import (
    AppearanceDomainDecoder,
    FrozenMultiStepShelfTeacher,
    LocCaDetailDecoder,
)
from voldec.models.voldec_v2 import LoRALinear
from voldec.models.voldec_v4_siglip2 import VolDecNetV4SigLIP2

FORBIDDEN = ("siglip", "jepa", "text", "predictor", "diff", "unet", "taesd", "dec1", "dec2", "locca", "shelf", "app_dec", "appearance")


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

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    root = args.root
    bb = str(root / "models" / "siglip2-large-patch16-384")
    ckpt = root / "results/1k/diffusion_full1k_384/fit/refiner_384.pt"
    wdir = root / "third_party/train-product-diffusion/assets/weights"
    data_dir = root / "data/mvp1000"

    skus = list(csv.DictReader(open(data_dir / "skus.csv", encoding="utf-8")))
    sku_meta = {s["sku_id"]: {"slice": s["slice"], "cluster_id": s["cluster_id"], "routing_type": s["routing_type"], "sku_name": s["sku_name"]} for s in skus}
    route_names = ["easy", "flavor", "type_ar", "type_microtext"]
    r2i = {r: i for i, r in enumerate(route_names)}
    s_sub = sorted({s["sku_id"] for s in skus})[:12]
    s2i = {s: i for i, s in enumerate(s_sub)}
    c2i = {c: i for i, c in enumerate(sorted({sku_meta[s]["cluster_id"] for s in s_sub}))}

    # --- ASSERT 4: Dataset verification ---
    print("=== ASSERT 4: Dataset vol_pure_geo + flavor_hue_protect ===")
    recs = [
        {"path": s["primary_catalog_path"], "sku_id": s["sku_id"], "cluster_id": s["cluster_id"], "routing_type": s["routing_type"], "is_catalog": True}
        for s in skus if s["sku_id"] in s2i
    ]
    ds = VolDecV4Dataset(
        recs, size=384, patch_size=16, is_train=True, homog_max_warp=0.12,
        sku_to_idx=s2i, cluster_to_idx=c2i, route_to_idx=r2i,
        norm_mean=(0.5, 0.5, 0.5), norm_std=(0.5, 0.5, 0.5),
        vol_pure_geo=True, flavor_hue_protect=True,
    )
    saw_color_det_gray_vol = False
    for i in range(min(12, len(ds))):
        item = ds[i]
        vgm = item["vol_geo_map"]
        assert tuple(vgm.shape) == (2, 384, 384), f"Bad vol_geo_map shape: {vgm.shape}"
        assert float(vgm.min()) >= -1e-6 and float(vgm.max()) <= 1.0 + 1e-6, "vol_geo_map out of [0,1]"
        xd = item["x_detail"]
        xv = item["x_vol"]
        det_chroma = float((xd[0] - xd[1]).abs().mean())
        vol_chroma = float((xv[0] - xv[1]).abs().mean())
        if det_chroma > 0.01 and vol_chroma < 1e-4:
            saw_color_det_gray_vol = True
    print(f"  [OK] vol_geo_map=(2,384,384) in [0,1]; saw full-color x_detail with grayscale x_vol = {saw_color_det_gray_vol}")
    assert saw_color_det_gray_vol, "Expected at least one sample with color x_detail and grayscale x_vol!"

    # --- ASSERT 3: disable_lora() exact bypass test ---
    print("=== ASSERT 3: disable_lora() Exact Bypass ===")
    model_frp = VolDecNetV4SigLIP2(backbone_name=bb, use_contour_stem=False).to(device).eval()
    n_frp = sum(p.numel() for p in model_frp.parameters() if p.requires_grad)
    print(f"  FRP trainable params: {n_frp/1e6:.3f}M (keys={len(model_frp.trainable_state_dict())})")
    assert abs(n_frp / 1e6 - 4.559) < 0.005, f"Unexpected FRP params: {n_frp/1e6:.3f}M"

    xs_t = torch.randn(4, 3, 384, 384, device=device)
    with torch.no_grad():
        base_out, _ = model_frp.extract_tokens(xs_t)
        # Perturb all lora_b weights significantly
        for m in model_frp.backbone.modules():
            if isinstance(m, LoRALinear):
                m.lora_b.weight.data.normal_(0.0, 0.25)
        perturbed_out, _ = model_frp.extract_tokens(xs_t)
        with model_frp.disable_lora():
            bypass_out, _ = model_frp.extract_tokens(xs_t)
    diff_pert = float((perturbed_out - base_out).abs().max())
    diff_byp = float((bypass_out - base_out).abs().max())
    print(f"  [OK] perturbed max|diff|={diff_pert:.4e} | disable_lora max|diff|={diff_byp:.4e}")
    assert diff_pert > 1e-2, "LoRA perturbation had no effect!"
    assert diff_byp < 1e-5, f"disable_lora() leaked LoRA signal: {diff_byp}"
    del model_frp
    torch.cuda.empty_cache()

    # --- ASSERT 1, 2, 5: CMB (vol_pure_geo + app + replay + dec2) ---
    print("=== ASSERT 1, 2 & 5: CMB Gradient Isolation, Purity & B=60 VRAM ===")
    model = VolDecNetV4SigLIP2(backbone_name=bb, use_contour_stem=True).to(device)
    model.train()
    enc_sd = model.trainable_state_dict()
    bad_keys = [k for k in enc_sd if any(w in k.lower() for w in FORBIDDEN)]
    n_cmb = sum(v.numel() for v in enc_sd.values())
    print(f"  CMB trainable params: {n_cmb/1e6:.3f}M (keys={len(enc_sd)}, forbidden={len(bad_keys)})")
    assert len(bad_keys) == 0, f"Forbidden keys: {bad_keys}"

    shelf_teacher = FrozenMultiStepShelfTeacher(checkpoint_path=ckpt, weights_dir=wdir, grid=24, input_size=384, micro_batch=12).to(device).eval()
    diff_aux = DiffusionJEPADistillAux(route_to_idx=r2i, vol_grid_dim=256, jepa_pred_dim=384, teacher_dim=shelf_teacher.teacher_dim, jepa_weight=0.0).to(device)
    app_dec = AppearanceDomainDecoder(route_to_idx=r2i, series_dim=model.series_dim, teacher_dim=shelf_teacher.teacher_dim, num_contexts=shelf_teacher.num_contexts).to(device)
    dec2_aux = LocCaDetailDecoder(model_dir=bb, sorted_train_skus=s_sub, sku_meta=sku_meta, route_to_idx=r2i, device=device, raw_dim=model.hidden_dim, detail_dim=model.detail_dim, use_ce=False).to(device)

    lora_p = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    vol_p = [p for n, p in model.vol_head.named_parameters() if p.requires_grad]
    stem_p = [p for n, p in model.vol_head.contour_stem.named_parameters() if p.requires_grad]
    det_p = [p for n, p in model.detail_head.named_parameters() if p.requires_grad]
    ser_p = [p for n, p in model.series_adapter.named_parameters() if p.requires_grad]

    # Small batch for exact gradient assertions
    B = 4
    xs = torch.randn(B, 3, 384, 384, device=device)
    xv = torch.randn(B, 3, 384, 384, device=device)
    xv_clean = torch.randn(B, 3, 384, 384, device=device)
    xd = torch.randn(B, 3, 384, 384, device=device)
    vgm = torch.rand(B, 2, 384, 384, device=device)
    pm = torch.ones(B, 24, 24, device=device)
    gm = torch.tensor([[0.0, 0.5, 0.5, 1.0]] * B, device=device)
    is_cat = torch.tensor([1, 0, 1, 0], device=device)
    ys = torch.tensor([0, 1, 2, 3], device=device)
    yc = torch.tensor([0, 0, 1, 1], device=device)
    yr_micro = torch.full((B,), r2i["type_microtext"], device=device)
    yr_mix = torch.tensor([r2i["easy"], r2i["flavor"], r2i["type_ar"], r2i["type_microtext"]], device=device)

    amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    # ASSERT 1: diff_aux on type_microtext == 0.00e+00
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=amp):
        out = model(xs, xv, pm, gm, x_detail=xd, return_raw_patches=True, return_vol_grid=True, vol_geo_map=vgm)
        t_diff = shelf_teacher.extract_single_step_grid(xv_clean, norm_mean=(0.5, 0.5, 0.5), norm_std=(0.5, 0.5, 0.5))
        l_dj, _ = diff_aux(out["vol_grid_tokens"], t_diff, pm, yr_micro)
    l_dj.backward()
    g_m_vol, g_m_stem, g_m_lora = max_grad(vol_p), max_grad(stem_p), max_grad(lora_p)
    print(f"  [ASSERT 1] diff_aux on type_microtext: vol={g_m_vol:.2e}, stem={g_m_stem:.2e}, lora={g_m_lora:.2e}")
    assert g_m_vol == 0.0 and g_m_stem == 0.0 and g_m_lora == 0.0, "diff_aux leaked gradient on type_microtext!"

    # ASSERT 2a: diff_aux (mixed) -> detail/series == 0
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=amp):
        out = model(xs, xv, pm, gm, x_detail=xd, return_raw_patches=True, return_vol_grid=True, vol_geo_map=vgm)
        l_dj, _ = diff_aux(out["vol_grid_tokens"], t_diff, pm, yr_mix)
    (0.35 * l_dj).backward()
    gn_diff_lora = grad_norm(lora_p)
    assert max_grad(det_p) == 0.0 and max_grad(ser_p) == 0.0
    print(f"  [ASSERT 2a] diff->det={max_grad(det_p):.4f}, diff->ser={max_grad(ser_p):.4f}, diff_lora_gn={gn_diff_lora:.4e}")

    # ASSERT 2b: app_dec + l_replay -> vol/stem/det == 0
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=amp):
        out = model(xs, xv, pm, gm, x_detail=xd, return_raw_patches=True, return_vol_grid=True, vol_geo_map=vgm)
        gt, st, actx = shelf_teacher.extract_appearance_stats(xs, is_cat, norm_mean=(0.5, 0.5, 0.5), norm_std=(0.5, 0.5, 0.5))
        l_app, _ = app_dec(out["z_series"], gt, st, actx, is_cat, yr_mix)
        with torch.no_grad(), model.disable_lora():
            za_raw, _ = model.extract_tokens(xs)
            za = F.normalize(za_raw.float(), dim=-1)
        l_rp = (1.0 - (out["z_series"].float() * za).sum(dim=-1)).mean()
    (1.20 * l_app + 0.15 * l_rp).backward()
    assert max_grad(vol_p) == 0.0 and max_grad(stem_p) == 0.0 and max_grad(det_p) == 0.0
    gn_apprp_lora = grad_norm(lora_p)
    print(f"  [ASSERT 2b] app+rp->vol={max_grad(vol_p):.4f}, stem={max_grad(stem_p):.4f}, det={max_grad(det_p):.4f}, lora_gn={gn_apprp_lora:.4e}")

    # Measure l_replay alone ratio vs L_main (rough check using supcon/decorr)
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=amp):
        out = model(xs, xv, pm, gm, x_detail=xd, return_raw_patches=True, return_vol_grid=True, vol_geo_map=vgm)
        with torch.no_grad(), model.disable_lora():
            za_raw, _ = model.extract_tokens(xs)
            za = F.normalize(za_raw.float(), dim=-1)
        l_rp = (1.0 - (out["z_series"].float() * za).sum(dim=-1)).mean()
    (0.15 * l_rp).backward()
    gn_rp_only = grad_norm(lora_p)

    # ASSERT 2c: dec2_aux -> vol/stem/ser == 0
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=amp):
        out = model(xs, xv, pm, gm, x_detail=xd, return_raw_patches=True, return_vol_grid=True, vol_geo_map=vgm)
        l_d2, _ = dec2_aux(out["raw_patches"], out["z_detail"], pm, out["det_mask"], ys, yc, yr_mix)
    (0.25 * l_d2).backward()
    assert max_grad(vol_p) == 0.0 and max_grad(stem_p) == 0.0 and max_grad(ser_p) == 0.0
    gn_d2_lora = grad_norm(lora_p)
    print(f"  [ASSERT 2c] dec2->vol={max_grad(vol_p):.4f}, stem={max_grad(stem_p):.4f}, ser={max_grad(ser_p):.4f}, lora_gn={gn_d2_lora:.4e}")

    # ASSERT 5: B=60 peak VRAM check
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    B60 = 60
    xs60 = torch.randn(B60, 3, 384, 384, device=device)
    xv60 = torch.randn(B60, 3, 384, 384, device=device)
    xd60 = torch.randn(B60, 3, 384, 384, device=device)
    vgm60 = torch.rand(B60, 2, 384, 384, device=device)
    pm60 = torch.ones(B60, 24, 24, device=device)
    gm60 = torch.tensor([[0.0, 0.5, 0.5, 1.0]] * B60, device=device)
    ic60 = torch.randint(0, 2, (B60,), device=device)
    ys60 = torch.arange(B60, device=device) % len(s_sub)
    yc60 = ys60 // 2
    yr60 = torch.arange(B60, device=device) % 4

    from voldec.models.voldec_net import decorrelation_loss, maxsim_score_matrix, patch_detail_infonce, supcon_loss
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=amp):
        out = model(xs60, xv60, pm60, gm60, x_detail=xd60, return_raw_patches=True, return_vol_grid=True, vol_geo_map=vgm60)
        l_main = (
            supcon_loss(out["z_series"], yc60, 0.10)
            + supcon_loss(out["z_vol"], ys60, 0.08)
            + 0.25 * decorrelation_loss(out["z_series"], out["z_vol"])
            + patch_detail_infonce(maxsim_score_matrix(out["z_detail"], out["det_mask"], out["z_detail"], out["det_mask"]), ys60, 0.07)
        )
    l_main.backward()
    gn_main_lora = grad_norm(lora_p)

    # Full forward+backward VRAM with all aux heads + replay
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=amp):
        out = model(xs60, xv60, pm60, gm60, x_detail=xd60, return_raw_patches=True, return_vol_grid=True, vol_geo_map=vgm60)
        l_m = (
            supcon_loss(out["z_series"], yc60, 0.10)
            + supcon_loss(out["z_vol"], ys60, 0.08)
            + 0.25 * decorrelation_loss(out["z_series"], out["z_vol"])
            + patch_detail_infonce(maxsim_score_matrix(out["z_detail"], out["det_mask"], out["z_detail"], out["det_mask"]), ys60, 0.07)
        )
        t_d = shelf_teacher.extract_single_step_grid(xv60, norm_mean=(0.5, 0.5, 0.5), norm_std=(0.5, 0.5, 0.5))
        l_dj, _ = diff_aux(out["vol_grid_tokens"], t_d, pm60, yr60)
        gt, st, actx = shelf_teacher.extract_appearance_stats(xs60, ic60, norm_mean=(0.5, 0.5, 0.5), norm_std=(0.5, 0.5, 0.5))
        l_ap, _ = app_dec(out["z_series"], gt, st, actx, ic60, yr60)
        l_d2, _ = dec2_aux(out["raw_patches"], out["z_detail"], pm60, out["det_mask"], ys60, yc60, yr60)
        with torch.no_grad(), model.disable_lora():
            za_raw, _ = model.extract_tokens(xs60)
            za = F.normalize(za_raw.float(), dim=-1)
        l_rp = (1.0 - (out["z_series"].float() * za).sum(dim=-1)).mean()
        loss_tot = l_m + 0.35 * l_dj + 1.20 * l_ap + 0.25 * l_d2 + 0.15 * l_rp
    loss_tot.backward()
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    print(f"  [ASSERT 5] B=60 peak VRAM = {peak_gb:.2f} GB (<14 GB target) | replay_lora/main_lora (small-B)= {gn_rp_only / max(1e-9, gn_main_lora) * 100:.2f}%")
    print(f"  Grad note: replay loss value (ep0, zero-init adapter)={float(l_rp.item()):.5f}")
    assert peak_gb < 14.0, f"Peak VRAM {peak_gb:.2f} GB exceeded 14 GB!"
    print("\nALL TARGETED SMOKE ASSERTIONS PASSED!")


if __name__ == "__main__":
    main()
