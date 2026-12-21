"""Smoke test & gradient-isolation audit for Dual-Decoder VolDec-V4 (0 synthetic RGB!).

Verifies:
  1. Scalar magnitude & gradient L2 norm ratios on shared LoRA, vol_head, detail_head
     for L_main, λ_dec1 * L_dec1, and λ_dec2 * L_dec2.
  2. HARD ASSERT 1: type_microtext sample produces EXACTLY 0.0 gradient via Decoder 1.
  3. HARD ASSERT 2: Decoder 1 produces EXACTLY 0.0 gradient on detail_head;
                    Decoder 2 produces EXACTLY 0.0 gradient on vol_head.
  4. HARD ASSERT 3: model.trainable_state_dict() contains ZERO auxiliary keys.
  5. Peak VRAM < 20 GB at B=36 and B=60.
"""

import argparse
import csv
import math
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voldec.models.dual_decoder_aux import (
    FrozenMultiStepShelfTeacher,
    LatentShelfDomainDecoder,
    LocCaDetailDecoder,
)
from voldec.models.jepa_aux import LatentJEPAPredictor, sample_jepa_block_mask
from voldec.models.siglip2_aux import SigLIP2TextAuxiliary, build_sku_text_prompt
from voldec.models.voldec_net import decorrelation_loss, maxsim_score_matrix, patch_detail_infonce, supcon_loss
from voldec.models.voldec_v4_siglip2 import VolDecNetV4SigLIP2


def grad_norm(params):
    s = 0.0
    for p in params:
        if p.grad is not None:
            s += float(p.grad.detach().float().pow(2).sum().item())
    return math.sqrt(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--diff-input-size", type=int, default=384)
    ap.add_argument("--diff-ckpt", type=Path, default=Path("/datadrive/haoyu/VolDec/results/1k/diffusion_full1k_384/fit/refiner_384.pt"))
    ap.add_argument("--lambda-dec1", type=float, default=0.80)
    ap.add_argument("--lambda-dec2", type=float, default=0.35)
    args = ap.parse_args()

    dev = torch.device(args.device)
    root = Path("/datadrive/haoyu/VolDec")
    bb = str(root / "models" / "siglip2-large-patch16-384")
    with open(root / "data" / "mvp1000" / "skus.csv", encoding="utf-8") as f:
        skus = list(csv.DictReader(f))
    sku_meta = {s["sku_id"]: s for s in skus}
    sample_skus = [s["sku_id"] for s in skus[:30]]
    route_to_idx = {"easy": 0, "flavor": 1, "type_ar": 2, "type_microtext": 3}

    model = VolDecNetV4SigLIP2(backbone_name=bb, lora_last_n=6, lora_rank=16, ar_alpha=0.10).to(dev)
    prompts = [build_sku_text_prompt(sku_meta[s]["sku_name"]) for s in sample_skus]
    sig_aux = SigLIP2TextAuxiliary(bb, prompts, device=dev, series_dim=model.series_dim, direct_series_align=True).to(dev)
    jepa_aux = LatentJEPAPredictor(in_dim=model.hidden_dim, pred_dim=384, depth=2, heads=6, grid=24).to(dev)
    shelf_t = FrozenMultiStepShelfTeacher(
        checkpoint_path=args.diff_ckpt,
        input_size=args.diff_input_size,
        micro_batch=12,
    ).to(dev).eval()
    dec1 = LatentShelfDomainDecoder(route_to_idx, in_dim=256, teacher_dim=shelf_t.teacher_dim, grid=24, num_contexts=shelf_t.num_contexts).to(dev)
    dec2 = LocCaDetailDecoder(bb, sample_skus, sku_meta, route_to_idx, device=dev, raw_dim=model.hidden_dim, detail_dim=model.detail_dim).to(dev)

    lora_p = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.")]
    vol_p = list(model.vol_head.parameters())
    det_p = list(model.detail_head.parameters())

    # 1. Gradient isolation & magnitude check at B=36
    B = 36
    xs = torch.randn(B, 3, 384, 384, device=dev).clamp(-1, 1)
    xv = torch.randn(B, 3, 384, 384, device=dev).clamp(-1, 1)
    xd = torch.randn(B, 3, 384, 384, device=dev).clamp(-1, 1)
    pm = torch.ones(B, 24, 24, device=dev)
    gm = torch.tensor([[0.0, 0.5, 0.5, 0.8]], device=dev).expand(B, 4).contiguous()
    is_cat = torch.tensor([i % 2 for i in range(B)], device=dev, dtype=torch.long)
    ys = torch.arange(18, device=dev).repeat_interleave(2)
    yc = (torch.arange(18, device=dev) // 3).repeat_interleave(2)
    yr = torch.tensor([i % 4 for i in range(B)], device=dev)

    # Check anti-poisoning: type_microtext (route=3) MUST have 0.0 grad via dec1
    vg_test = torch.randn(B, 576, 256, device=dev, requires_grad=True)
    t_shelf, s_ctx = shelf_t(xv, is_cat)
    l_d1_only, d1_st = dec1(vg_test, t_shelf, s_ctx, is_cat, pm, yr)
    l_d1_only.backward()
    mt_idx = (yr == 3)
    mt_max_g = float(vg_test.grad[mt_idx].abs().max().item())
    ar_mean_g = float(vg_test.grad[yr == 2].norm(dim=(1, 2)).mean().item())
    print(f"[ASSERT 1] Decoder 1 microtext max|grad|={mt_max_g:.2e} | type_ar mean_grad={ar_mean_g:.5f} | {d1_st}")
    assert mt_max_g == 0.0, f"MicroText leaked into Decoder 1 grad: {mt_max_g}"
    assert ar_mean_g > 0.0

    # Measure individual loss gradient norms on shared LoRA, vol_head, detail_head
    def measure(tag, compute_fn):
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(xs, xv, pm, gm, x_detail=xd, return_raw_patches=True, return_vol_grid=True)
            loss = compute_fn(out)
        loss.backward()
        g_l, g_v, g_d = grad_norm(lora_p), grad_norm(vol_p), grad_norm(det_p)
        print(f"  [{tag:10s}] loss={float(loss.item()):.4f} | grad_lora={g_l:.4f} | grad_vol={g_v:.4f} | grad_det={g_d:.4f}")
        return float(loss.item()), g_l, g_v, g_d

    print("[GRADIENT BALANCE & ASSERT 2]")
    lm, gl_m, gv_m, gd_m = measure("L_main", lambda o: (
        supcon_loss(o["z_series"], yc, 0.10) + supcon_loss(o["z_vol"], ys, 0.08)
        + 0.25 * decorrelation_loss(o["z_series"], o["z_vol"])
        + patch_detail_infonce(maxsim_score_matrix(o["z_detail"], o["det_mask"], o["z_detail"], o["det_mask"]), ys, 0.07)
        + 0.4 * sig_aux(o["z_series"], o["z_vol"], o["z_detail"], o["det_mask"], ys, yc)
    ))
    ld1, gl_1, gv_1, gd_1 = measure("λ1*L_dec1", lambda o: args.lambda_dec1 * dec1(o["vol_grid_tokens"], t_shelf, s_ctx, is_cat, pm, yr)[0])
    ld2, gl_2, gv_2, gd_2 = measure("λ2*L_dec2", lambda o: args.lambda_dec2 * dec2(o["raw_patches"], o["z_detail"], pm, o["det_mask"], ys, yc, yr)[0])
    assert gd_1 == 0.0, f"Decoder 1 leaked onto detail_head: {gd_1}"
    assert gv_2 == 0.0, f"Decoder 2 leaked onto vol_head: {gv_2}"
    print(f"  Ratios vs L_main LoRA grad: dec1={gl_1/max(1e-8, gl_m)*100:.1f}%, dec2={gl_2/max(1e-8, gl_m)*100:.1f}%")
    print(f"  Ratios on branch heads: dec1/vol={gv_1/max(1e-8, gv_m)*100:.1f}%, dec2/det={gd_2/max(1e-8, gd_m)*100:.1f}%")

    # 3. Full step timing & peak VRAM at B=36 and B=60
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad] + list(sig_aux.parameters()) + [p for p in jepa_aux.parameters() if p.requires_grad] + list(dec1.parameters()) + list(dec2.parameters()),
        lr=2e-4,
    )
    for B_t in (36, 60):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
        xs_t = torch.randn(B_t, 3, 384, 384, device=dev).clamp(-1, 1)
        xv_t = torch.randn(B_t, 3, 384, 384, device=dev).clamp(-1, 1)
        xd_t = torch.randn(B_t, 3, 384, 384, device=dev).clamp(-1, 1)
        pm_t = torch.ones(B_t, 24, 24, device=dev)
        gm_t = torch.tensor([[0.0, 0.5, 0.5, 0.8]], device=dev).expand(B_t, 4).contiguous()
        ic_t = torch.tensor([i % 2 for i in range(B_t)], device=dev, dtype=torch.long)
        ys_t = torch.arange(B_t // 2, device=dev).repeat_interleave(2)
        yc_t = (torch.arange(B_t // 2, device=dev) // 3).repeat_interleave(2)
        yr_t = torch.tensor([i % 4 for i in range(B_t)], device=dev)
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o = model(xs_t, xv_t, pm_t, gm_t, x_detail=xd_t, return_raw_patches=True, return_vol_grid=True)
            jm = sample_jepa_block_mask(xd_t, pm_t, patch_size=16, ratio_min=0.40, ratio_max=0.50)
            _, cp = model.extract_tokens(xd_t, bool_masked_pos=jm, mask_token=jepa_aux.input_mask_token)
            lj = jepa_aux(cp, o["raw_patches"], jm, pm_t)
            ts_f, sc_f = shelf_t(xv_t, ic_t)
            l1, _ = dec1(o["vol_grid_tokens"], ts_f, sc_f, ic_t, pm_t, yr_t)
            l2, st2 = dec2(o["raw_patches"], o["z_detail"], pm_t, o["det_mask"], ys_t, yc_t, yr_t)
            lt = (
                supcon_loss(o["z_series"], yc_t, 0.10) + supcon_loss(o["z_vol"], ys_t, 0.08)
                + 0.25 * decorrelation_loss(o["z_series"], o["z_vol"])
                + patch_detail_infonce(maxsim_score_matrix(o["z_detail"], o["det_mask"], o["z_detail"], o["det_mask"]), ys_t, 0.07)
                + 0.4 * sig_aux(o["z_series"], o["z_vol"], o["z_detail"], o["det_mask"], ys_t, yc_t)
                + 0.5 * lj + args.lambda_dec1 * l1 + args.lambda_dec2 * l2
            )
        lt.backward()
        opt.step()
        torch.cuda.synchronize(dev)
        pk = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
        print(f"[STEP B={B_t}] OK in {time.time()-t0:.2f}s | peak_vram={pk:.2f} GB | total={lt.item():.4f} | d1={l1.item():.3f} | d2={l2.item():.3f} (vocab={st2['vocab']})")
        assert math.isfinite(lt.item()) and pk < 20.0

    # 4. Forbidden keys assertion
    forb = [
        k for k in model.trainable_state_dict()
        if any(w in k.lower() for w in ("siglip", "jepa", "text", "predictor", "diff", "unet", "taesd", "dec1", "dec2", "locca", "shelf"))
    ]
    print(f"[ASSERT 3] trainable_params={sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.3f}M | forbidden={forb}")
    assert len(forb) == 0
    shelf_t.remove_hooks()
    print("ALL DUAL-DECODER SMOKE TESTS & HARD ISOLATION ASSERTIONS PASSED!")


if __name__ == "__main__":
    main()
