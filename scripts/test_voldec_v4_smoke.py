"""GPU Smoke Test for VolDec-V4 before launching 1,000-SKU training.

Verifies:
1. Split-forward extract_tokens matches full DINOv3ViTModel forward (atol=1e-4)
   both unmasked and with bool_masked_pos.
2. Output shapes: z_series (B,768), z_vol (B,256), z_detail (B,64,128), det_mask (B,64).
3. Pure-vision trainable param count (~4.4-4.6M) and ZERO SigLIP2/JEPA keys in VolDecNetV4.
4. Full B=72 bfloat16 training step with SigLIP2 + JEPA + MaxSim + SupCon:
   finite losses, backward pass, EMA update, and peak VRAM < 22 GB.
5. LocalHNSWVolDecIndex insert + two-stage gated search (K=30, K=50).
"""

import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voldec.models.jepa_aux import LatentJEPAPredictor, sample_jepa_block_mask
from voldec.models.siglip2_aux import SigLIP2TextAuxiliary, build_sku_text_prompt
from voldec.models.voldec_net import decorrelation_loss, maxsim_score_matrix, patch_detail_infonce, supcon_loss
from voldec.models.voldec_v4 import VolDecNetV4
from voldec.retrieval.milvus_pipeline import LocalHNSWVolDecIndex


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"=== VolDec-V4 Smoke Test on {device} ===")

    model = VolDecNetV4(
        backbone_name="/datadrive/haoyu/VolDec/models/Cat2Real-DINOv3-384",
        lora_last_n=6,
        lora_rank=16,
        ar_alpha=0.08,
    ).to(device)

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    state_keys = list(model.trainable_state_dict().keys())
    forbidden = [k for k in state_keys if any(t in k.lower() for t in ("siglip", "jepa", "text", "predictor"))]
    print(f"[1] Trainable params: {n_train/1e6:.3f}M | state_keys={len(state_keys)} | forbidden={forbidden}")
    assert len(forbidden) == 0, f"Forbidden aux keys in VolDecNetV4: {forbidden}"
    assert 4.0e6 <= n_train <= 5.2e6, f"Unexpected trainable param count: {n_train}"

    # 2. Split-forward numerical equivalence (eval mode so rope_embeddings is deterministic)
    model.eval()
    x_test = torch.randn(2, 3, 384, 384, device=device)
    bmask = torch.zeros(2, 576, dtype=torch.bool, device=device)
    bmask[:, :180] = True
    with torch.no_grad():
        for tag, bm in [("unmasked", None), ("masked", bmask)]:
            ref = model.backbone(pixel_values=x_test, bool_masked_pos=bm).last_hidden_state
            cls_s, pt_s = model.extract_tokens(x_test, bool_masked_pos=bm)
            diff_cls = float((ref[:, 0, :] - cls_s).abs().max().item())
            diff_pt = float((ref[:, 1 + model.num_register_tokens :, :] - pt_s).abs().max().item())
            print(f"[2] Split-forward ({tag}): max_diff_cls={diff_cls:.2e}, max_diff_patch={diff_pt:.2e}")
            assert max(diff_cls, diff_pt) < 1e-4, f"Split-forward mismatch: {diff_cls}, {diff_pt}"

    # 3. Shape check (eval inference path)
    pm = torch.ones(2, 24, 24, device=device)
    pm[0, :3, :] = 0.0
    pm[0, -3:, :] = 0.0
    gm = torch.tensor([[0.25, 0.56, 0.44, 0.75], [-0.4, 0.40, 0.60, 0.62]], device=device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(x_test, x_test, pm, gm)
    print(
        f"[3] Inference shapes: z_series={tuple(out['z_series'].shape)}, "
        f"z_vol={tuple(out['z_vol'].shape)}, z_detail={tuple(out['z_detail'].shape)}, "
        f"det_mask={tuple(out['det_mask'].shape)}"
    )
    assert out["z_series"].shape == (2, 768)
    assert out["z_vol"].shape == (2, 256)
    assert out["z_detail"].shape == (2, 64, 128)
    assert out["det_mask"].shape == (2, 64)

    # 4. Full B=72 training step with SigLIP2 + JEPA + MaxSim + SupCon
    siglip_dir = "/datadrive/haoyu/VolDec/models/siglip2-base-patch16-224"
    prompts = [
        build_sku_text_prompt(f"TEST BRAND PRODUCT FLAVOR {i} PLASTIC BOTTLE {12 + (i % 4) * 8} FL OZ")
        for i in range(36)
    ]
    print(f"[4] Sample prompt: {prompts[0]}")
    siglip_aux = SigLIP2TextAuxiliary(siglip_dir, prompts, device=device).to(device)
    jepa_aux = LatentJEPAPredictor(in_dim=1024, pred_dim=384, depth=2, heads=6, grid=24).to(device)

    all_params = (
        [p for p in model.parameters() if p.requires_grad]
        + list(siglip_aux.parameters())
        + [p for p in jepa_aux.parameters() if p.requires_grad]
    )
    opt = torch.optim.AdamW(all_params, lr=2e-4)

    model.train()
    siglip_aux.train()
    jepa_aux.train()
    torch.cuda.reset_peak_memory_stats(device)
    B = 72
    xs = torch.randn(B, 3, 384, 384, device=device)
    xv = torch.randn(B, 3, 384, 384, device=device)
    xd = torch.randn(B, 3, 384, 384, device=device)
    pm_b = torch.ones(B, 24, 24, device=device)
    pm_b[:, :2, :] = 0.0
    pm_b[:, -2:, :] = 0.0
    gm_b = torch.randn(B, 4, device=device) * 0.2
    gm_b[:, 1] = 0.5
    gm_b[:, 2] = 0.5
    gm_b[:, 3] = 0.8
    ys = torch.arange(36, device=device).repeat_interleave(2)
    yc = (torch.arange(36, device=device) // 3).repeat_interleave(2)

    t0 = time.time()
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(xs, xv, pm_b, gm_b, x_detail=xd, return_raw_patches=True)
        jmask = sample_jepa_block_mask(xd, pm_b, patch_size=16, ratio_min=0.40, ratio_max=0.50)
        frac = float((jmask & (pm_b.reshape(B, -1) > 0.5)).sum().item()) / float((pm_b > 0.5).sum().item())
        _, ctx_pt = model.extract_tokens(xd, bool_masked_pos=jmask)

        l_ser = supcon_loss(out["z_series"], yc, temperature=0.10)
        l_vol = supcon_loss(out["z_vol"], ys, temperature=0.08)
        l_dec = decorrelation_loss(out["z_series"], out["z_vol"])
        dsim = maxsim_score_matrix(out["z_detail"], out["det_mask"], out["z_detail"], out["det_mask"])
        l_det = patch_detail_infonce(dsim, ys, temperature=0.07)
        l_sig = siglip_aux(out["z_series"], out["z_vol"], out["z_detail"], out["det_mask"], ys, yc)
        l_jepa = jepa_aux(ctx_pt, out["raw_patches"], jmask, pm_b)
        loss = l_ser + l_vol + 0.25 * l_dec + l_det + 0.4 * l_sig + 0.5 * l_jepa

    loss.backward()
    opt.step()
    jepa_aux.update_ema()
    torch.cuda.synchronize(device)
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    dt = time.time() - t0
    print(
        f"[4] B={B} step OK in {dt:.2f}s | peak_vram={peak_gb:.2f} GB | jepa_mask_frac={frac:.3f}\n"
        f"    total={loss.item():.4f} (ser={l_ser.item():.3f}, vol={l_vol.item():.3f}, "
        f"dec={l_dec.item():.3f}, det={l_det.item():.3f}, siglip={l_sig.item():.3f}, jepa={l_jepa.item():.3f})"
    )
    assert math.isfinite(loss.item()), "Non-finite loss!"
    assert peak_gb < 22.0, f"Peak VRAM {peak_gb:.2f} GB exceeded 22 GB budget!"

    # 5. LocalHNSWVolDecIndex end-to-end test
    rng = np.random.default_rng(0)
    Ng = 200
    g_ids = [f"SKU-{i:04d}" for i in range(Ng)]
    gs = rng.normal(size=(Ng, 768)).astype(np.float32)
    gs /= np.linalg.norm(gs, axis=1, keepdims=True)
    gv = rng.normal(size=(Ng, 256)).astype(np.float32)
    gv /= np.linalg.norm(gv, axis=1, keepdims=True)
    gd = rng.normal(size=(Ng, 64, 128)).astype(np.float32)
    gd /= np.linalg.norm(gd, axis=2, keepdims=True)
    gm_np = np.ones((Ng, 64), dtype=np.float32)

    idx = LocalHNSWVolDecIndex(series_dim=768, hnsw_m=16, ef_construction=200, ef_search=64)
    idx.insert(g_ids, gs, gv, gd, gm_np, stage2_gpu_device=str(device))
    for k in (30, 50):
        res_cpu = idx.search_one(gs[7], gv[7], gd[7], gm_np[7], top_k=k, use_gpu_stage2=False)
        res_gpu = idx.search_one(gs[7], gv[7], gd[7], gm_np[7], top_k=k, use_gpu_stage2=True)
        print(f"[5] HNSW K={k}: CPU top1={res_cpu['top1_id']} ({res_cpu['stage1_ms']:.2f}+{res_cpu['stage2_ms']:.2f}ms) | GPU top1={res_gpu['top1_id']} ({res_gpu['stage1_ms']:.2f}+{res_gpu['stage2_ms']:.2f}ms)")
        assert res_cpu["top1_id"] == g_ids[7] and res_gpu["top1_id"] == g_ids[7]

    print("=== ALL VOLDEC-V4 SMOKE TESTS PASSED! ===")


if __name__ == "__main__":
    main()
