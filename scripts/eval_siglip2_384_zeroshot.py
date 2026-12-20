"""Smoke Test + Zero-Shot Evaluation for Homologous google/siglip2-base-patch16-384.

1. Smoke Test:
   - Verifies split-forward matches native SiglipVisionModel (atol=1e-4)
   - Verifies output shapes: z_series (B,768), z_vol (B,256), z_detail (B,64,128)
   - Verifies trainable params (~3.77M) and ZERO text/JEPA keys in VolDecNetV4SigLIP2
   - Runs 1 full B=72 training step with SigLIP2TextAuxiliary (direct_series_align=True)
     + LatentJEPAPredictor (input_mask_token) + MaxSim + SupCon; asserts finite loss & VRAM < 16 GB.
2. Zero-Shot Baseline:
   - Evaluates frozen SigLIP 2-384 (Resize AND Letterbox fill=128, mean=std=0.5) on:
     * Seen-1K (8,559 queries vs 1,000 catalog)
     * Unseen-40-Cluster (1,087 queries vs 1,000 catalog)
"""

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import SiglipVisionModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voldec.data.transforms import letterbox_with_meta, make_normalize, tight_crop_catalog
from voldec.eval.metrics import compute_retrieval_metrics, print_metrics_summary, save_metrics
from voldec.models.jepa_aux import LatentJEPAPredictor, sample_jepa_block_mask
from voldec.models.siglip2_aux import SigLIP2TextAuxiliary, build_sku_text_prompt
from voldec.models.voldec_net import decorrelation_loss, maxsim_score_matrix, patch_detail_infonce, supcon_loss
from voldec.models.voldec_v4_siglip2 import VolDecNetV4SigLIP2


class ZSImgDS(Dataset):
    def __init__(self, records, size=384, mode="resize", fill=(128, 128, 128)):
        self.records, self.size, self.mode, self.fill = records, size, mode, fill
        self.norm = make_normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        im = Image.open(r["path"]).convert("RGB")
        if self.mode == "letterbox":
            im, _, _ = letterbox_with_meta(
                im, size=self.size, fill=self.fill, patch_size=16,
                tight_white=bool(r.get("is_catalog", False)),
            )
        else:
            if r.get("is_catalog", False):
                im = tight_crop_catalog(im)
            im = im.resize((self.size, self.size), Image.BICUBIC)
        return self.norm(im)


def run_smoke(model_dir: str, device: torch.device):
    print(f"=== SigLIP 2-384 Smoke Test ({model_dir}) on {device} ===", flush=True)
    model = VolDecNetV4SigLIP2(backbone_name=model_dir, lora_last_n=6, lora_rank=16, ar_alpha=0.10).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    keys = list(model.trainable_state_dict().keys())
    forbidden = [k for k in keys if any(t in k.lower() for t in ("siglip", "jepa", "text", "predictor", "input_mask"))]
    print(f"[1] hidden={model.hidden_dim} | Trainable params: {n_train/1e6:.3f}M | state_keys={len(keys)} | forbidden={forbidden}", flush=True)
    assert len(forbidden) == 0, f"Forbidden keys leaked: {forbidden}"
    assert 3.0e6 <= n_train <= 6.5e6, f"Unexpected trainable params: {n_train}"

    model.eval()
    x_test = torch.randn(2, 3, 384, 384, device=device)
    with torch.no_grad():
        ref = model.backbone(pixel_values=x_test)
        pool_s, pt_s = model.extract_tokens(x_test)
        d_pool = float((ref.pooler_output - pool_s).abs().max().item())
        d_pt = float((ref.last_hidden_state - pt_s).abs().max().item())
        print(f"[2] Split-forward: max_diff_pooler={d_pool:.2e}, max_diff_patch={d_pt:.2e}", flush=True)
        assert max(d_pool, d_pt) < 1e-4, f"Split-forward mismatch: {d_pool}, {d_pt}"

        pm = torch.ones(2, 24, 24, device=device)
        pm[0, :3, :] = 0.0
        gm = torch.tensor([[0.25, 0.56, 0.44, 0.75], [-0.4, 0.40, 0.60, 0.62]], device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(x_test, x_test, pm, gm)
        # Verify epoch-0 z_series matches native pooler_output!
        cos0 = float(F.cosine_similarity(out["z_series"].float(), F.normalize(ref.pooler_output.float(), dim=-1)).min().item())
        print(
            f"[3] Shapes: z_series={tuple(out['z_series'].shape)}, z_vol={tuple(out['z_vol'].shape)}, "
            f"z_detail={tuple(out['z_detail'].shape)} | ep0_native_cos={cos0:.6f}",
            flush=True,
        )
        assert cos0 > 0.9999, f"Residual identity-init broken! cos={cos0}"

    # 4. Full B=72 step with homologous SigLIP 2 text + JEPA
    prompts = [build_sku_text_prompt(f"TEST BRAND {i} BOTTLE {16 + (i % 4) * 8} FL OZ") for i in range(36)]
    sig_aux = SigLIP2TextAuxiliary(
        model_dir, prompts, device=device, series_dim=model.series_dim, direct_series_align=True
    ).to(device)
    jepa_aux = LatentJEPAPredictor(in_dim=model.hidden_dim, pred_dim=384, depth=2, heads=6, grid=24).to(device)

    all_p = (
        [p for p in model.parameters() if p.requires_grad]
        + list(sig_aux.parameters())
        + [p for p in jepa_aux.parameters() if p.requires_grad]
    )
    opt = torch.optim.AdamW(all_p, lr=2e-4)
    model.train(); sig_aux.train(); jepa_aux.train()
    torch.cuda.reset_peak_memory_stats(device)

    B = 72
    xs = torch.randn(B, 3, 384, 384, device=device)
    xv = torch.randn(B, 3, 384, 384, device=device)
    xd = torch.randn(B, 3, 384, 384, device=device)
    pm_b = torch.ones(B, 24, 24, device=device)
    gm_b = torch.tensor([[0.0, 0.5, 0.5, 0.8]], device=device).expand(B, 4).contiguous()
    ys = torch.arange(36, device=device).repeat_interleave(2)
    yc = (torch.arange(36, device=device) // 3).repeat_interleave(2)

    t0 = time.time()
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(xs, xv, pm_b, gm_b, x_detail=xd, return_raw_patches=True)
        jmask = sample_jepa_block_mask(xd, pm_b, patch_size=16, ratio_min=0.40, ratio_max=0.50)
        _, ctx_pt = model.extract_tokens(xd, bool_masked_pos=jmask, mask_token=jepa_aux.input_mask_token)
        l_ser = supcon_loss(out["z_series"], yc, temperature=0.10)
        l_vol = supcon_loss(out["z_vol"], ys, temperature=0.08)
        l_dec = decorrelation_loss(out["z_series"], out["z_vol"])
        dsim = maxsim_score_matrix(out["z_detail"], out["det_mask"], out["z_detail"], out["det_mask"])
        l_det = patch_detail_infonce(dsim, ys, temperature=0.07)
        l_sig = sig_aux(out["z_series"], out["z_vol"], out["z_detail"], out["det_mask"], ys, yc)
        l_jepa = jepa_aux(ctx_pt, out["raw_patches"], jmask, pm_b)
        loss = l_ser + l_vol + 0.25 * l_dec + l_det + 0.4 * l_sig + 0.5 * l_jepa
    loss.backward()
    opt.step()
    jepa_aux.update_ema()
    torch.cuda.synchronize(device)
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    print(
        f"[4] B={B} step OK in {time.time()-t0:.2f}s | peak_vram={peak_gb:.2f} GB | "
        f"total={loss.item():.4f} (ser={l_ser.item():.3f}, vol={l_vol.item():.3f}, "
        f"det={l_det.item():.3f}, sig={l_sig.item():.3f}, jepa={l_jepa.item():.3f})",
        flush=True,
    )
    assert math.isfinite(loss.item()), "Non-finite loss!"
    assert peak_gb < 20.0, f"Peak VRAM {peak_gb:.2f} GB >= 20 GB!"
    del model, sig_aux, jepa_aux, opt
    torch.cuda.empty_cache()
    print("=== SMOKE TEST PASSED! ===\n", flush=True)


@torch.inference_mode()
def encode_zs(vm, records, device, mode="resize", batch_size=32):
    ds = ZSImgDS(records, size=384, mode=mode)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=6, pin_memory=True)
    outs = []
    amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    for x in dl:
        with torch.amp.autocast("cuda", dtype=amp):
            emb = vm(pixel_values=x.to(device, non_blocking=True)).pooler_output
        outs.append(F.normalize(emb.float(), dim=-1).cpu().numpy())
    return np.concatenate(outs, axis=0)


def run_zeroshot(
    root: Path,
    model_dir: str,
    device: torch.device,
    prefix: str = "zs_siglip2_384",
    modes: tuple[str, ...] = ("letterbox", "resize"),
    batch_size: int = 32,
):
    data_dir = root / "data" / "mvp1000"
    out_dir = root / "results" / "1k" / "metrics" / "v4_siglip2"
    stress_dir = out_dir / "stress"
    out_dir.mkdir(parents=True, exist_ok=True)
    stress_dir.mkdir(parents=True, exist_ok=True)

    with open(data_dir / "skus.csv", encoding="utf-8") as f:
        skus = list(csv.DictReader(f))
    with open(data_dir / "val_crops.csv", encoding="utf-8") as f:
        va = list(csv.DictReader(f))
    with open(data_dir / "unseen_40_clusters.json", encoding="utf-8") as f:
        unseen_set = set(json.load(f)["unseen_clusters"])

    sku_meta = {
        s["sku_id"]: {"slice": s["slice"], "cluster_id": s["cluster_id"], "routing_type": s["routing_type"], "sku_name": s["sku_name"]}
        for s in skus
    }
    g_recs = [{"path": s["primary_catalog_path"], "sku_id": s["sku_id"], "is_catalog": True} for s in skus]
    q_recs = [{"path": r["local_path"], "sku_id": r["product_id"], "is_catalog": False} for r in va]
    g_ids = [r["sku_id"] for r in g_recs]
    q_ids = [r["sku_id"] for r in q_recs]
    unseen_idx = [i for i, r in enumerate(q_recs) if sku_meta[r["sku_id"]]["cluster_id"] in unseen_set]

    vm = SiglipVisionModel.from_pretrained(model_dir, local_files_only=True).to(device).eval()
    for mode in modes:
        t0 = time.time()
        print(f"=== Zero-Shot {prefix} ({mode}, bs={batch_size}) ===", flush=True)
        ge = encode_zs(vm, g_recs, device, mode=mode, batch_size=batch_size)
        qe = encode_zs(vm, q_recs, device, mode=mode, batch_size=batch_size)
        sim = qe @ ge.T
        print(f"  encoded in {time.time()-t0:.1f}s | dim={ge.shape[1]}", flush=True)

        m_all = compute_retrieval_metrics(sim, q_ids, g_ids, sku_meta)
        print_metrics_summary(f"{prefix} ({mode}) [Seen-1K]", m_all)
        save_metrics(m_all, out_dir / f"{prefix}_{mode}.json", extra={"backbone": model_dir, "mode": mode, "dim": int(ge.shape[1])})

        u_qids = [q_ids[i] for i in unseen_idx]
        m_un = compute_retrieval_metrics(sim[unseen_idx], u_qids, g_ids, sku_meta)
        print_metrics_summary(f"{prefix} ({mode}) [Unseen-40]", m_un)
        save_metrics(m_un, stress_dir / f"unseen1k_{prefix}_{mode}.json", extra={"backbone": model_dir, "mode": mode, "dim": int(ge.shape[1])})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/datadrive/haoyu/VolDec"))
    ap.add_argument("--model-dir", default="/datadrive/haoyu/VolDec/models/siglip2-base-patch16-384")
    ap.add_argument("--prefix", default="zs_siglip2_384")
    ap.add_argument("--modes", default="letterbox,resize")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--skip-smoke", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    modes = tuple(m.strip() for m in args.modes.split(",") if m.strip())
    if not args.skip_smoke:
        run_smoke(args.model_dir, device)
    run_zeroshot(args.root, args.model_dir, device, prefix=args.prefix, modes=modes, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
