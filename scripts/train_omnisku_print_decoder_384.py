"""Stage D2: Calibrate native 384x384 PrintDecoder on top of frozen OmniSKU-120K refiner_384.pt.

Uses the exact same zero-leakage cluster- & scene-disjoint train/dev split as Stage D1.
NEVER modifies refiner_384.pt; saves combined checkpoint atomically to refiner_384_with_decoder.pt.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
DIFF_SCRIPTS = str(ROOT / "third_party" / "train-product-diffusion" / "scripts")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if DIFF_SCRIPTS not in sys.path:
    sys.path.insert(0, DIFF_SCRIPTS)

from prepare_weights import sha  # noqa: E402
from product import bases  # noqa: E402
from product_model import ConditionalDiffusion, Encoder, PrintDecoder  # noqa: E402
from voldec.diffusion.omnisku_diff_data import (  # noqa: E402
    OmniSKUDiffusionPairDataset,
    compute_sku_sampling_probs,
    load_registered_diffusion_splits,
)


def pick_best_gpu() -> torch.device:
    n = torch.cuda.device_count()
    best_i, best_free = 0, -1
    for i in range(n):
        free_b, _ = torch.cuda.mem_get_info(i)
        if free_b > best_free:
            best_free = free_b
            best_i = i
    return torch.device(f"cuda:{best_i}")


def calibrate_384(net, decoder, enc, x, y, mask, g, seeds, use_bf16: bool):
    def feature(im):
        return F.normalize(
            enc.features(
                F.interpolate((im + 1.0) * 0.5, (224, 224), mode="bilinear", align_corners=False)
            ).float()
        )

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        change = net.sample(x, seeds, detail=True).clone()
        goal = feature(y)
    pred = (x + decoder(x, change.float()) * mask).clamp(-1.0, 1.0)
    size = int(torch.randint(192, 385, (1,), device=x.device, generator=g))
    photo = F.interpolate(pred, (size, size), mode="bilinear", align_corners=False)
    photo = photo + 0.019 * torch.randn(photo.shape, device=x.device, generator=g)
    z = feature(photo.clamp(-1.0, 1.0))
    pixel = ((pred - y).abs() * mask).mean() / mask.mean().clamp_min(0.1)
    return 1.0 - (z * goal).sum(1).mean() + 1.8 * (goal - z).mean(0).square().sum() + 0.55 * pixel


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path("/datadrive/haoyu/VolDec/data/omnisku120k"))
    ap.add_argument("--reg-jsonl", type=Path, default=Path("/datadrive/haoyu/VolDec/data/omnisku120k/diffusion_registered_pairs.jsonl"))
    ap.add_argument("--weights", type=Path, default=Path("/datadrive/haoyu/VolDec/third_party/train-product-diffusion/assets/weights"))
    ap.add_argument("--adapter-ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("/datadrive/haoyu/VolDec/results/omnisku120k/diffusion/fit"))
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1.8e-3)
    ap.add_argument("--eta-min", type=float, default=3e-4)
    ap.add_argument("--max-dev", type=int, default=512)
    ap.add_argument("--dev-skus", type=int, default=1000)
    ap.add_argument("--cat-cache-max", type=int, default=512)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = pick_best_gpu() if args.device == "auto" else torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    bundle = load_registered_diffusion_splits(args.data_dir, args.reg_jsonl)
    bases(args.weights, True)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        args.epochs, args.steps, args.max_dev = 1, 2, min(args.batch, len(bundle["dev"]))

    state = torch.load(args.adapter_ckpt, map_location="cpu", weights_only=True)
    net = ConditionalDiffusion(
        state["config"], root=args.weights, context=state["adapter"]["context"]
    ).to(device).eval()
    net.load_adapter(state["adapter"])
    net.requires_grad_(False)
    enc = Encoder(args.weights)  # uses current CUDA device
    dec = PrintDecoder().to(device)

    train_recs = bundle["train"]
    dev_recs = bundle["dev"]
    cat_map = bundle["cat_map"]
    audit = bundle["audit"]

    probs = compute_sku_sampling_probs(train_recs, power=-0.6)
    rng = np.random.default_rng(args.seed)
    n_dev = min(args.max_dev, len(dev_recs))
    dev_ids = np.sort(rng.choice(len(dev_recs), n_dev, replace=False))
    dev_ds = OmniSKUDiffusionPairDataset(
        args.data_dir, dev_recs, cat_map, dev_ids, size=args.size, training=False, cat_cache_max=args.cat_cache_max
    )
    dev_dl = DataLoader(
        dev_ds, batch_size=args.batch, shuffle=False, num_workers=max(1, args.num_workers // 2), pin_memory=True, persistent_workers=True
    )

    params = [p for p in dec.parameters() if p.requires_grad]
    n_dec = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.epochs * args.steps), eta_min=args.eta_min
    )
    use_bf16 = torch.cuda.is_bf16_supported()

    print(
        f"[omnisku-dec384] size={args.size} adapter_ep={state.get('adapter_epoch')} "
        f"adapter_best_dev={state.get('best_dev')} dec_params={n_dec/1e3:.1f}K "
        f"train={audit['n_train_skus']} SKUs/{audit['n_train_pairs']} pairs "
        f"dev_eval={n_dev} batch={args.batch} steps={args.steps} epochs={args.epochs} "
        f"device={device} bf16={use_bf16}",
        flush=True,
    )

    out_ckpt = args.out / "refiner_384_with_decoder.pt"
    hist_path = args.out / ("history_decoder_smoke.jsonl" if args.smoke else "history_decoder.jsonl")
    if not args.smoke and hist_path.exists():
        hist_path.unlink()

    best_dev = float("inf")
    best_ep = 0
    t_start = time.time()
    torch.cuda.reset_peak_memory_stats(device)
    checked_shape = False

    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()
        dec.train()
        tr_ids = rng.choice(len(probs), args.steps * args.batch, p=probs)
        tr_ds = OmniSKUDiffusionPairDataset(
            args.data_dir, train_recs, cat_map, tr_ids, size=args.size, training=True, cat_cache_max=args.cat_cache_max
        )
        tr_dl = DataLoader(
            tr_ds, batch_size=args.batch, shuffle=False, num_workers=args.num_workers, pin_memory=True
        )

        seed_ep = args.seed + epoch * 10000
        g_tr = torch.Generator(device=device).manual_seed(seed_ep)
        tr_losses = []
        for step_i, (x, y, m) in enumerate(tr_dl):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            m = m.to(device, non_blocking=True)
            if not checked_shape:
                print(
                    f"[omnisku-dec384] verified shapes: x={tuple(x.shape)} y={tuple(y.shape)} mask={tuple(m.shape)}",
                    flush=True,
                )
                assert x.shape[-2:] == (args.size, args.size)
                checked_shape = True
            seeds = list(range(seed_ep + step_i * args.batch, seed_ep + step_i * args.batch + len(x)))
            loss = calibrate_384(net, dec, enc, x, y, m, g_tr, seeds, use_bf16)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite train loss at ep={epoch} step={step_i}: {loss.item()}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            sched.step()
            tr_losses.extend([loss.detach()] * len(x))

        dec.eval()
        g_dv = torch.Generator(device=device).manual_seed(args.seed)
        dv_losses = []
        with torch.no_grad():
            for step_i, (x, y, m) in enumerate(dev_dl):
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                m = m.to(device, non_blocking=True)
                seeds = list(range(args.seed + step_i * args.batch, args.seed + step_i * args.batch + len(x)))
                loss = calibrate_384(net, dec, enc, x, y, m, g_dv, seeds, use_bf16)
                if not torch.isfinite(loss):
                    raise ValueError(f"Nonfinite dev loss at ep={epoch}: {loss.item()}")
                dv_losses.extend([loss.detach()] * len(x))

        tr_mean = float(torch.stack(tr_losses).mean().item())
        dv_mean = float(torch.stack(dv_losses).mean().item())
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        ep_sec = time.time() - t_ep
        lr_now = float(opt.param_groups[0]["lr"])
        improved = dv_mean < best_dev
        if improved:
            best_dev = dv_mean
            best_ep = epoch
            merged = dict(state)
            merged["decoder_epoch"] = epoch
            merged["best_decoder_dev"] = round(best_dev, 6)
            merged["decoder_size"] = args.size
            merged["decoder"] = {k: v.detach().cpu() for k, v in dec.state_dict().items()}
            tmp = out_ckpt.with_suffix(".tmp")
            torch.save(merged, tmp)
            tmp.replace(out_ckpt)

        row = {
            "stage": "decoder",
            "epoch": epoch,
            "train": round(tr_mean, 6),
            "dev": round(dv_mean, 6),
            "best_dev": round(best_dev, 6),
            "lr": round(lr_now, 8),
            "ep_sec": round(ep_sec, 1),
            "elapsed_sec": round(time.time() - t_start, 1),
            "peak_vram_gb": round(peak_gb, 2),
        }
        print(json.dumps(row), flush=True)
        if not args.smoke:
            with hist_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

    print(
        f"[omnisku-dec384] DONE in {time.time()-t_start:.1f}s | best_dev={best_dev:.6f} @ ep {best_ep} | "
        f"saved={out_ckpt} sha={sha(out_ckpt)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
