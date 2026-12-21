"""Calibrate a native 384x384 PrintDecoder on top of the frozen converged 40-epoch refiner_384.pt.

Strictly preserves ZERO Unseen-40 & ZERO val-scene leakage by training on
results/1k/diffusion_full1k_384/pairs/pairs.csv (880 seen SKUs).
NEVER modifies refiner_384.pt; saves combined checkpoint to refiner_384_with_decoder.pt.
"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "3")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
DIFF_SCRIPTS = str(ROOT / "third_party" / "train-product-diffusion" / "scripts")
if DIFF_SCRIPTS not in sys.path:
    sys.path.insert(0, DIFF_SCRIPTS)
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from pairs import check  # noqa: E402
from prepare_weights import sha  # noqa: E402
from product import bases  # noqa: E402
from product_model import ConditionalDiffusion, Encoder, PrintDecoder  # noqa: E402
from train_diffusion_384 import PairDataset  # noqa: E402


def calibrate_384(net, decoder, enc, x, y, mask, g, seeds, use_bf16: bool):
    def feature(im):
        return F.normalize(
            enc.features(
                F.interpolate(
                    (im + 1.0) * 0.5, (224, 224), mode="bilinear", align_corners=False
                )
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
    return (
        1.0
        - (z * goal).sum(1).mean()
        + 1.8 * (goal - z).mean(0).square().sum()
        + 0.55 * pixel
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--adapter-ckpt", type=Path, required=True)
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--holdout", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--steps", type=int, default=96)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1.8e-3)
    ap.add_argument("--eta-min", type=float, default=3e-4)
    ap.add_argument("--max-dev", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    data = check(args.pairs, args.holdout)
    bases(args.weights, True)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        args.epochs, args.steps, args.max_dev = 1, 2, min(args.batch, len(data["dev"]))

    state = torch.load(args.adapter_ckpt, map_location="cpu", weights_only=True)
    net = ConditionalDiffusion(
        state["config"], root=args.weights, context=state["adapter"]["context"]
    ).to(device).eval()
    net.load_adapter(state["adapter"])
    net.requires_grad_(False)
    enc = Encoder(args.weights)  # uses current CUDA device set above
    dec = PrintDecoder().to(device)

    counts = Counter(r["ProductId"] for r in data["train"])
    probs = np.array([counts[r["ProductId"]] ** (-0.6) for r in data["train"]], dtype=np.float64)
    probs = probs / probs.sum()
    rng = np.random.default_rng(args.seed)

    n_dev = min(args.max_dev, len(data["dev"]))
    dev_ids = np.sort(rng.choice(len(data["dev"]), n_dev, replace=False))
    dev_ds = PairDataset(data["dev"], dev_ids, size=args.size)
    dev_dl = DataLoader(dev_ds, batch_size=args.batch, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    params = [p for p in dec.parameters() if p.requires_grad]
    n_dec = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.epochs * args.steps), eta_min=args.eta_min
    )
    use_bf16 = torch.cuda.is_bf16_supported()

    print(
        f"[dec384] size={args.size} adapter_ep={state.get('adapter_epoch')} "
        f"adapter_best_dev={state.get('best_dev')} dec_params={n_dec/1e3:.1f}K "
        f"train_skus={len(counts)} train_pairs={len(data['train'])} dev_eval={n_dev} "
        f"batch={args.batch} steps={args.steps} epochs={args.epochs} device={device} bf16={use_bf16}",
        flush=True,
    )

    out_ckpt = args.out / "refiner_384_with_decoder.pt"
    hist_path = args.out / "history_decoder.jsonl"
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
        tr_ds = PairDataset(data["train"], tr_ids, size=args.size)
        tr_dl = DataLoader(tr_ds, batch_size=args.batch, shuffle=False, num_workers=args.num_workers, pin_memory=True)

        seed_ep = args.seed + epoch * 10000
        g_tr = torch.Generator(device=device).manual_seed(seed_ep)
        tr_losses = []
        for step_i, (x, y, m) in enumerate(tr_dl):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            m = m.to(device, non_blocking=True)
            if not checked_shape:
                print(f"[dec384] verified shapes: x={tuple(x.shape)} y={tuple(y.shape)} mask={tuple(m.shape)}", flush=True)
                assert x.shape[-2:] == (args.size, args.size)
                checked_shape = True
            seeds = list(range(seed_ep + step_i * args.batch, seed_ep + step_i * args.batch + len(x)))
            loss = calibrate_384(net, dec, enc, x, y, m, g_tr, seeds, use_bf16)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite train loss at epoch={epoch} step={step_i}: {loss.item()}")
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
                    raise ValueError(f"Nonfinite dev loss at epoch={epoch}: {loss.item()}")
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
        f"[dec384] DONE in {time.time()-t_start:.1f}s | best_dev={best_dev:.6f} @ ep {best_ep} | "
        f"saved={out_ckpt} sha={sha(out_ckpt)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
