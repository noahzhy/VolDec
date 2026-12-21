"""Train a native 384x384 BK-SDM ConditionalDiffusion adapter teacher from scratch.

Why a standalone script instead of third_party/train-product-diffusion/scripts/product.py:
  - third_party/.../pairs.py:block() hardcodes cv2.resize(..., (192, 192)), which would
    silently downsample 384x384 pairs back to 192x192.
  - VolDec Dual-Decoder & D-JEPA NEVER decode to RGB (zero PrintDecoder calibration needed).
  - Supports delayed Cosine decay (linear warmup -> constant plateau -> Cosine decay),
    dev-plateau early stopping (only after min_epochs), and seamless --resume.
"""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "3")

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

DIFF_SCRIPTS = str(Path(__file__).resolve().parents[1] / "third_party" / "train-product-diffusion" / "scripts")
if DIFF_SCRIPTS not in sys.path:
    sys.path.insert(0, DIFF_SCRIPTS)

from pairs import check, load  # noqa: E402
from prepare_weights import sha  # noqa: E402
from product import bases  # noqa: E402
from product_model import ConditionalDiffusion, Encoder, objective  # noqa: E402


class PairDataset(Dataset):
    """Native-resolution (e.g. 384x384) aligned (src, target, mask) dataset."""

    def __init__(self, rows: list[dict], indices: np.ndarray, size: int = 384):
        self.rows = rows
        self.indices = indices
        self.size = int(size)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, pos: int):
        row = self.rows[int(self.indices[pos])]
        src = load(row["src"])
        tgt = load(row["target"])
        mask = load(row["mask"], True)
        if src.shape[:2] != (self.size, self.size):
            src = cv2.resize(src, (self.size, self.size), interpolation=cv2.INTER_AREA)
        if tgt.shape[:2] != (self.size, self.size):
            tgt = cv2.resize(tgt, (self.size, self.size), interpolation=cv2.INTER_AREA)
        if mask.shape[:2] != (self.size, self.size):
            mask = cv2.resize(mask, (self.size, self.size), interpolation=cv2.INTER_AREA)
        mask = np.where(mask >= 128, mask, 0).astype(np.uint8)
        if not mask.any():
            raise ValueError(f"Empty mask after resize: {row['mask']}")
        tgt = tgt.copy()
        tgt[mask == 0] = src[mask == 0]
        # BGR -> RGB, [0, 255] -> float tensor (C, H, W)
        x = torch.from_numpy(src[:, :, ::-1].copy()).permute(2, 0, 1).float() / 127.5 - 1.0
        y = torch.from_numpy(tgt[:, :, ::-1].copy()).permute(2, 0, 1).float() / 127.5 - 1.0
        m = torch.from_numpy(mask).unsqueeze(0).float() / 255.0
        return x, y, m


def make_delayed_cosine_fn(total_steps: int, warmup_steps: int, const_frac: float, min_ratio: float):
    const_end = int(round(total_steps * const_frac))
    warmup_steps = max(0, min(warmup_steps, const_end))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return 0.1 + 0.9 * (step / float(warmup_steps))
        if step < const_end:
            return 1.0
        if total_steps <= const_end:
            return min_ratio
        prog = min(1.0, max(0.0, (step - const_end) / float(total_steps - const_end)))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    return lr_lambda


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--holdout", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps", type=int, default=200, help="Optimizer steps per epoch")
    ap.add_argument("--batch", type=int, default=16, help="Micro-batch size")
    ap.add_argument("--grad-accum", type=int, default=1, help="Micro-batches per optimizer step")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--eta-min", type=float, default=1e-5)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--const-frac", type=float, default=0.60, help="Fraction of total steps kept at constant peak LR before Cosine decay")
    ap.add_argument("--min-epochs", type=int, default=30, help="Minimum epochs before early-stop check activates")
    ap.add_argument("--patience", type=int, default=5, help="Consecutive non-improving dev epochs to stop after min_epochs")
    ap.add_argument("--min-delta", type=float, default=1.5e-4, help="Minimum dev drop counted as meaningful improvement")
    ap.add_argument("--max-dev", type=int, default=512)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--resume", type=Path, default=None, help="Optional checkpoint (refiner_384.pt) to resume adapter weights from")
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
    if args.out.exists() and any(args.out.iterdir()) and not args.smoke and args.resume is None:
        raise ValueError(f"Choose an empty output directory: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        args.epochs, args.steps, args.grad_accum, args.min_epochs = 1, 2, 1, 1
        args.warmup_steps = 1
        args.max_dev = min(args.batch, len(data["dev"]))

    config = {
        "diffusion": {
            "rank": args.rank,
            "denoise": [525, 375, 230, 90],
            "train_size": args.size,
        }
    }
    resumed_state = None
    if args.resume is not None:
        resumed_state = torch.load(args.resume, map_location="cpu", weights_only=True)
        config = resumed_state["config"]
        net = ConditionalDiffusion(config, root=args.weights, context=resumed_state["adapter"]["context"]).to(device).eval()
        net.load_adapter(resumed_state["adapter"])
        print(f"[diff384] Resumed adapter weights from {args.resume} (prev_epoch={resumed_state.get('adapter_epoch')}, prev_best={resumed_state.get('best_dev')})", flush=True)
    else:
        net = ConditionalDiffusion(config, root=args.weights).to(device).eval()
    enc = Encoder(args.weights)  # uses current CUDA device set via torch.cuda.set_device

    counts = Counter(r["ProductId"] for r in data["train"])
    probs = np.array([counts[r["ProductId"]] ** (-0.6) for r in data["train"]], dtype=np.float64)
    probs = probs / probs.sum()
    rng = np.random.default_rng(args.seed)

    n_dev = min(args.max_dev, len(data["dev"]))
    dev_ids = np.sort(rng.choice(len(data["dev"]), n_dev, replace=False))
    dev_ds = PairDataset(data["dev"], dev_ids, size=args.size)
    dev_dl = DataLoader(dev_ds, batch_size=args.batch, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    params = [p for p in net.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=args.lr)
    total_steps = max(1, args.epochs * args.steps)
    min_ratio = min(1.0, max(1e-4, args.eta_min / args.lr))
    lr_fn = make_delayed_cosine_fn(total_steps, args.warmup_steps, args.const_frac, min_ratio)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_fn)
    use_bf16 = torch.cuda.is_bf16_supported()

    ckpt_steps = sorted({0, min(args.warmup_steps, total_steps), int(round(total_steps * args.const_frac)), int(round(total_steps * 0.75)), total_steps})
    sched_preview = ", ".join(f"s{s}={args.lr * lr_fn(s):.2e}" for s in ckpt_steps)

    meta = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "config": config,
        "pairs_sha256": sha(args.pairs),
        "n_train_skus": len(counts),
        "n_train_pairs": len(data["train"]),
        "n_dev_pairs": len(data["dev"]),
        "n_dev_eval": int(n_dev),
        "trainable_params": int(n_trainable),
        "total_opt_steps": int(total_steps),
        "schedule_preview": sched_preview,
    }
    (args.out / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[diff384] size={args.size} (latent={args.size//8}x{args.size//8}) rank={args.rank} "
        f"trainable={n_trainable/1e6:.2f}M train_skus={len(counts)} train_pairs={len(data['train'])} "
        f"dev_eval={n_dev} batch={args.batch}x{args.grad_accum} steps={args.steps} epochs={args.epochs} "
        f"min_ep={args.min_epochs} patience={args.patience} min_delta={args.min_delta} "
        f"device={device} bf16={use_bf16}",
        flush=True,
    )
    print(f"[diff384] LR schedule (delayed cosine, const_frac={args.const_frac:.2f}): {sched_preview}", flush=True)

    ckpt_path = args.out / "refiner_384.pt"
    hist_path = args.out / "history.jsonl"
    start_epoch = 1
    global_step = 0
    best_dev = float("inf")
    best_epoch = 0
    no_improve = 0
    plateau_best = float("inf")

    if resumed_state is not None:
        start_epoch = int(resumed_state.get("adapter_epoch", 0)) + 1
        best_dev = float(resumed_state.get("best_dev", float("inf")))
        best_epoch = int(resumed_state.get("adapter_epoch", 0))
        plateau_best = best_dev
    elif hist_path.exists():
        hist_path.unlink()

    t_start = time.time()
    torch.cuda.reset_peak_memory_stats(device)
    checked_shape = False
    converged_reason = None

    for epoch in range(start_epoch, start_epoch + args.epochs):
        t_ep = time.time()
        n_samples = args.steps * args.grad_accum * args.batch
        tr_ids = rng.choice(len(probs), n_samples, p=probs)
        tr_ds = PairDataset(data["train"], tr_ids, size=args.size)
        tr_dl = DataLoader(tr_ds, batch_size=args.batch, shuffle=False, num_workers=args.num_workers, pin_memory=True)

        g_tr = torch.Generator(device=device).manual_seed(args.seed + epoch * 10000)
        tr_losses = []
        opt.zero_grad(set_to_none=True)
        for mb_idx, (x, y, m) in enumerate(tr_dl, 1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            m = m.to(device, non_blocking=True)
            if not checked_shape:
                with torch.no_grad():
                    lat_s = net.ae.encode(x).latents.shape
                print(f"[diff384] verified shapes: input={tuple(x.shape)} latent={tuple(lat_s)} mask={tuple(m.shape)}", flush=True)
                assert lat_s[-2:] == (args.size // 8, args.size // 8), f"Unexpected latent shape {lat_s}"
                checked_shape = True
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss = objective(net, enc, x, y, m, g_tr)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite train loss at epoch={epoch} mb={mb_idx}: {loss.item()}")
            (loss / args.grad_accum).backward()
            tr_losses.extend([loss.detach()] * x.shape[0])
            if mb_idx % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                opt.step()
                sched.step()
                global_step += 1
                opt.zero_grad(set_to_none=True)

        g_dv = torch.Generator(device=device).manual_seed(args.seed)
        dv_losses = []
        with torch.no_grad():
            for x, y, m in dev_dl:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                m = m.to(device, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    loss = objective(net, enc, x, y, m, g_dv)
                if not torch.isfinite(loss):
                    raise ValueError(f"Nonfinite dev loss at epoch={epoch}: {loss.item()}")
                dv_losses.extend([loss.detach()] * x.shape[0])

        tr_mean = float(torch.stack(tr_losses).mean().item())
        dv_mean = float(torch.stack(dv_losses).mean().item())
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        ep_sec = time.time() - t_ep
        lr_now = float(opt.param_groups[0]["lr"])

        if dv_mean < plateau_best - args.min_delta:
            plateau_best = dv_mean
            no_improve = 0
        else:
            no_improve += 1

        delta_best = dv_mean - best_dev if math.isfinite(best_dev) else 0.0
        improved = dv_mean < best_dev
        if improved:
            best_dev = dv_mean
            best_epoch = epoch

        row = {
            "stage": "adapter",
            "epoch": epoch,
            "step": global_step,
            "train": round(tr_mean, 6),
            "dev": round(dv_mean, 6),
            "best_dev": round(best_dev, 6),
            "delta_best": round(delta_best, 6),
            "no_improve": no_improve,
            "lr": round(lr_now, 8),
            "ep_sec": round(ep_sec, 1),
            "elapsed_sec": round(time.time() - t_start, 1),
            "peak_vram_gb": round(peak_gb, 2),
        }
        print(json.dumps(row), flush=True)
        with hist_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

        if improved:
            state = {
                "config": config,
                "pairs_sha256": meta["pairs_sha256"],
                "seed": args.seed,
                "smoke": args.smoke,
                "train_size": args.size,
                "adapter_epoch": epoch,
                "adapter_step": global_step,
                "best_dev": round(best_dev, 6),
                "adapter": net.checkpoint(),
            }
            tmp = ckpt_path.with_suffix(".tmp")
            torch.save(state, tmp)
            tmp.replace(ckpt_path)

        if epoch >= args.min_epochs and no_improve >= args.patience:
            converged_reason = f"dev plateaued for {no_improve} consecutive epochs (min_delta={args.min_delta})"
            print(f"[diff384] CONVERGED: {converged_reason} (best_dev={best_dev:.6f} @ ep {best_epoch})", flush=True)
            break

    print(
        f"[diff384] DONE in {time.time()-t_start:.1f}s | stop_reason={converged_reason or 'max_epochs'} | "
        f"best_dev={best_dev:.6f} @ ep {best_epoch} | saved={ckpt_path} sha={sha(ckpt_path)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
