"""Stage D1: Native 384x384 BK-SDM ConditionalDiffusion LoRA Adapter Trainer (DDP / Single-GPU).

Trains directly on OmniSKU-120K `train_full` `has_both` SKUs with:
  - Zero test-set / val_seen scene leakage (cluster-disjoint & scene-disjoint train/dev splits).
  - On-the-fly 384x384 RGB pair alignment from TarShardReader (0 GB pair cache on disk).
  - Seamless 2x L20 DDP training with BF16 AMP and delayed Cosine LR decay.
  - Exact checkpoint schema compatibility with train_diffusion_384.py / train_print_decoder_384.py.
"""

from __future__ import annotations

import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
DIFF_SCRIPTS = str(ROOT / "third_party" / "train-product-diffusion" / "scripts")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if DIFF_SCRIPTS not in sys.path:
    sys.path.insert(0, DIFF_SCRIPTS)

from prepare_weights import sha  # noqa: E402
from product import bases  # noqa: E402
from product_model import ConditionalDiffusion, Encoder  # noqa: E402
from voldec.diffusion.omnisku_diff_data import (  # noqa: E402
    OmniSKUDiffusionPairDataset,
    compute_sku_sampling_probs,
    load_registered_diffusion_splits,
)


class DDPEpsilonWrapper(nn.Module):
    """Thin module wrapper exposing net.epsilon() through forward() for clean DDP sync."""

    def __init__(self, net: ConditionalDiffusion):
        super().__init__()
        self.net = net

    def forward(self, noisy, t, ref, edge, prompts):
        return self.net.epsilon(noisy, t, ref, edge, prompts)


def ddp_objective(eps_fn, raw_net: ConditionalDiffusion, encoder: Encoder, src, target, mask, g):
    """Exact training objective from third_party/train-product-diffusion/scripts/product_model.py."""
    with torch.no_grad():
        ref = raw_net.ae.encode(src).latents
        clean = raw_net.ae.encode(target).latents
        edge = F.avg_pool2d(raw_net.edges(src), 8)
        importance = F.avg_pool2d(mask, 8)
        t = torch.randint(80, 550, (len(src),), device=src.device, generator=g)
        a = raw_net.alpha[t, None, None, None]
        noise = torch.randn(clean.shape, generator=g, device=src.device)
        noisy = a.sqrt() * clean + (1 - a).sqrt() * noise
        prompts = torch.randint(len(raw_net.context), (len(src),), device=src.device, generator=g)

    eps = eps_fn(noisy, t, ref, edge, prompts)
    x0 = (noisy - (1 - a).sqrt() * eps) / a.sqrt()
    diffusion = ((eps - noise).square() * importance).mean() / importance.mean().clamp_min(0.1)
    structure = ((x0 - ref).abs() * edge * importance).mean()

    def embedding(im):
        x = F.interpolate(im, size=(224, 224), mode="bilinear", align_corners=False)
        return F.normalize(encoder.features((x + 1.0) * 0.5).float())

    with torch.no_grad():
        before = raw_net.ae.decode(ref).sample.float()
        goal = embedding(target)
    change = raw_net.ae.decode(x0).sample.float() - before
    delta = F.avg_pool2d(change, 7, 1, 3, count_include_pad=False)
    photo = src + (delta + 0.32 * (change - delta)) * mask
    perceptual = 1.0 - (goal * embedding(photo.clamp(-1.0, 1.0))).sum(1).mean()
    return diffusion + 0.16 * structure + 0.48 * perceptual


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
    ap.add_argument("--data-dir", type=Path, default=Path("/datadrive/haoyu/VolDec/data/omnisku120k"))
    ap.add_argument("--reg-jsonl", type=Path, default=Path("/datadrive/haoyu/VolDec/data/omnisku120k/diffusion_registered_pairs.jsonl"))
    ap.add_argument("--weights", type=Path, default=Path("/datadrive/haoyu/VolDec/third_party/train-product-diffusion/assets/weights"))
    ap.add_argument("--out", type=Path, default=Path("/datadrive/haoyu/VolDec/results/omnisku120k/diffusion/fit"))
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--steps", type=int, default=400, help="Optimizer steps per epoch")
    ap.add_argument("--batch", type=int, default=16, help="Micro-batch size per GPU")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--eta-min", type=float, default=1e-5)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--const-frac", type=float, default=0.55)
    ap.add_argument("--min-epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--min-delta", type=float, default=1.5e-4)
    ap.add_argument("--max-dev", type=int, default=1024)
    ap.add_argument("--dev-skus", type=int, default=1000)
    ap.add_argument("--cat-cache-max", type=int, default=512)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for train_omnisku_diffusion_384.py")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    is_main = rank == 0

    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)  # MUST precede DDP init and Encoder() which calls .cuda()
    if world_size > 1:
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))

    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    audit_path = (args.out / "split_audit.json") if is_main else None
    bundle = load_registered_diffusion_splits(
        args.data_dir, args.reg_jsonl, audit_out=audit_path
    )
    bases(args.weights, True)

    if is_main:
        args.out.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    if args.smoke:
        args.epochs, args.steps, args.grad_accum, args.min_epochs = 1, 2, 1, 1
        args.warmup_steps = 1
        args.max_dev = min(args.batch * world_size, len(bundle["dev"]))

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
        raw_net = ConditionalDiffusion(
            config, root=args.weights, context=resumed_state["adapter"]["context"]
        ).to(device).eval()
        raw_net.load_adapter(resumed_state["adapter"])
        if is_main:
            print(
                f"[omnisku-diff384] Resumed from {args.resume} "
                f"(prev_epoch={resumed_state.get('adapter_epoch')}, prev_best={resumed_state.get('best_dev')})",
                flush=True,
            )
    else:
        raw_net = ConditionalDiffusion(config, root=args.weights).to(device).eval()

    enc = Encoder(args.weights)  # uses current CUDA device set above

    params = [p for p in raw_net.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in params)

    wrapper = DDPEpsilonWrapper(raw_net)
    if world_size > 1:
        eps_model = DDP(wrapper, device_ids=[local_rank], find_unused_parameters=False)
    else:
        eps_model = wrapper

    train_recs = bundle["train"]
    dev_recs = bundle["dev"]
    cat_map = bundle["cat_map"]
    audit = bundle["audit"]

    probs = compute_sku_sampling_probs(train_recs, power=-0.6)
    rng_dev = np.random.default_rng(args.seed)
    n_dev_total = min(args.max_dev, len(dev_recs))
    dev_ids_all = np.sort(rng_dev.choice(len(dev_recs), n_dev_total, replace=False))
    dev_ids_rank = dev_ids_all[rank::world_size]
    dev_ds = OmniSKUDiffusionPairDataset(
        args.data_dir, dev_recs, cat_map, dev_ids_rank, size=args.size, training=False, cat_cache_max=args.cat_cache_max
    )
    dev_dl = DataLoader(
        dev_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=max(1, args.num_workers // 2),
        pin_memory=True,
        persistent_workers=True,
    )

    opt = torch.optim.AdamW(params, lr=args.lr)
    total_steps = max(1, args.epochs * args.steps)
    min_ratio = min(1.0, max(1e-4, args.eta_min / args.lr))
    lr_fn = make_delayed_cosine_fn(total_steps, args.warmup_steps, args.const_frac, min_ratio)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_fn)
    use_bf16 = torch.cuda.is_bf16_supported()

    ckpt_steps = sorted(
        {
            0,
            min(args.warmup_steps, total_steps),
            int(round(total_steps * args.const_frac)),
            int(round(total_steps * 0.75)),
            total_steps,
        }
    )
    sched_preview = ", ".join(f"s{s}={args.lr * lr_fn(s):.2e}" for s in ckpt_steps)

    ckpt_path = args.out / "refiner_384.pt"
    hist_path = args.out / ("history_smoke.jsonl" if args.smoke else "history.jsonl")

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
    elif is_main and hist_path.exists():
        hist_path.unlink()

    if is_main:
        meta = {
            **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "world_size": world_size,
            "global_batch": args.batch * args.grad_accum * world_size,
            "pairs_per_epoch": args.steps * args.grad_accum * args.batch * world_size,
            "config": config,
            "split_sha256": audit["split_sha256"],
            "n_train_skus": audit["n_train_skus"],
            "n_train_pairs": audit["n_train_pairs"],
            "n_dev_skus": audit["n_dev_skus"],
            "n_dev_pairs": audit["n_dev_pairs"],
            "n_dev_eval": int(n_dev_total),
            "trainable_params": int(n_trainable),
            "total_opt_steps": int(total_steps),
            "schedule_preview": sched_preview,
        }
        (args.out / ("run_smoke.json" if args.smoke else "run.json")).write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        print(
            f"[omnisku-diff384] world={world_size} size={args.size} (latent={args.size//8}x{args.size//8}) "
            f"rank={config['diffusion']['rank']} trainable={n_trainable/1e6:.2f}M "
            f"train={audit['n_train_skus']} SKUs/{audit['n_train_pairs']} pairs "
            f"dev_eval={n_dev_total}/{audit['n_dev_pairs']} "
            f"batch={args.batch}x{args.grad_accum}x{world_size}={args.batch*args.grad_accum*world_size} "
            f"steps={args.steps} epochs={args.epochs} bf16={use_bf16} lr={args.lr:.2e}",
            flush=True,
        )
        print(f"[omnisku-diff384] LR schedule: {sched_preview}", flush=True)

    t_start = time.time()
    torch.cuda.reset_peak_memory_stats(device)
    checked_shape = False
    converged_reason = None

    for epoch in range(start_epoch, start_epoch + args.epochs):
        t_ep = time.time()
        n_samples_rank = args.steps * args.grad_accum * args.batch
        rng_ep = np.random.default_rng(args.seed + epoch * 1000 + rank)
        tr_ids = rng_ep.choice(len(probs), n_samples_rank, p=probs)
        tr_ds = OmniSKUDiffusionPairDataset(
            args.data_dir, train_recs, cat_map, tr_ids, size=args.size, training=True, cat_cache_max=args.cat_cache_max
        )
        tr_dl = DataLoader(
            tr_ds,
            batch_size=args.batch,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            prefetch_factor=2 if args.num_workers > 0 else None,
        )

        eps_model.train()
        g_tr = torch.Generator(device=device).manual_seed(args.seed + epoch * 10000 + rank * 131)
        tr_loss_sum = torch.zeros((), device=device, dtype=torch.float64)
        tr_count = torch.zeros((), device=device, dtype=torch.float64)
        opt.zero_grad(set_to_none=True)

        for mb_idx, (x, y, m) in enumerate(tr_dl, 1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            m = m.to(device, non_blocking=True)
            if not checked_shape:
                with torch.no_grad():
                    lat_s = raw_net.ae.encode(x).latents.shape
                if is_main:
                    print(
                        f"[omnisku-diff384] verified shapes: input={tuple(x.shape)} "
                        f"latent={tuple(lat_s)} mask={tuple(m.shape)} "
                        f"x_range=[{x.min().item():.2f},{x.max().item():.2f}]",
                        flush=True,
                    )
                assert lat_s[-2:] == (args.size // 8, args.size // 8), f"Bad latent shape: {lat_s}"
                checked_shape = True

            sync_now = (mb_idx % args.grad_accum == 0)
            ctx = eps_model.no_sync() if (world_size > 1 and not sync_now) else torch.enable_grad()
            with ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    loss = ddp_objective(eps_model, raw_net, enc, x, y, m, g_tr)
                if not torch.isfinite(loss):
                    raise ValueError(f"Nonfinite train loss rank={rank} ep={epoch} mb={mb_idx}: {loss.item()}")
                (loss / args.grad_accum).backward()

            tr_loss_sum += loss.detach().double() * x.shape[0]
            tr_count += x.shape[0]

            if sync_now:
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                opt.step()
                sched.step()
                global_step += 1
                opt.zero_grad(set_to_none=True)

            if is_main and (not args.smoke) and (mb_idx % (100 * args.grad_accum) == 0):
                cur_tr = float((tr_loss_sum / tr_count.clamp_min(1.0)).item())
                print(
                    f"  [ep {epoch:02d}/{args.epochs} step {global_step - (epoch-start_epoch)*args.steps:03d}/{args.steps}] "
                    f"tr={cur_tr:.5f} lr={opt.param_groups[0]['lr']:.2e} "
                    f"t={time.time()-t_ep:.1f}s vram={torch.cuda.max_memory_allocated(device)/1024**3:.2f}GB",
                    flush=True,
                )

        # Deterministic sharded dev evaluation across all ranks
        eps_model.eval()
        g_dv = torch.Generator(device=device).manual_seed(args.seed + rank * 997)
        dv_loss_sum = torch.zeros((), device=device, dtype=torch.float64)
        dv_count = torch.zeros((), device=device, dtype=torch.float64)
        with torch.no_grad():
            for x, y, m in dev_dl:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                m = m.to(device, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    loss = ddp_objective(raw_net.epsilon, raw_net, enc, x, y, m, g_dv)
                if not torch.isfinite(loss):
                    raise ValueError(f"Nonfinite dev loss rank={rank} ep={epoch}: {loss.item()}")
                dv_loss_sum += loss.detach().double() * x.shape[0]
                dv_count += x.shape[0]

        if world_size > 1:
            dist.all_reduce(tr_loss_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(tr_count, op=dist.ReduceOp.SUM)
            dist.all_reduce(dv_loss_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(dv_count, op=dist.ReduceOp.SUM)

        tr_mean = float((tr_loss_sum / tr_count.clamp_min(1.0)).item())
        dv_mean = float((dv_loss_sum / dv_count.clamp_min(1.0)).item())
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

        if is_main:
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
                "world_size": world_size,
            }
            print(json.dumps(row), flush=True)
            with hist_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

            if improved:
                state = {
                    "config": config,
                    "split_sha256": audit["split_sha256"],
                    "seed": args.seed,
                    "smoke": args.smoke,
                    "train_size": args.size,
                    "adapter_epoch": epoch,
                    "adapter_step": global_step,
                    "best_dev": round(best_dev, 6),
                    "adapter": raw_net.checkpoint(),
                }
                tmp = ckpt_path.with_suffix(".tmp")
                torch.save(state, tmp)
                tmp.replace(ckpt_path)

        stop_flag = torch.tensor(
            [1 if (epoch >= args.min_epochs and no_improve >= args.patience) else 0],
            device=device,
            dtype=torch.int32,
        )
        if world_size > 1:
            dist.broadcast(stop_flag, src=0)
        if int(stop_flag.item()) == 1:
            converged_reason = f"dev plateaued for {no_improve} epochs (min_delta={args.min_delta})"
            if is_main:
                print(
                    f"[omnisku-diff384] CONVERGED: {converged_reason} "
                    f"(best_dev={best_dev:.6f} @ ep {best_epoch})",
                    flush=True,
                )
            break

    if is_main:
        print(
            f"[omnisku-diff384] DONE in {time.time()-t_start:.1f}s | "
            f"stop_reason={converged_reason or 'max_epochs'} | "
            f"best_dev={best_dev:.6f} @ ep {best_epoch} | "
            f"saved={ckpt_path} sha={sha(ckpt_path)}",
            flush=True,
        )

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
