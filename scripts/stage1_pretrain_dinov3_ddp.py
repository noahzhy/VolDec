"""Stage 1: Full Retail-Domain Backbone DDP Fine-Tuning of DINOv3-L/16-384 on OmniSKU-120K.

Strict apples-to-apples migration of `scripts/stage1_pretrain_ddp.py` (SigLIP 2-Large-384)
onto vanilla untuned `DINOv3-L/16-384` (`models/dinov3-vitl16-pretrain`, `timm.models.eva.Eva`):
  - Strict zero-leakage filtering by `sorted_train_skus.json` (100,788 SKUs;
    `catalog_white` filtered strictly to 51,051 train_full anchors).
  - Pre-packed 384x384 neutral gray-128 letterbox images read directly:
    ZERO Resize, ZERO RandomResizedCrop.
  - ImageNet normalization: mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225).
  - `has_both` SKUs pair (real_crop, catalog_white);
    `real_only` SKUs pair (real_crop_i, real_crop_j) with j != i.
  - First 12 ViT blocks + embeddings/RoPE frozen under `@torch.no_grad()`,
    last 12 blocks + `norm` unfrozen (~151.1M params) with DDP, BF16, fused SDPA,
    Gradient Checkpointing OFF, and h12-cached GradCache.
  - Strictly extracts CLS token `h[:, 0]` (asserts `h.shape[1] == 581`, matching
    `Cat2Real-DINOv3-384` `pooler_output`, NEVER `global_pool='avg'`).
  - Epoch 1: cluster-grouped + global hard negatives (`group_size=6`).
    Epoch 2-3: distributed FAISS IVF-Flat Top-50 hard-negative neighborhood mining.
  - Saves ONLY unfrozen backbone weights + metadata (NO optimizer states) to
    `stage1_dinov3_best.pt` and `stage1_dinov3_latest.pt`.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import faiss
import numpy as np
from PIL import Image
from safetensors.torch import load_file
import timm
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.stage1_pretrain_ddp import (  # noqa: E402
    barrier,
    build_epoch_batches,
    compute_stage1_loss,
    init_distributed,
    is_main,
    set_seed,
)
from voldec.data.omnisku_index import (  # noqa: E402
    GRAY_FILL,
    TarShardReader,
    crop_content_box,
    load_omnisku_index,
    paste_into_gray_canvas,
)

TIMM_DINOV3_NAME = "vit_large_patch16_dinov3.lvd1689m"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_vanilla_dinov3(backbone_dir: str | Path) -> nn.Module:
    m = timm.create_model(TIMM_DINOV3_NAME, pretrained=False, num_classes=0, img_size=384)
    sd = load_file(str(Path(backbone_dir) / "model.safetensors"))
    m.load_state_dict(sd, strict=True)
    return m


class DinoV3FrozenPrefix(nn.Module):
    """Frozen embeddings + RoPE + blocks[:split_layer] for timm Eva DINOv3-L/16-384."""

    def __init__(self, full_model: nn.Module, split_layer: int = 12):
        super().__init__()
        self.patch_embed = full_model.patch_embed
        self.pos_drop = full_model.pos_drop
        self.rope = full_model.rope
        self.norm_pre = full_model.norm_pre
        self.cls_token = full_model.cls_token
        self.reg_token = full_model.reg_token
        self.pos_embed = full_model.pos_embed
        self.patch_drop = full_model.patch_drop
        self.dynamic_img_size = bool(getattr(full_model, "dynamic_img_size", False))
        self.no_embed_class = bool(getattr(full_model, "no_embed_class", False))
        self.rope_mixed = bool(getattr(full_model, "rope_mixed", False))
        self.blocks = nn.ModuleList(full_model.blocks[:split_layer])
        for p in self.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def _pos_embed(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.dynamic_img_size:
            b, h, w, c = x.shape
            x = x.view(b, -1, c)
            rot_pos_embed = self.rope.get_embed(shape=(h, w)) if self.rope is not None else None
        else:
            if self.rope is not None:
                rot_pos_embed = self.rope.get_embed() if hasattr(self.rope, "feat_shape") else self.rope.get_embed(shape=self.patch_embed.grid_size)
            else:
                rot_pos_embed = None

        to_cat = []
        if self.cls_token is not None:
            to_cat.append(self.cls_token.expand(x.shape[0], -1, -1))
        if self.reg_token is not None:
            to_cat.append(self.reg_token.expand(x.shape[0], -1, -1))

        if self.no_embed_class:
            if self.pos_embed is not None:
                x = x + self.pos_embed
            if to_cat:
                x = torch.cat(to_cat + [x], dim=1)
        else:
            if to_cat:
                x = torch.cat(to_cat + [x], dim=1)
            if self.pos_embed is not None:
                x = x + self.pos_embed

        x = self.pos_drop(x)
        return x, rot_pos_embed

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        target_dtype = self.patch_embed.proj.weight.dtype
        pv = pixel_values.to(dtype=target_dtype)
        x = self.patch_embed(pv)
        h, rot_pos_embed = self._pos_embed(x)
        h = self.norm_pre(h)
        if self.rope_mixed and rot_pos_embed is not None:
            for i, blk in enumerate(self.blocks):
                h = blk(h, rope=rot_pos_embed[i])
        else:
            for blk in self.blocks:
                h = blk(h, rope=rot_pos_embed)
        return h, rot_pos_embed


class DinoV3TrainableSuffix(nn.Module):
    """Unfrozen blocks[split_layer:] + norm, strictly returning L2-normed CLS token."""

    def __init__(self, full_model: nn.Module, split_layer: int = 12):
        super().__init__()
        self.split_layer = split_layer
        self.rope_mixed = bool(getattr(full_model, "rope_mixed", False))
        self.blocks = nn.ModuleList(full_model.blocks[split_layer:])
        self.norm = full_model.norm
        for p in self.parameters():
            p.requires_grad = True

    def forward(self, h: torch.Tensor, rot_pos_embed: torch.Tensor | None) -> torch.Tensor:
        if self.rope_mixed and rot_pos_embed is not None:
            for i, blk in enumerate(self.blocks):
                h = blk(h, rope=rot_pos_embed[self.split_layer + i])
        else:
            for blk in self.blocks:
                h = blk(h, rope=rot_pos_embed)
        h = self.norm(h)
        assert h.shape[1] == 581, f"Expected 581 tokens (1 CLS + 4 reg + 576 patches), got {h.shape}"
        return F.normalize(h[:, 0].float(), dim=-1)


def extract_unfrozen_state_dict(suffix: DinoV3TrainableSuffix, split_layer: int = 12) -> dict[str, torch.Tensor]:
    """Map DinoV3TrainableSuffix state dict back to exact timm Eva keys."""
    out: dict[str, torch.Tensor] = {}
    for k, v in suffix.state_dict().items():
        if k.startswith("blocks."):
            parts = k.split(".", 2)
            idx = int(parts[1]) + split_layer
            full_k = f"blocks.{idx}.{parts[2]}"
        elif k.startswith("norm."):
            full_k = k
        else:
            full_k = k
        out[full_k] = v.detach().cpu().float()
    return out


class DinoV3Stage1PairDataset(Dataset):
    """Emits paired 384x384 neutral-gray letterbox views with ImageNet norm (NO Resize / RRC)."""

    def __init__(
        self,
        data_dir: Path,
        train_records: list[dict],
        cat_map: dict[str, dict],
        sku_to_idx: dict[str, int],
        is_train: bool = True,
        photo_aug_prob: float = 0.5,
    ):
        self.reader = TarShardReader(data_dir)
        self.train_records = train_records
        self.cat_map = cat_map
        self.sku_to_idx = sku_to_idx
        self.is_train = is_train
        self.photo_aug_prob = photo_aug_prob

        self.sku_to_recs: dict[str, list[int]] = defaultdict(list)
        for i, r in enumerate(train_records):
            self.sku_to_recs[r["sku_id"]].append(i)

        self.to_tensor_norm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
        self.photo_aug = transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.15, hue=0.02)

    def __len__(self):
        return len(self.train_records)

    def _maybe_photo_aug(self, img_384: Image.Image, rec: dict) -> Image.Image:
        if not self.is_train or random.random() >= self.photo_aug_prob:
            return img_384
        body, box_px = crop_content_box(img_384, rec["content_box"])
        body = self.photo_aug(body)
        return paste_into_gray_canvas(body, box_px, size=384, fill=GRAY_FILL)

    def __getitem__(self, idx: int):
        r_a = self.train_records[idx]
        sid = r_a["sku_id"]
        img_a = self._maybe_photo_aug(self.reader.read_rec(r_a), r_a)

        cat_rec = self.cat_map.get(sid)
        if cat_rec is not None:
            img_b = self.reader.read_rec(cat_rec)
        else:
            siblings = self.sku_to_recs[sid]
            if len(siblings) >= 2:
                cand = [j for j in siblings if j != idx]
                j = random.choice(cand)
            else:
                j = idx
            r_b = self.train_records[j]
            img_b = self._maybe_photo_aug(self.reader.read_rec(r_b), r_b)

        return (
            self.to_tensor_norm(img_a),
            self.to_tensor_norm(img_b),
            self.sku_to_idx[sid],
        )


class DinoV3SingleImageDataset(Dataset):
    def __init__(self, data_dir: Path, records: list[dict], sku_to_idx: dict[str, int] | None = None):
        self.reader = TarShardReader(data_dir)
        self.records = records
        self.sku_to_idx = sku_to_idx
        self.to_tensor_norm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        im = self.reader.read_rec(r)
        lbl = self.sku_to_idx[r["sku_id"]] if self.sku_to_idx is not None else idx
        return self.to_tensor_norm(im), lbl, idx


@torch.no_grad()
def extract_distributed_embeddings(
    prefix: DinoV3FrozenPrefix,
    suffix_module: DinoV3TrainableSuffix,
    data_dir: Path,
    records: list[dict],
    device: torch.device,
    rank: int,
    world_size: int,
    is_ddp: bool,
    batch_size: int = 96,
    num_workers: int = 8,
    sku_to_idx: dict[str, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    suffix_module.eval()
    prefix.eval()
    local_indices = list(range(rank, len(records), world_size))
    local_recs = [records[i] for i in local_indices]
    ds = DinoV3SingleImageDataset(data_dir, local_recs, sku_to_idx=sku_to_idx)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    embs, labels = [], []
    for xb, yb, _ in dl:
        xb = xb.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h, rope = prefix(xb)
            z = suffix_module(h, rope)
        embs.append(z.to(torch.float16).cpu().numpy())
        labels.append(yb.numpy())

    local_emb = np.concatenate(embs, axis=0) if embs else np.zeros((0, 1024), dtype=np.float16)
    local_lbl = np.concatenate(labels, axis=0) if labels else np.zeros((0,), dtype=np.int64)
    local_idx = np.asarray(local_indices, dtype=np.int64)

    if not is_ddp:
        out_emb = np.empty((len(records), local_emb.shape[1]), dtype=np.float16)
        out_lbl = np.empty((len(records),), dtype=np.int64)
        out_emb[local_idx] = local_emb
        out_lbl[local_idx] = local_lbl
        return out_emb, out_lbl

    gathered_emb = [None] * world_size if is_main(rank) else None
    gathered_lbl = [None] * world_size if is_main(rank) else None
    gathered_idx = [None] * world_size if is_main(rank) else None
    dist.gather_object(local_emb, gathered_emb, dst=0)
    dist.gather_object(local_lbl, gathered_lbl, dst=0)
    dist.gather_object(local_idx, gathered_idx, dst=0)
    if is_main(rank):
        out_emb = np.empty((len(records), local_emb.shape[1]), dtype=np.float16)
        out_lbl = np.empty((len(records),), dtype=np.int64)
        for e, l, idx in zip(gathered_emb, gathered_lbl, gathered_idx):
            out_emb[idx] = e
            out_lbl[idx] = l
        return out_emb, out_lbl
    return np.empty((0, 1024), dtype=np.float16), np.empty((0,), dtype=np.int64)


def mine_top50_neighbors(
    prefix: DinoV3FrozenPrefix,
    suffix_module: DinoV3TrainableSuffix,
    data_dir: Path,
    sorted_train_skus: list[str],
    cat_map: dict[str, dict],
    first_real_map: dict[str, dict],
    device: torch.device,
    rank: int,
    world_size: int,
    is_ddp: bool,
    k: int = 50,
    batch_size: int = 96,
    num_workers: int = 8,
) -> np.ndarray:
    t0 = time.time()
    anchor_recs = [cat_map[sid] if sid in cat_map else first_real_map[sid] for sid in sorted_train_skus]
    emb_fp16, _ = extract_distributed_embeddings(
        prefix, suffix_module, data_dir, anchor_recs, device, rank, world_size, is_ddp,
        batch_size=batch_size, num_workers=num_workers,
    )
    n_skus = len(sorted_train_skus)
    neighbors = np.empty((n_skus, k), dtype=np.int32)
    if is_main(rank):
        xb = np.ascontiguousarray(emb_fp16.astype(np.float32))
        faiss.omp_set_num_threads(min(24, os.cpu_count() or 8))
        if n_skus >= 20000:
            nlist = 256
            quant = faiss.IndexFlatIP(xb.shape[1])
            idx = faiss.IndexIVFFlat(quant, xb.shape[1], nlist, faiss.METRIC_INNER_PRODUCT)
            idx.train(xb)
            idx.add(xb)
            idx.nprobe = 24
        else:
            idx = faiss.IndexFlatIP(xb.shape[1])
            idx.add(xb)
        _, I = idx.search(xb, k + 1)
        for i in range(n_skus):
            row = [int(j) for j in I[i] if j >= 0 and j != i][:k]
            if len(row) < k:
                row.extend([(i + 1 + t) % n_skus for t in range(k - len(row))])
            neighbors[i] = row
        print(f"  [Mining] Top-{k} neighbors for {n_skus:,} SKUs built in {time.time()-t0:.1f}s", flush=True)

    if is_ddp:
        t_nn = torch.from_numpy(neighbors).to(device)
        dist.broadcast(t_nn, src=0)
        neighbors = t_nn.cpu().numpy()
    barrier(is_ddp)
    return neighbors


@torch.no_grad()
def evaluate_val_seen(
    prefix: DinoV3FrozenPrefix,
    suffix_module: DinoV3TrainableSuffix,
    data_dir: Path,
    val_records: list[dict],
    gallery_records: list[dict],
    sku_meta: dict[str, dict],
    device: torch.device,
    rank: int,
    world_size: int,
    is_ddp: bool,
    batch_size: int = 96,
    num_workers: int = 8,
    chunk: int = 1024,
) -> dict:
    t0 = time.time()
    g_emb, _ = extract_distributed_embeddings(
        prefix, suffix_module, data_dir, gallery_records, device, rank, world_size, is_ddp,
        batch_size=batch_size, num_workers=num_workers,
    )
    q_emb, _ = extract_distributed_embeddings(
        prefix, suffix_module, data_dir, val_records, device, rank, world_size, is_ddp,
        batch_size=batch_size, num_workers=num_workers,
    )
    metrics: dict = {}
    if is_main(rank):
        g_ids = [r["sku_id"] for r in gallery_records]
        g_sku_to_i = {s: i for i, s in enumerate(g_ids)}
        g_clusters = [sku_meta[s]["cluster_id"] for s in g_ids]
        cl_to_i = {c: i for i, c in enumerate(sorted(set(g_clusters)))}
        g_cl_arr = np.array([cl_to_i[c] for c in g_clusters], dtype=np.int32)

        gt_idx = np.array([g_sku_to_i[r["sku_id"]] for r in val_records], dtype=np.int64)
        q_cl_arr = np.array([cl_to_i[sku_meta[r["sku_id"]]["cluster_id"]] for r in val_records], dtype=np.int32)
        q_slice = np.array([sku_meta[r["sku_id"]]["slice"] for r in val_records])
        q_route = np.array([sku_meta[r["sku_id"]]["routing_type"] for r in val_records])

        g_t = torch.from_numpy(g_emb).to(device, dtype=torch.float16)
        top5_list = []
        for i in range(0, len(q_emb), chunk):
            q_t = torch.from_numpy(q_emb[i : i + chunk]).to(device, dtype=torch.float16)
            sim = torch.matmul(q_t, g_t.T)
            _, topi = torch.topk(sim, k=min(5, g_t.size(0)), dim=1)
            top5_list.append(topi.cpu().numpy())
        del g_t
        torch.cuda.empty_cache()

        top5 = np.concatenate(top5_list, axis=0)
        r1 = (top5[:, 0] == gt_idx).astype(np.float32)
        r5 = (top5 == gt_idx[:, None]).any(axis=1).astype(np.float32)
        tsr = ((top5[:, 0] != gt_idx) & (g_cl_arr[top5[:, 0]] == q_cl_arr)).astype(np.float32)

        def summ(mask):
            n = int(mask.sum())
            if n == 0:
                return {"n": 0, "R@1": 0.0, "R@5": 0.0, "TSR": 0.0}
            return {
                "n": n,
                "R@1": round(float(r1[mask].mean() * 100.0), 2),
                "R@5": round(float(r5[mask].mean() * 100.0), 2),
                "TSR": round(float(tsr[mask].mean() * 100.0), 2),
            }

        all_m = np.ones(len(val_records), dtype=bool)
        metrics = {
            "overall": summ(all_m),
            "easy": summ(q_slice == "easy"),
            "volume": summ(q_slice == "volume"),
            "flavor": summ(q_slice == "flavor"),
            "type_ar": summ(q_route == "type_ar"),
            "type_scale": summ(q_route == "type_scale"),
            "type_microtext": summ(q_route == "type_microtext"),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        print(
            f"  [val_seen n={len(val_records):,}/{len(gallery_records):,}] "
            f"Ov R@1={metrics['overall']['R@1']:.2f}% R@5={metrics['overall']['R@5']:.2f}% TSR={metrics['overall']['TSR']:.2f}% | "
            f"Easy={metrics['easy']['R@1']:.2f}% Vol={metrics['volume']['R@1']:.2f}% "
            f"(AR={metrics['type_ar']['R@1']:.2f}% SC={metrics['type_scale']['R@1']:.2f}% MT={metrics['type_microtext']['R@1']:.2f}%) "
            f"Flv={metrics['flavor']['R@1']:.2f}% ({metrics['elapsed_sec']}s)",
            flush=True,
        )

    obj = [metrics]
    if is_ddp:
        dist.broadcast_object_list(obj, src=0)
    return obj[0]


def verify_gradcache_parity(prefix: DinoV3FrozenPrefix, suffix: DinoV3TrainableSuffix, device: torch.device, backbone_dir: str, split_layer: int = 12, B_pairs: int = 8, chunk: int = 4):
    """Numerical parity check: h12-GradCache vs single-pass backward + checkpoint reload equivalence."""
    torch.manual_seed(0)
    x_a = torch.randn(B_pairs, 3, 384, 384, device=device)
    x_b = torch.randn(B_pairs, 3, 384, 384, device=device)
    sku_ids = torch.arange(B_pairs, device=device)
    x_all = torch.cat([x_a, x_b], dim=0)
    y_all = torch.cat([sku_ids, sku_ids], dim=0)

    suffix.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_ref, rope_ref = prefix(x_all)
        z_ref = suffix(h_ref, rope_ref)
        l_ref, _, _ = compute_stage1_loss(z_ref, y_all)
    l_ref.backward()
    g_ref = [p.grad.detach().float().clone() for p in suffix.parameters()]

    suffix.zero_grad(set_to_none=True)
    h_chunks, z_chunks = [], []
    rope_cached = None
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, x_all.size(0), chunk):
            hc, rc = prefix(x_all[i : i + chunk])
            h_chunks.append(hc)
            rope_cached = rc
            z_chunks.append(suffix(hc, rc))
    z_leaf = torch.cat(z_chunks, dim=0).detach().requires_grad_(True)
    l_gc, _, _ = compute_stage1_loss(z_leaf, y_all)
    l_gc.backward()
    g_z = z_leaf.grad.detach()
    for ci, i in enumerate(range(0, x_all.size(0), chunk)):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z_c = suffix(h_chunks[ci], rope_cached)
            surr = (z_c.float() * g_z[i : i + chunk].float()).sum()
        surr.backward()
    g_gc = [p.grad.detach().float().clone() for p in suffix.parameters()]

    max_rel = 0.0
    max_abs = 0.0
    min_cos = 1.0
    for gr, gg in zip(g_ref, g_gc):
        diff = (gr - gg).abs().max().item()
        denom = max(1e-6, gr.abs().max().item())
        max_abs = max(max_abs, diff)
        max_rel = max(max_rel, diff / denom)
        cos = F.cosine_similarity(gr.flatten().unsqueeze(0), gg.flatten().unsqueeze(0)).item()
        min_cos = min(min_cos, cos)
    print(
        f"[GradCache Parity] loss_ref={l_ref.item():.6f} vs loss_gc={l_gc.item():.6f} | "
        f"max_abs={max_abs:.6f} max_rel={max_rel:.6f} min_cos={min_cos:.6f}",
        flush=True,
    )
    assert max_abs < 5e-3 and min_cos > 0.98, f"GradCache parity failed: max_abs={max_abs:.6f} min_cos={min_cos:.6f}"
    suffix.zero_grad(set_to_none=True)

    # Reload equivalence check (FP32)
    unfrozen = extract_unfrozen_state_dict(suffix, split_layer=split_layer)
    full_reload = load_vanilla_dinov3(backbone_dir).to(device).eval()
    missing, unexpected = full_reload.load_state_dict(unfrozen, strict=False)
    assert not unexpected, f"Unexpected keys during reload: {unexpected}"
    with torch.no_grad():
        x_test = x_all[:4]
        ht, rt = prefix(x_test)
        zt_split = suffix(ht, rt)
        ft_full = full_reload.forward_features(x_test)
        assert ft_full.shape[1] == 581
        zt_full = F.normalize(ft_full[:, 0].float(), dim=-1)
        reload_diff = (zt_split - zt_full).abs().max().item()
    del full_reload
    torch.cuda.empty_cache()
    print(f"[Reload Parity] missing={len(missing)} unexpected=0 max_diff={reload_diff:.2e}", flush=True)
    assert reload_diff < 1e-4, f"Reload parity failed: max_diff={reload_diff:.2e}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path("/datadrive/haoyu/VolDec/data/omnisku120k"))
    ap.add_argument("--backbone", default="/datadrive/haoyu/VolDec/models/dinov3-vitl16-pretrain")
    ap.add_argument("--out-dir", type=Path, default=Path("/datadrive/haoyu/VolDec/results/omnisku120k_dinov3/checkpoints"))
    ap.add_argument("--metrics-dir", type=Path, default=Path("/datadrive/haoyu/VolDec/results/omnisku120k_dinov3/metrics"))
    ap.add_argument("--split-layer", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--pairs-per-gpu", type=int, default=96)
    ap.add_argument("--gradcache-chunk", type=int, default=48)
    ap.add_argument("--eval-batch-size", type=int, default=96)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--lr-backbone", type=float, default=4e-5)
    ap.add_argument("--lr-norm", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--temperature", type=float, default=0.05)
    ap.add_argument("--triplet-margin", type=float, default=0.25)
    ap.add_argument("--triplet-weight", type=float, default=0.5)
    ap.add_argument("--photo-aug-prob", type=float, default=0.5)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--val-limit", type=int, default=0)
    ap.add_argument("--mining-limit", type=int, default=0)
    ap.add_argument("--verify-gradcache", action="store_true")
    ap.add_argument("--resume", type=Path, default=None, help="Resume unfrozen suffix weights + history from saved checkpoint")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    rank, world_size, local_rank, device, is_ddp = init_distributed()
    set_seed(args.seed + rank)

    if is_main(rank):
        args.out_dir.mkdir(parents=True, exist_ok=True)
        args.metrics_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[Stage 1 DINOv3 DDP] world_size={world_size} epochs={args.epochs} "
            f"pairs/gpu={args.pairs_per_gpu} (global_pairs={args.pairs_per_gpu*world_size}, "
            f"global_imgs={2*args.pairs_per_gpu*world_size}) chunk={args.gradcache_chunk} "
            f"lr_bb={args.lr_backbone} lr_norm={args.lr_norm} split_layer={args.split_layer} "
            f"max_steps={args.max_steps} val_limit={args.val_limit}",
            flush=True,
        )

    # 1. Load zero-leakage index
    t_idx = time.time()
    idx = load_omnisku_index(args.data_dir)
    cat_map = idx.get_stage1_catalog_map()
    train_records = idx.get_stage1_train_records()
    val_records = idx.splits["val_seen"]
    sku_meta = idx.build_sku_meta_map()

    sku_to_idx = {s: i for i, s in enumerate(idx.sorted_train_skus)}
    sku_to_cluster = {s: sku_meta[s]["cluster_id"] for s in idx.sorted_train_skus}
    first_real_map: dict[str, dict] = {}
    for r in train_records:
        if r["sku_id"] not in first_real_map:
            first_real_map[r["sku_id"]] = r

    gallery_records = [cat_map[sid] for sid in sorted(cat_map.keys())]
    if args.val_limit > 0:
        rng_v = random.Random(args.seed)
        val_records = rng_v.sample(val_records, min(args.val_limit, len(val_records)))
        val_needed_skus = {r["sku_id"] for r in val_records}
        extra_g = [cat_map[s] for s in sorted(cat_map.keys()) if s not in val_needed_skus][:500]
        gallery_records = [cat_map[s] for s in sorted(val_needed_skus) if s in cat_map] + extra_g

    if is_main(rank):
        print(
            f"[Stage 1 DINOv3 DDP] Index loaded in {time.time()-t_idx:.1f}s | "
            f"train_skus={len(idx.sorted_train_skus):,} cat_anchors={len(cat_map):,} "
            f"train_pairs={len(train_records):,} val_seen={len(val_records):,} gallery={len(gallery_records):,}",
            flush=True,
        )

    # 2. Load vanilla DINOv3-L/16-384 & split prefix/suffix
    full_m = load_vanilla_dinov3(args.backbone)
    prefix = DinoV3FrozenPrefix(full_m, split_layer=args.split_layer).to(device).eval()
    suffix_raw = DinoV3TrainableSuffix(full_m, split_layer=args.split_layer).to(device)
    del full_m

    n_unfrozen = sum(p.numel() for p in suffix_raw.parameters() if p.requires_grad)
    if is_main(rank):
        print(f"[Stage 1 DINOv3 DDP] Unfrozen suffix params (blocks {args.split_layer}..23 + norm): {n_unfrozen/1e6:.2f}M", flush=True)

    if args.verify_gradcache and is_main(rank):
        verify_gradcache_parity(prefix, suffix_raw, device, args.backbone, split_layer=args.split_layer, B_pairs=8, chunk=4)
    barrier(is_ddp)

    # Optional resume from saved unfrozen checkpoint (no optimizer states stored)
    start_epoch = 1
    best_r1 = -1.0
    history = []
    if args.resume is not None:
        ck_res = torch.load(str(args.resume), map_location="cpu", weights_only=False)
        mapped: dict[str, torch.Tensor] = {}
        for k, v in ck_res["unfrozen_backbone"].items():
            if k.startswith("blocks."):
                parts = k.split(".", 2)
                idx_blk = int(parts[1]) - args.split_layer
                if idx_blk < 0:
                    raise ValueError(f"Resume key {k} belongs below split_layer={args.split_layer}")
                mapped[f"blocks.{idx_blk}.{parts[2]}"] = v
            else:
                mapped[k] = v
        suffix_raw.load_state_dict(mapped, strict=True)
        suffix_raw.to(device)
        start_epoch = int(ck_res["epoch"]) + 1
        history = list(ck_res.get("history", []))
        best_r1 = max([float(h["val_seen"]["overall"]["R@1"]) for h in history] + [-1.0])
        if is_main(rank):
            print(
                f"[Resume] Loaded {args.resume} (strict=True, {len(mapped)} keys) | "
                f"completed_epoch={ck_res['epoch']} best_r1={best_r1:.2f}% -> resuming from epoch={start_epoch}",
                flush=True,
            )
    barrier(is_ddp)

    suffix_ddp = DDP(suffix_raw, device_ids=[local_rank], find_unused_parameters=False) if is_ddp else suffix_raw

    bb_params = list(suffix_raw.blocks.parameters())
    nm_params = list(suffix_raw.norm.parameters())
    opt = torch.optim.AdamW([
        {"params": bb_params, "lr": args.lr_backbone, "weight_decay": args.weight_decay},
        {"params": nm_params, "lr": args.lr_norm, "weight_decay": args.weight_decay},
    ])

    est_steps_per_ep = args.max_steps if args.max_steps > 0 else max(1, len(train_records) // (args.pairs_per_gpu * world_size))
    total_steps = args.epochs * est_steps_per_ep
    warmup_steps = max(1, int(total_steps * args.warmup_frac))
    resume_step = (start_epoch - 1) * est_steps_per_ep
    if args.resume is not None and is_main(rank):
        print(f"[Resume] resume_step={resume_step}/{total_steps} (50-step AdamW cold-moment soft ramp enabled)", flush=True)

    def lr_lambda(step: int) -> float:
        step_eff = step + resume_step
        if step_eff < warmup_steps:
            base = float(step_eff + 1) / float(warmup_steps)
        else:
            prog = float(step_eff - warmup_steps) / float(max(1, total_steps - warmup_steps))
            base = max(0.02, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
        if resume_step > 0 and step < 50:
            base *= float(step + 1) / 50.0
        return base

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    ds = DinoV3Stage1PairDataset(
        args.data_dir, train_records, cat_map, sku_to_idx,
        is_train=True, photo_aug_prob=args.photo_aug_prob,
    )

    global_step = resume_step
    hard_neighbors = None
    t_start = time.time()

    for ep in range(start_epoch, args.epochs + 1):
        if ep >= 2:
            if is_main(rank):
                print(f"\n[Stage 1 DINOv3 DDP] === Epoch {ep}: Mining Top-50 Hard Neighbors ===", flush=True)
            mine_skus = idx.sorted_train_skus[: args.mining_limit] if args.mining_limit > 0 else idx.sorted_train_skus
            mined = mine_top50_neighbors(
                prefix, suffix_raw, args.data_dir, mine_skus, cat_map, first_real_map,
                device, rank, world_size, is_ddp, k=50, batch_size=args.eval_batch_size, num_workers=args.num_workers,
            )
            if args.mining_limit > 0:
                full_nn = np.zeros((len(idx.sorted_train_skus), 50), dtype=np.int32)
                full_nn[: len(mine_skus)] = mined
                hard_neighbors = full_nn
            else:
                hard_neighbors = mined

        global_batches = build_epoch_batches(
            train_records, sku_to_idx, sku_to_cluster,
            pairs_per_gpu=args.pairs_per_gpu, world_size=world_size,
            epoch=ep, seed=args.seed, hard_neighbors=hard_neighbors,
            max_steps=args.max_steps, group_size=6,
        )
        rank_batches = [
            gb[rank * args.pairs_per_gpu : (rank + 1) * args.pairs_per_gpu]
            for gb in global_batches
        ]
        dl = DataLoader(
            ds,
            batch_sampler=rank_batches,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=(args.num_workers > 0),
            prefetch_factor=2 if args.num_workers > 0 else None,
        )

        suffix_ddp.train()
        prefix.eval()
        torch.cuda.reset_peak_memory_stats(device)
        t_ep = time.time()
        loss_acc, sup_acc, tri_acc = [], [], []

        for step_idx, (xa, xb, y_sku) in enumerate(dl, start=1):
            xa = xa.to(device, non_blocking=True)
            xb = xb.to(device, non_blocking=True)
            y_local = torch.cat([y_sku, y_sku], dim=0).to(device, non_blocking=True)
            x_local = torch.cat([xa, xb], dim=0)
            n_local = x_local.size(0)
            chunk = args.gradcache_chunk

            # Pass 1: cache h12 chunks + RoPE with no_grad()
            h12_chunks = []
            z_chunks = []
            rope_cached = None
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for i in range(0, n_local, chunk):
                    hc, rc = prefix(x_local[i : i + chunk])
                    h12_chunks.append(hc)
                    rope_cached = rc
                    z_chunks.append(suffix_raw(hc, rc))
            z_local_det = torch.cat(z_chunks, dim=0)

            if is_ddp:
                z_gather = [torch.empty_like(z_local_det) for _ in range(world_size)]
                y_gather = [torch.empty_like(y_local) for _ in range(world_size)]
                dist.all_gather(z_gather, z_local_det)
                dist.all_gather(y_gather, y_local)
                z_leaf = z_local_det.detach().clone().requires_grad_(True)
                z_gather[rank] = z_leaf
                z_all = torch.cat(z_gather, dim=0)
                y_all = torch.cat(y_gather, dim=0)
            else:
                z_leaf = z_local_det.detach().clone().requires_grad_(True)
                z_all = z_leaf
                y_all = y_local

            loss, l_sup_v, l_tri_v = compute_stage1_loss(
                z_all, y_all,
                temperature=args.temperature,
                triplet_margin=args.triplet_margin,
                triplet_weight=args.triplet_weight,
            )
            (loss * float(world_size)).backward()
            g_local = z_leaf.grad.detach()

            # Pass 2: replay h12 chunks through DDP suffix (NO gradient checkpointing)
            opt.zero_grad(set_to_none=True)
            n_chunks = len(h12_chunks)
            for ci, i in enumerate(range(0, n_local, chunk)):
                is_last = (ci == n_chunks - 1)
                ctx = suffix_ddp.no_sync() if (is_ddp and not is_last) else torch.enable_grad()
                with ctx:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        z_c = suffix_ddp(h12_chunks[ci], rope_cached)
                    surr = (z_c.float() * g_local[i : i + chunk].float()).sum()
                    surr.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(suffix_raw.parameters(), 1.0)
            opt.step()
            sched.step()
            global_step += 1

            loss_acc.append(float(loss.item()))
            sup_acc.append(l_sup_v)
            tri_acc.append(l_tri_v)

            if is_main(rank) and (step_idx == 1 or step_idx % 50 == 0 or step_idx == len(rank_batches)):
                pk_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                el = time.time() - t_ep
                ips = step_idx * args.pairs_per_gpu * world_size * 2 / max(1e-3, el)
                eta_ep = (len(rank_batches) - step_idx) * (el / step_idx) / 60.0
                print(
                    f"  [Ep {ep}/{args.epochs} Step {step_idx:4d}/{len(rank_batches)}] "
                    f"loss={np.mean(loss_acc[-50:]):.4f} (sup={np.mean(sup_acc[-50:]):.3f} tri={np.mean(tri_acc[-50:]):.3f}) "
                    f"lr={sched.get_last_lr()[0]:.2e} gn={float(grad_norm):.2f} "
                    f"vram={pk_gb:.2f}GB {ips:.1f}img/s eta={eta_ep:.1f}m",
                    flush=True,
                )

        ep_sec = time.time() - t_ep
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        if is_main(rank):
            print(f"\n[Stage 1 DINOv3 DDP] Ep {ep} train done in {ep_sec/60:.1f} min | peak_vram={peak_gb:.2f} GB | running val_seen...", flush=True)

        val_m = evaluate_val_seen(
            prefix, suffix_raw, args.data_dir, val_records, gallery_records, sku_meta,
            device, rank, world_size, is_ddp, batch_size=args.eval_batch_size, num_workers=args.num_workers,
        )

        ep_record = {
            "epoch": ep,
            "train_sec": round(ep_sec, 1),
            "peak_vram_gb": round(peak_gb, 2),
            "loss": round(float(np.mean(loss_acc)), 5),
            "supcon": round(float(np.mean(sup_acc)), 5),
            "triplet": round(float(np.mean(tri_acc)), 5),
            "val_seen": val_m,
            "hard_mining": (ep >= 2),
        }
        history.append(ep_record)

        if is_main(rank):
            unfrozen = extract_unfrozen_state_dict(suffix_raw, split_layer=args.split_layer)
            assert not any("optimizer" in k.lower() for k in unfrozen), "Optimizer state leaked!"
            ckpt_payload = {
                "unfrozen_backbone": unfrozen,
                "split_layer": args.split_layer,
                "backbone": args.backbone,
                "arch": TIMM_DINOV3_NAME,
                "pool": "cls",
                "norm_mean": IMAGENET_MEAN,
                "norm_std": IMAGENET_STD,
                "epoch": ep,
                "val_seen_metrics": val_m,
                "history": history,
                "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            }
            latest_p = args.out_dir / "stage1_dinov3_latest.pt"
            tmp_p = args.out_dir / "stage1_dinov3_latest.pt.tmp"
            torch.save(ckpt_payload, tmp_p)
            os.replace(tmp_p, latest_p)

            cur_r1 = float(val_m["overall"]["R@1"])
            if cur_r1 > best_r1:
                best_r1 = cur_r1
                best_p = args.out_dir / "stage1_dinov3_best.pt"
                tmp_b = args.out_dir / "stage1_dinov3_best.pt.tmp"
                torch.save(ckpt_payload, tmp_b)
                os.replace(tmp_b, best_p)
                print(f"  [Checkpoint] NEW BEST stage1_dinov3_best.pt (ep={ep}, val_seen R@1={best_r1:.2f}%, keys={len(unfrozen)})", flush=True)
            else:
                print(f"  [Checkpoint] Updated stage1_dinov3_latest.pt (ep={ep}, val_seen R@1={cur_r1:.2f}%, best={best_r1:.2f}%)", flush=True)

            (args.metrics_dir / "stage1_dinov3_history.json").write_text(
                json.dumps({"best_val_seen_r1": best_r1, "history": history, "total_sec": round(time.time() - t_start, 1)}, indent=2),
                encoding="utf-8",
            )
        barrier(is_ddp)

    if is_main(rank):
        print(f"\n[Stage 1 DINOv3 DDP] COMPLETE in {(time.time()-t_start)/60:.1f} min | Best val_seen R@1={best_r1:.2f}%", flush=True)
    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
