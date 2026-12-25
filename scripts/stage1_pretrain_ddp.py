"""Stage 1: Full Retail-Domain Backbone DDP Fine-Tuning on OmniSKU-120K.

Key guarantees:
  - Strict zero-leakage filtering by sorted_train_skus.json (100,788 SKUs;
    catalog_white filtered strictly to 51,051 train_full anchors).
  - Pre-packed 384x384 neutral gray-128 letterbox images read directly:
    ZERO Resize, ZERO RandomResizedCrop.
  - has_both SKUs pair (real_crop, catalog_white);
    real_only SKUs pair (real_crop_i, real_crop_j) with j != i.
  - SigLIP 2-Large-384 vision encoder: first 12 ViT blocks frozen under no_grad(),
    last 12 blocks + post_layernorm + head unfrozen with DDP, BF16, SDPA,
    Gradient Checkpointing OFF, and h12-cached GradCache for exact large-batch
    contrastive + batch-hard triplet loss safely under GPU 0's free VRAM budget.
  - Epoch 1: cluster + global hard-negative pairing;
    Epoch 2-3: distributed FAISS Top-50 hard-negative neighborhood mining.
  - Saves ONLY unfrozen backbone weights + metadata (NO optimizer states) to
    stage1_best.pt and stage1_latest.pt.
"""

import argparse
from collections import defaultdict
from datetime import timedelta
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
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import SiglipVisionModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voldec.data.omnisku_index import (
    GRAY_FILL,
    TarShardReader,
    crop_content_box,
    load_omnisku_index,
    paste_into_gray_canvas,
    tight_crop_catalog_to_lb128,
)
from voldec.data.transforms import (
    apply_real_degradation_aug,
    apply_rot90_aug,
    apply_wide_crop_aug,
    letterbox_with_meta,
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def init_distributed():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))
        device = torch.device(f"cuda:{local_rank}")
        return rank, world_size, local_rank, device, True
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, device, False


def is_main(rank: int) -> bool:
    return rank == 0


def barrier(is_ddp: bool):
    if is_ddp:
        dist.barrier()


class FrozenPrefix(nn.Module):
    def __init__(self, vision_model, split_layer: int = 12):
        super().__init__()
        self.embeddings = vision_model.embeddings
        self.layers = nn.ModuleList(vision_model.encoder.layers[:split_layer])
        for p in self.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        target_dtype = self.embeddings.patch_embedding.weight.dtype
        pv = pixel_values.to(dtype=target_dtype)
        h = self.embeddings(pv)
        for blk in self.layers:
            h = blk(h, attention_mask=None)
        return h


class TrainableSuffix(nn.Module):
    def __init__(self, vision_model, split_layer: int = 12):
        super().__init__()
        self.split_layer = split_layer
        self.layers = nn.ModuleList(vision_model.encoder.layers[split_layer:])
        self.post_layernorm = vision_model.post_layernorm
        self.head = vision_model.head
        self.use_head = bool(vision_model.use_head)
        for p in self.parameters():
            p.requires_grad = True

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        for blk in self.layers:
            h = blk(h, attention_mask=None)
        pt = self.post_layernorm(h)
        pooler = self.head(pt) if self.use_head else pt.mean(dim=1)
        return F.normalize(pooler.float(), dim=-1)


def extract_unfrozen_state_dict(suffix: TrainableSuffix, split_layer: int = 12) -> dict[str, torch.Tensor]:
    """Map TrainableSuffix state dict back to exact SiglipVisionModel keys."""
    out: dict[str, torch.Tensor] = {}
    for k, v in suffix.state_dict().items():
        if k.startswith("layers."):
            parts = k.split(".", 2)
            idx = int(parts[1]) + split_layer
            full_k = f"vision_model.encoder.layers.{idx}.{parts[2]}"
        elif k.startswith("post_layernorm.") or k.startswith("head."):
            full_k = f"vision_model.{k}"
        else:
            full_k = f"vision_model.{k}"
        out[full_k] = v.detach().cpu().float()
    return out


class Stage1PairDataset(Dataset):
    """Emits paired 384x384 neutral-gray letterbox views.

    Optional optimizations:
      - tight_crop_catalog: crop content_box -> tight foreground + white pad -> LB-128
        for catalog_white anchors (aligns Stage 1 with Stage 2 / Stage 4 geometry).
      - rot90_prob / wide_crop_prob: orientation & partial-crop robustness on real crops.
    """

    def __init__(
        self,
        data_dir: Path,
        train_records: list[dict],
        cat_map: dict[str, dict],
        sku_to_idx: dict[str, int],
        is_train: bool = True,
        photo_aug_prob: float = 0.5,
        tight_crop_catalog: bool = False,
        tight_crop_pad_frac: float = 0.03,
        rot90_prob: float = 0.0,
        wide_crop_prob: float = 0.0,
        real_degrade_prob: float = 0.0,
    ):
        self.reader = TarShardReader(data_dir)
        self.train_records = train_records
        self.cat_map = cat_map
        self.sku_to_idx = sku_to_idx
        self.is_train = is_train
        self.photo_aug_prob = photo_aug_prob
        self.tight_crop_catalog = bool(tight_crop_catalog)
        self.tight_crop_pad_frac = float(tight_crop_pad_frac)
        self.rot90_prob = float(rot90_prob)
        self.wide_crop_prob = float(wide_crop_prob)
        self.real_degrade_prob = float(real_degrade_prob)

        self.sku_to_recs: dict[str, list[int]] = defaultdict(list)
        for i, r in enumerate(train_records):
            self.sku_to_recs[r["sku_id"]].append(i)

        self.to_tensor_norm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ])
        self.photo_aug = transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.15, hue=0.02)

    def __len__(self):
        return len(self.train_records)

    def _aug_real(self, img_384: Image.Image, rec: dict, apply_degrade: bool = False) -> Image.Image:
        if not self.is_train:
            return img_384
        do_photo = random.random() < self.photo_aug_prob
        do_wide = self.wide_crop_prob > 0.0 and random.random() < self.wide_crop_prob
        do_rot = self.rot90_prob > 0.0 and random.random() < self.rot90_prob
        do_deg = bool(apply_degrade)
        if not (do_photo or do_wide or do_rot or do_deg):
            return img_384
        body, box_px = crop_content_box(img_384, rec["content_box"])
        if do_deg:
            body = apply_real_degradation_aug(body)
        if do_photo:
            body = self.photo_aug(body)
        geom_changed = False
        if do_wide:
            body = apply_wide_crop_aug(body)
            geom_changed = True
        if do_rot:
            body = apply_rot90_aug(body)
            geom_changed = True
        if geom_changed:
            canvas, _, _ = letterbox_with_meta(body, size=384, fill=GRAY_FILL, patch_size=16, tight_white=False)
            return canvas
        return paste_into_gray_canvas(body, box_px, size=384, fill=GRAY_FILL)

    def __getitem__(self, idx: int):
        r_a = self.train_records[idx]
        sid = r_a["sku_id"]
        cat_rec = self.cat_map.get(sid)
        if cat_rec is not None:
            # has_both: (real_crop, catalog_white) — degrade ONLY real side, NEVER catalog!
            deg_a = self.is_train and self.real_degrade_prob > 0.0 and (random.random() < self.real_degrade_prob)
            img_a = self._aug_real(self.reader.read_rec(r_a), r_a, apply_degrade=deg_a)
            raw_cat = self.reader.read_rec(cat_rec)
            if self.tight_crop_catalog:
                img_b = tight_crop_catalog_to_lb128(
                    raw_cat, cat_rec["content_box"], size=384,
                    pad_frac=self.tight_crop_pad_frac, fill=GRAY_FILL,
                )
            else:
                img_b = raw_cat
        else:
            # real_only: (real_crop_i, real_crop_j) — one-sided degradation ONLY!
            deg_a, deg_b = False, False
            if self.is_train and self.real_degrade_prob > 0.0 and (random.random() < self.real_degrade_prob):
                if random.random() < 0.5:
                    deg_a = True
                else:
                    deg_b = True
            img_a = self._aug_real(self.reader.read_rec(r_a), r_a, apply_degrade=deg_a)
            siblings = self.sku_to_recs[sid]
            if len(siblings) >= 2:
                cand = [j for j in siblings if j != idx]
                j = random.choice(cand)
            else:
                j = idx
            r_b = self.train_records[j]
            img_b = self._aug_real(self.reader.read_rec(r_b), r_b, apply_degrade=deg_b)

        return (
            self.to_tensor_norm(img_a),
            self.to_tensor_norm(img_b),
            self.sku_to_idx[sid],
        )


class SingleImageDataset(Dataset):
    def __init__(
        self,
        data_dir: Path,
        records: list[dict],
        sku_to_idx: dict[str, int] | None = None,
        tight_crop_catalog: bool = False,
        tight_crop_pad_frac: float = 0.03,
    ):
        self.reader = TarShardReader(data_dir)
        self.records = records
        self.sku_to_idx = sku_to_idx
        self.tight_crop_catalog = bool(tight_crop_catalog)
        self.tight_crop_pad_frac = float(tight_crop_pad_frac)
        self.to_tensor_norm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        im = self.reader.read_rec(r)
        if self.tight_crop_catalog and r.get("is_catalog", False):
            im = tight_crop_catalog_to_lb128(
                im, r["content_box"], size=384,
                pad_frac=self.tight_crop_pad_frac, fill=GRAY_FILL,
            )
        lbl = self.sku_to_idx[r["sku_id"]] if self.sku_to_idx is not None else idx
        return self.to_tensor_norm(im), lbl, idx


def build_epoch_batches(
    train_records: list[dict],
    sku_to_idx: dict[str, int],
    sku_to_cluster: dict[str, str],
    pairs_per_gpu: int,
    world_size: int,
    epoch: int,
    seed: int,
    hard_neighbors: np.ndarray | None = None,
    max_steps: int = 0,
    group_size: int = 6,
) -> list[list[int]]:
    """Build exact fixed-size global batches covering train_full pairs.

    Epoch 1 (hard_neighbors=None): groups multi-SKU clusters together alongside global SKUs.
    Epoch 2+ (hard_neighbors=(N_sku, 50)): packs each anchor SKU with up to (group_size-1)
      neighbors sampled from its FAISS Top-50 hardest neighbors in the same batch!
    """
    rng = random.Random(seed + epoch * 10007)
    sku_queues: dict[int, list[int]] = defaultdict(list)
    for i, r in enumerate(train_records):
        sku_queues[sku_to_idx[r["sku_id"]]].append(i)
    for q in sku_queues.values():
        rng.shuffle(q)

    active_skus = list(sku_queues.keys())
    rng.shuffle(active_skus)
    active_set = set(active_skus)

    # Map cluster -> active sku indices (for epoch 1 twin grouping)
    cl_to_skus: dict[str, list[int]] = defaultdict(list)
    for sid_str, sidx in sku_to_idx.items():
        if sidx in active_set:
            cl_to_skus[sku_to_cluster[sid_str]].append(sidx)

    global_bs = pairs_per_gpu * world_size
    batches: list[list[int]] = []
    cur: list[int] = []
    cur_skus: set[int] = set()
    used_ptr = 0

    def pop_sku(sidx: int) -> int | None:
        q = sku_queues.get(sidx)
        if not q:
            return None
        val = q.pop()
        if not q:
            active_set.discard(sidx)
        return val

    def flush():
        nonlocal cur, cur_skus
        batches.append(cur)
        cur = []
        cur_skus = set()

    target_batches = max_steps if max_steps > 0 else None

    while active_skus:
        if target_batches is not None and len(batches) >= target_batches:
            break
        # Find next active anchor
        while used_ptr < len(active_skus) and active_skus[used_ptr] not in active_set:
            used_ptr += 1
        if used_ptr >= len(active_skus):
            active_skus = list(active_set)
            if not active_skus:
                break
            rng.shuffle(active_skus)
            used_ptr = 0

        anchor = active_skus[used_ptr]
        used_ptr += 1
        if anchor not in active_set:
            continue
        rec_idx = pop_sku(anchor)
        if rec_idx is not None:
            cur.append(rec_idx)
            cur_skus.add(anchor)
            if len(cur) == global_bs:
                flush()
                if target_batches is not None and len(batches) >= target_batches:
                    break

        # Pull hard neighbors (same cluster in Epoch 1, Top-50 FAISS neighbors in Epoch 2+)
        if hard_neighbors is not None:
            nn_row = hard_neighbors[anchor]
            cand_nn = [int(x) for x in nn_row if int(x) in active_set and int(x) != anchor]
            if cand_nn:
                picked = rng.sample(cand_nn, min(group_size - 1, len(cand_nn)))
            else:
                picked = []
        else:
            # Find cluster of anchor safely via record
            cid = train_records[rec_idx]["cluster_id"] if rec_idx is not None else ""
            sibs = [s for s in cl_to_skus.get(cid, []) if s in active_set and s != anchor]
            picked = rng.sample(sibs, min(group_size - 1, len(sibs))) if sibs else []

        for nb in picked:
            nb_rec = pop_sku(nb)
            if nb_rec is not None:
                cur.append(nb_rec)
                cur_skus.add(nb)
                if len(cur) == global_bs:
                    flush()
                    if target_batches is not None and len(batches) >= target_batches:
                        break

    # Drop tiny tail batch so global batch size is strictly exact across ranks (no NCCL deadlock)
    return batches


def compute_stage1_loss(
    z_all: torch.Tensor,
    sku_all: torch.Tensor,
    temperature: float = 0.05,
    triplet_margin: float = 0.25,
    triplet_weight: float = 0.5,
) -> tuple[torch.Tensor, float, float]:
    """Multi-positive SupCon + Batch-Hard Margin Triplet over gathered (2*G_pairs, D)."""
    n = z_all.size(0)
    device = z_all.device
    sim = torch.matmul(z_all, z_all.T)  # (N, N)
    eye = torch.eye(n, dtype=torch.bool, device=device)
    same = (sku_all.unsqueeze(0) == sku_all.unsqueeze(1)) & (~eye)
    diff = sku_all.unsqueeze(0) != sku_all.unsqueeze(1)

    # Multi-positive SupCon (numerically stable log-softmax)
    logits = (sim / temperature).masked_fill(eye, -1e9)
    lmax = logits.max(dim=1, keepdim=True).values.detach()
    log_denom = torch.log(
        (torch.exp(logits - lmax) * (~eye).float()).sum(dim=1, keepdim=True).clamp(min=1e-9)
    )
    log_prob = (logits - lmax) - log_denom
    pos_cnt = same.sum(dim=1)
    valid_pos = pos_cnt > 0
    if valid_pos.any():
        l_sup = -(log_prob * same.float()).sum(dim=1)[valid_pos] / pos_cnt[valid_pos].float()
        l_sup = l_sup.mean()
    else:
        l_sup = z_all.sum() * 0.0

    # Batch-hard margin triplet on cosine distance d = 1 - sim
    dist_mat = 1.0 - sim
    if valid_pos.any() and diff.any():
        hard_pos = dist_mat.masked_fill(~same, -1e4).max(dim=1).values
        hard_neg = dist_mat.masked_fill(~diff, 1e4).min(dim=1).values
        has_both_pn = valid_pos & (diff.sum(dim=1) > 0)
        l_tri = F.relu(hard_pos[has_both_pn] - hard_neg[has_both_pn] + triplet_margin).mean()
    else:
        l_tri = z_all.sum() * 0.0

    total = l_sup + triplet_weight * l_tri
    return total, float(l_sup.item()), float(l_tri.item())


@torch.no_grad()
def extract_distributed_embeddings(
    prefix: FrozenPrefix,
    suffix_module: TrainableSuffix,
    data_dir: Path,
    records: list[dict],
    device: torch.device,
    rank: int,
    world_size: int,
    is_ddp: bool,
    batch_size: int = 128,
    num_workers: int = 8,
    sku_to_idx: dict[str, int] | None = None,
    tight_crop_catalog: bool = False,
    tight_crop_pad_frac: float = 0.03,
) -> tuple[np.ndarray, np.ndarray]:
    """Distributed BF16 feature extraction preserving exact record order."""
    suffix_module.eval()
    prefix.eval()
    emb_dim = int(suffix_module.post_layernorm.normalized_shape[0])
    # Strided shard by rank so each rank processes contiguous chunks
    local_indices = list(range(rank, len(records), world_size))
    local_recs = [records[i] for i in local_indices]
    ds = SingleImageDataset(
        data_dir, local_recs, sku_to_idx=sku_to_idx,
        tight_crop_catalog=tight_crop_catalog, tight_crop_pad_frac=tight_crop_pad_frac,
    )
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    embs = []
    labels = []
    for xb, yb, _ in dl:
        xb = xb.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = prefix(xb)
            z = suffix_module(h)
        embs.append(z.to(torch.float16).cpu().numpy())
        labels.append(yb.numpy())

    local_emb = np.concatenate(embs, axis=0) if embs else np.zeros((0, emb_dim), dtype=np.float16)
    local_lbl = np.concatenate(labels, axis=0) if labels else np.zeros((0,), dtype=np.int64)
    local_idx = np.asarray(local_indices, dtype=np.int64)

    if not is_ddp:
        out_emb = np.empty((len(records), emb_dim), dtype=np.float16)
        out_lbl = np.empty((len(records),), dtype=np.int64)
        out_emb[local_idx] = local_emb
        out_lbl[local_idx] = local_lbl
        return out_emb, out_lbl

    # Gather via CPU/NCCL object gather (small: 100k x D fp16 ~150-200 MB total)
    gathered_emb = [None] * world_size if is_main(rank) else None
    gathered_lbl = [None] * world_size if is_main(rank) else None
    gathered_idx = [None] * world_size if is_main(rank) else None
    dist.gather_object(local_emb, gathered_emb, dst=0)
    dist.gather_object(local_lbl, gathered_lbl, dst=0)
    dist.gather_object(local_idx, gathered_idx, dst=0)
    if is_main(rank):
        out_emb = np.empty((len(records), emb_dim), dtype=np.float16)
        out_lbl = np.empty((len(records),), dtype=np.int64)
        for e, l, idx in zip(gathered_emb, gathered_lbl, gathered_idx):
            out_emb[idx] = e
            out_lbl[idx] = l
        return out_emb, out_lbl
    return np.empty((0, emb_dim), dtype=np.float16), np.empty((0,), dtype=np.int64)


def mine_top50_neighbors(
    prefix: FrozenPrefix,
    suffix_module: TrainableSuffix,
    data_dir: Path,
    sorted_train_skus: list[str],
    cat_map: dict[str, dict],
    first_real_map: dict[str, dict],
    device: torch.device,
    rank: int,
    world_size: int,
    is_ddp: bool,
    k: int = 50,
    batch_size: int = 128,
    num_workers: int = 8,
    tight_crop_catalog: bool = False,
    tight_crop_pad_frac: float = 0.03,
) -> np.ndarray:
    """Extract 1 anchor embedding per train SKU and mine Top-K non-self neighbors via FAISS."""
    t0 = time.time()
    anchor_recs = [cat_map[sid] if sid in cat_map else first_real_map[sid] for sid in sorted_train_skus]
    emb_fp16, _ = extract_distributed_embeddings(
        prefix, suffix_module, data_dir, anchor_recs, device, rank, world_size, is_ddp,
        batch_size=batch_size, num_workers=num_workers,
        tight_crop_catalog=tight_crop_catalog, tight_crop_pad_frac=tight_crop_pad_frac,
    )
    n_skus = len(sorted_train_skus)
    neighbors = np.empty((n_skus, k), dtype=np.int32)
    if is_main(rank):
        xb = np.ascontiguousarray(emb_fp16.astype(np.float32))
        faiss.omp_set_num_threads(min(24, os.cpu_count() or 8))
        # Use IVF-Flat for fast exact-like mining if > 20k SKUs, else exact IndexFlatIP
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
    prefix: FrozenPrefix,
    suffix_module: TrainableSuffix,
    data_dir: Path,
    val_records: list[dict],
    gallery_records: list[dict],
    sku_meta: dict[str, dict],
    device: torch.device,
    rank: int,
    world_size: int,
    is_ddp: bool,
    batch_size: int = 128,
    num_workers: int = 8,
    chunk: int = 1024,
    tight_crop_catalog: bool = False,
    tight_crop_pad_frac: float = 0.03,
) -> dict:
    """Exact GPU chunked Top-5 retrieval evaluation on val_seen vs train_full catalog_white."""
    t0 = time.time()
    g_emb, _ = extract_distributed_embeddings(
        prefix, suffix_module, data_dir, gallery_records, device, rank, world_size, is_ddp,
        batch_size=batch_size, num_workers=num_workers,
        tight_crop_catalog=tight_crop_catalog, tight_crop_pad_frac=tight_crop_pad_frac,
    )
    q_emb, _ = extract_distributed_embeddings(
        prefix, suffix_module, data_dir, val_records, device, rank, world_size, is_ddp,
        batch_size=batch_size, num_workers=num_workers,
        tight_crop_catalog=False, tight_crop_pad_frac=tight_crop_pad_frac,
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


def verify_gradcache_parity(prefix, suffix, device, B_pairs=8, chunk=4):
    """Numerical parity check: h12-GradCache vs single-pass backward on unfrozen weights."""
    torch.manual_seed(0)
    x_a = torch.randn(B_pairs, 3, 384, 384, device=device)
    x_b = torch.randn(B_pairs, 3, 384, 384, device=device)
    sku_ids = torch.arange(B_pairs, device=device)
    x_all = torch.cat([x_a, x_b], dim=0)
    y_all = torch.cat([sku_ids, sku_ids], dim=0)

    # Direct single-pass backward
    suffix.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_ref = prefix(x_all)
        z_ref = suffix(h_ref)
        l_ref, _, _ = compute_stage1_loss(z_ref, y_all)
    l_ref.backward()
    g_ref = [p.grad.detach().float().clone() for p in suffix.parameters()]

    # h12-GradCache backward
    suffix.zero_grad(set_to_none=True)
    h_chunks, z_chunks = [], []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, x_all.size(0), chunk):
            h_c = prefix(x_all[i : i + chunk])
            h_chunks.append(h_c)
            z_chunks.append(suffix(h_c))
    z_leaf = torch.cat(z_chunks, dim=0).detach().requires_grad_(True)
    l_gc, _, _ = compute_stage1_loss(z_leaf, y_all)
    l_gc.backward()
    g_z = z_leaf.grad.detach()
    for ci, i in enumerate(range(0, x_all.size(0), chunk)):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z_c = suffix(h_chunks[ci])
            surr = (z_c.float() * g_z[i : i + chunk].float()).sum()
        surr.backward()
    g_gc = [p.grad.detach().float().clone() for p in suffix.parameters()]

    max_rel = 0.0
    max_abs = 0.0
    for gr, gg in zip(g_ref, g_gc):
        diff = (gr - gg).abs().max().item()
        denom = max(1e-6, gr.abs().max().item())
        max_abs = max(max_abs, diff)
        max_rel = max(max_rel, diff / denom)
    print(
        f"[GradCache Parity] loss_ref={l_ref.item():.6f} vs loss_gc={l_gc.item():.6f} | "
        f"max_abs={max_abs:.6f} max_rel={max_rel:.6f}",
        flush=True,
    )
    suffix.zero_grad(set_to_none=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("/datadrive/haoyu/VolDec/data/omnisku120k"))
    ap.add_argument("--backbone", default="/datadrive/haoyu/VolDec/models/siglip2-large-patch16-384")
    ap.add_argument("--out-dir", type=Path, default=Path("/datadrive/haoyu/VolDec/results/omnisku120k/checkpoints"))
    ap.add_argument("--metrics-dir", type=Path, default=Path("/datadrive/haoyu/VolDec/results/omnisku120k/metrics"))
    ap.add_argument("--split-layer", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--pairs-per-gpu", type=int, default=96)
    ap.add_argument("--gradcache-chunk", type=int, default=48)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--lr-backbone", type=float, default=4e-5)
    ap.add_argument("--lr-head", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--temperature", type=float, default=0.05)
    ap.add_argument("--triplet-margin", type=float, default=0.25)
    ap.add_argument("--triplet-weight", type=float, default=0.5)
    ap.add_argument("--photo-aug-prob", type=float, default=0.5)
    ap.add_argument("--tight-crop-catalog", action="store_true", help="Unify catalog preprocessing: tight_crop_catalog_padded -> LB-128")
    ap.add_argument("--tight-crop-pad-frac", type=float, default=0.03)
    ap.add_argument("--rot90-prob", type=float, default=0.0, help="Low-prob ±90 deg rotation aug on real crops")
    ap.add_argument("--wide-crop-prob", type=float, default=0.0, help="Low-prob moderate wide crop aug on real crops")
    ap.add_argument("--real-degrade-prob", type=float, default=0.0, help="One-sided low-res/blur/JPEG degradation prob strictly on real crops (NEVER catalog)")
    ap.add_argument("--max-steps", type=int, default=0, help="If >0, cap steps/epoch for smoke test")
    ap.add_argument("--val-limit", type=int, default=0, help="If >0, cap val_seen queries for smoke test")
    ap.add_argument("--mining-limit", type=int, default=0, help="If >0, cap mining SKUs for smoke test")
    ap.add_argument("--verify-gradcache", action="store_true")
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
            f"[Stage 1 DDP] world_size={world_size} epochs={args.epochs} "
            f"pairs/gpu={args.pairs_per_gpu} (global_pairs={args.pairs_per_gpu*world_size}, "
            f"global_imgs={2*args.pairs_per_gpu*world_size}) chunk={args.gradcache_chunk} "
            f"lr_bb={args.lr_backbone} lr_head={args.lr_head} split_layer={args.split_layer} "
            f"max_steps={args.max_steps} val_limit={args.val_limit}",
            flush=True,
        )

    # 1. Load zero-leakage index
    t_idx = time.time()
    idx = load_omnisku_index(args.data_dir)
    cat_map = idx.get_stage1_catalog_map()  # 51,051 train_full catalog anchors ONLY
    train_records = idx.get_stage1_train_records()  # 751,807 train_full real crops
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
            f"[Stage 1 DDP] Index loaded in {time.time()-t_idx:.1f}s | "
            f"train_skus={len(idx.sorted_train_skus):,} cat_anchors={len(cat_map):,} "
            f"train_pairs={len(train_records):,} val_seen={len(val_records):,} gallery={len(gallery_records):,}",
            flush=True,
        )

    # 2. Load SigLIP 2 (Base-384 or Large-384) with SDPA & split prefix/suffix
    full_vm = SiglipVisionModel.from_pretrained(
        args.backbone, local_files_only=True, attn_implementation="sdpa"
    )
    vm = full_vm.vision_model
    n_layers = len(vm.encoder.layers)
    hidden_dim = int(vm.config.hidden_size)
    assert 0 <= args.split_layer < n_layers, f"split_layer={args.split_layer} invalid for {n_layers}-layer backbone!"
    prefix = FrozenPrefix(vm, split_layer=args.split_layer).to(device).eval()
    suffix_raw = TrainableSuffix(vm, split_layer=args.split_layer).to(device)
    del full_vm, vm

    n_unfrozen = sum(p.numel() for p in suffix_raw.parameters() if p.requires_grad)
    if is_main(rank):
        print(
            f"[Stage 1 DDP] Backbone hidden={hidden_dim}, layers={n_layers}, split={args.split_layer} | "
            f"Unfrozen suffix params (layers {args.split_layer}..{n_layers-1} + norm + head): {n_unfrozen/1e6:.2f}M | "
            f"tight_crop_catalog={args.tight_crop_catalog} (pad={args.tight_crop_pad_frac}) "
            f"rot90={args.rot90_prob} wide_crop={args.wide_crop_prob} real_degrade={args.real_degrade_prob}",
            flush=True,
        )

    if args.verify_gradcache and is_main(rank):
        verify_gradcache_parity(prefix, suffix_raw, device, B_pairs=8, chunk=4)
    barrier(is_ddp)

    suffix_ddp = DDP(suffix_raw, device_ids=[local_rank], find_unused_parameters=False) if is_ddp else suffix_raw

    bb_params = list(suffix_raw.layers.parameters())
    hd_params = list(suffix_raw.post_layernorm.parameters()) + list(suffix_raw.head.parameters())
    opt = torch.optim.AdamW([
        {"params": bb_params, "lr": args.lr_backbone, "weight_decay": args.weight_decay},
        {"params": hd_params, "lr": args.lr_head, "weight_decay": args.weight_decay},
    ])

    est_steps_per_ep = args.max_steps if args.max_steps > 0 else max(1, len(train_records) // (args.pairs_per_gpu * world_size))
    total_steps = args.epochs * est_steps_per_ep
    warmup_steps = max(1, int(total_steps * args.warmup_frac))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.02, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    ds = Stage1PairDataset(
        args.data_dir, train_records, cat_map, sku_to_idx,
        is_train=True, photo_aug_prob=args.photo_aug_prob,
        tight_crop_catalog=args.tight_crop_catalog,
        tight_crop_pad_frac=args.tight_crop_pad_frac,
        rot90_prob=args.rot90_prob,
        wide_crop_prob=args.wide_crop_prob,
        real_degrade_prob=args.real_degrade_prob,
    )

    best_r1 = -1.0
    history = []
    global_step = 0
    hard_neighbors = None
    t_start = time.time()

    for ep in range(1, args.epochs + 1):
        # Epoch 2-3: mine Top-50 hard negative neighbors using current backbone
        if ep >= 2:
            if is_main(rank):
                print(f"\n[Stage 1 DDP] === Epoch {ep}: Mining Top-50 Hard Neighbors ===", flush=True)
            mine_skus = idx.sorted_train_skus[: args.mining_limit] if args.mining_limit > 0 else idx.sorted_train_skus
            mined = mine_top50_neighbors(
                prefix, suffix_raw, args.data_dir, mine_skus, cat_map, first_real_map,
                device, rank, world_size, is_ddp, k=50, batch_size=128, num_workers=args.num_workers,
                tight_crop_catalog=args.tight_crop_catalog, tight_crop_pad_frac=args.tight_crop_pad_frac,
            )
            if args.mining_limit > 0:
                # Pad remaining rows with simple fallback for smoke test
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
        # Slice each global batch equally across ranks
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
            x_local = torch.cat([xa, xb], dim=0)  # (2*P, 3, 384, 384)
            n_local = x_local.size(0)
            chunk = args.gradcache_chunk

            # Pass 1: cache h12 + compute detached embeddings with no_grad()
            h12_chunks = []
            z_chunks = []
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for i in range(0, n_local, chunk):
                    hc = prefix(x_local[i : i + chunk])
                    h12_chunks.append(hc)
                    z_chunks.append(suffix_raw(hc))
            z_local_det = torch.cat(z_chunks, dim=0)  # (2*P, 1024) fp32

            # Gather across DDP ranks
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
            # Scale by world_size so DDP's 1/world_size grad average equals exact full-batch gradient
            (loss * float(world_size)).backward()
            g_local = z_leaf.grad.detach()

            # Pass 2: replay h12 chunks through DDP suffix WITHOUT gradient checkpointing
            opt.zero_grad(set_to_none=True)
            n_chunks = len(h12_chunks)
            for ci, i in enumerate(range(0, n_local, chunk)):
                is_last = (ci == n_chunks - 1)
                ctx = suffix_ddp.no_sync() if (is_ddp and not is_last) else torch.enable_grad()
                with ctx:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        z_c = suffix_ddp(h12_chunks[ci])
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
            print(f"\n[Stage 1 DDP] Ep {ep} train done in {ep_sec/60:.1f} min | peak_vram={peak_gb:.2f} GB | running val_seen...", flush=True)

        val_m = evaluate_val_seen(
            prefix, suffix_raw, args.data_dir, val_records, gallery_records, sku_meta,
            device, rank, world_size, is_ddp, batch_size=128, num_workers=args.num_workers,
            tight_crop_catalog=args.tight_crop_catalog, tight_crop_pad_frac=args.tight_crop_pad_frac,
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
                "hidden_dim": hidden_dim,
                "n_layers": n_layers,
                "tight_crop_catalog": args.tight_crop_catalog,
                "tight_crop_pad_frac": args.tight_crop_pad_frac,
                "real_degrade_prob": args.real_degrade_prob,
                "rot90_prob": args.rot90_prob,
                "wide_crop_prob": args.wide_crop_prob,
                "backbone": args.backbone,
                "epoch": ep,
                "val_seen_metrics": val_m,
                "history": history,
                "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            }
            latest_p = args.out_dir / "stage1_latest.pt"
            tmp_p = args.out_dir / "stage1_latest.pt.tmp"
            torch.save(ckpt_payload, tmp_p)
            os.replace(tmp_p, latest_p)

            cur_r1 = float(val_m["overall"]["R@1"])
            if cur_r1 > best_r1:
                best_r1 = cur_r1
                best_p = args.out_dir / "stage1_best.pt"
                tmp_b = args.out_dir / "stage1_best.pt.tmp"
                torch.save(ckpt_payload, tmp_b)
                os.replace(tmp_b, best_p)
                print(f"  [Checkpoint] NEW BEST stage1_best.pt (ep={ep}, val_seen R@1={best_r1:.2f}%, keys={len(unfrozen)})", flush=True)
            else:
                print(f"  [Checkpoint] Updated stage1_latest.pt (ep={ep}, val_seen R@1={cur_r1:.2f}%, best={best_r1:.2f}%)", flush=True)

            (args.metrics_dir / "stage1_history.json").write_text(
                json.dumps({"best_val_seen_r1": best_r1, "history": history, "total_sec": round(time.time() - t_start, 1)}, indent=2),
                encoding="utf-8",
            )
        barrier(is_ddp)

    if is_main(rank):
        print(f"\n[Stage 1 DDP] COMPLETE in {(time.time()-t_start)/60:.1f} min | Best val_seen R@1={best_r1:.2f}%", flush=True)
    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
