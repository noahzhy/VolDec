"""Stage 2 Prep (1/2): Extract flavor_boxes via frozen SigLIP 2-Large-384 and merge causal_boxes_catalog.json.

Memory-safe cluster streaming (< 300 MB RAM):
  - Strictly processes ONLY the 34,120 catalog_white anchors in stage2_twin_skus.json.
  - Twin clusters (25,590 SKUs across 8,792 clusters) are sorted and streamed contiguously;
    each cluster's normalized 24x24x1024 patch tensors are released immediately after computing
    within-cluster pairwise cosine differences.
  - Easy singletons (8,530 SKUs) get flavor_boxes = [].
  - Merges with spec_boxes_cache.json (IoU >= 0.7 dedup -> union_boxes) and writes
    data/omnisku120k/causal_boxes_catalog.json with strict zero-leakage assertions.
"""

import argparse
from collections import defaultdict
import json
import os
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
from scripts.extract_causal_boxes import _dedup_boxes, _extract_flavor_boxes_from_diff_map, _pick_free_cuda
from voldec.data.omnisku_index import TarShardReader, crop_content_box, load_omnisku_index
from voldec.data.transforms import make_normalize, tight_crop_catalog


class CatalogPatchDataset(Dataset):
    def __init__(self, data_dir: Path, records: list[tuple[str, str, dict]]):
        self.reader = TarShardReader(data_dir)
        self.records = records
        self.norm = make_normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int):
        cid, sid, rec = self.records[idx]
        im_384 = self.reader.read_rec(rec)
        im_body, _ = crop_content_box(im_384, rec["content_box"])
        im_tight = tight_crop_catalog(im_body)
        x = self.norm(im_tight.resize((384, 384), Image.BICUBIC))
        return x, cid, sid


def flush_cluster(feats_list: list[torch.Tensor], sids_list: list[str], flavor_by_sku: dict) -> bool:
    """Compute within-cluster mean pairwise (1 - cos) map on GPU and extract sparse flavor boxes."""
    m = len(sids_list)
    if m < 2:
        for sid in sids_list:
            flavor_by_sku[sid] = []
        return False
    # Stack (M, 576, 1024) on GPU
    F_cl = torch.stack(feats_list, dim=0)  # already L2-normalized per patch
    any_hit = False
    for i, sid in enumerate(sids_list):
        # Compute mean cosine similarity vs all siblings j != i
        others = torch.cat([F_cl[:i], F_cl[i + 1 :]], dim=0)  # (M-1, 576, 1024)
        cos = (others * F_cl[i : i + 1]).sum(dim=-1)  # (M-1, 576)
        diff_map = (1.0 - cos).mean(dim=0).float().cpu().numpy().reshape(24, 24)
        fboxes = _extract_flavor_boxes_from_diff_map(diff_map, grid=24, max_boxes=3, max_area=0.25)
        flavor_by_sku[sid] = fboxes
        if fboxes:
            any_hit = True
    return any_hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("/datadrive/haoyu/VolDec/data/omnisku120k"))
    ap.add_argument("--backbone", default="/datadrive/haoyu/VolDec/models/siglip2-large-patch16-384")
    ap.add_argument("--spec-cache", type=Path, default=Path("/datadrive/haoyu/VolDec/data/omnisku120k/spec_boxes_cache.json"))
    ap.add_argument("--out", type=Path, default=Path("/datadrive/haoyu/VolDec/data/omnisku120k/causal_boxes_catalog.json"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--limit-clusters", type=int, default=0, help="If >0, smoke-test first N twin clusters only")
    args = ap.parse_args()

    t0 = time.time()
    idx = load_omnisku_index(args.data_dir)
    cat_map = idx.get_stage2_catalog_map()  # STRICT 34,120 train_full catalog_white anchors
    forbidden = idx.test_unseen_skus | idx.test_coldstart_skus

    spec_raw = json.loads(args.spec_cache.read_text(encoding="utf-8"))
    spec_boxes = spec_raw["spec_boxes"] if "spec_boxes" in spec_raw else spec_raw
    if args.limit_clusters == 0:
        assert set(spec_boxes.keys()) == idx.stage2_sku_set, (
            f"spec_boxes_cache key mismatch: {len(spec_boxes)} vs {len(idx.stage2_sku_set)}"
        )

    # Group Stage 2 twin clusters (>=2 SKUs)
    by_cl: dict[str, list[str]] = defaultdict(list)
    for sid, meta in idx.stage2_twin_skus.items():
        by_cl[meta["cluster_id"]].append(sid)
    twin_cids = sorted(cid for cid, sids in by_cl.items() if len(sids) >= 2)
    if args.limit_clusters > 0:
        twin_cids = twin_cids[: args.limit_clusters]
    twin_expected = {cid: len(by_cl[cid]) for cid in twin_cids}

    ordered_records = []
    for cid in twin_cids:
        for sid in sorted(by_cl[cid]):
            ordered_records.append((cid, sid, cat_map[sid]))

    print(
        f"[FlavorBoxes] Streaming {len(ordered_records):,} twin SKUs across {len(twin_cids):,} clusters "
        f"(bs={args.batch_size}, 0 real/test)",
        flush=True,
    )

    dev = _pick_free_cuda() if args.device == "auto" else torch.device(args.device)
    print(f"[FlavorBoxes] Loading frozen SigLIP 2-Large-384 on {dev}...", flush=True)
    vm = SiglipVisionModel.from_pretrained(
        args.backbone, local_files_only=True, attn_implementation="sdpa"
    ).to(dev).eval()

    ds = CatalogPatchDataset(args.data_dir, ordered_records)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    flavor_by_sku: dict[str, list[list[float]]] = {}
    pending_feats: dict[str, list[torch.Tensor]] = defaultdict(list)
    pending_sids: dict[str, list[str]] = defaultdict(list)
    cl_covered = 0
    cl_done = 0

    with torch.inference_mode():
        for step, (xb, cids, sids) in enumerate(dl, start=1):
            xb = xb.to(dev, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = vm(pixel_values=xb).last_hidden_state  # (B, 576, 1024)
            out = F.normalize(out.to(torch.float16), dim=-1)
            for i in range(out.size(0)):
                cid = cids[i]
                sid = sids[i]
                pending_feats[cid].append(out[i])
                pending_sids[cid].append(sid)
                if len(pending_sids[cid]) == twin_expected[cid]:
                    hit = flush_cluster(pending_feats.pop(cid), pending_sids.pop(cid), flavor_by_sku)
                    cl_done += 1
                    if hit:
                        cl_covered += 1
            if step % 20 == 0 or step == len(dl):
                print(
                    f"  [FlavorBoxes] step {step:4d}/{len(dl)} | clusters={cl_done:,}/{len(twin_cids):,} "
                    f"covered={cl_covered:,} ({100.0*cl_covered/max(1,cl_done):.1f}%) pending={len(pending_sids)} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    assert len(pending_sids) == 0, f"Unflushed clusters remain: {len(pending_sids)}"
    del vm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Merge spec_boxes + flavor_boxes -> union_boxes (IoU >= 0.7 dedup)
    target_skus = (
        sorted(flavor_by_sku.keys())
        if args.limit_clusters > 0
        else sorted(idx.stage2_sku_set)
    )
    payload_boxes = {}
    n_spec = n_flav = n_union = 0
    n_mt_spec = n_mt_tot = 0
    n_fl_box = n_fl_tot = 0

    for sid in target_skus:
        sb = spec_boxes.get(sid, [])
        fb = flavor_by_sku.get(sid, [])
        ub = _dedup_boxes(list(sb) + list(fb), iou_thr=0.7)
        if sb:
            n_spec += 1
        if fb:
            n_flav += 1
        if ub:
            n_union += 1
        st = idx.stage2_twin_skus[sid]["subtype"]
        if st == "type_microtext":
            n_mt_tot += 1
            if sb:
                n_mt_spec += 1
        if st == "flavor":
            n_fl_tot += 1
            if fb:
                n_fl_box += 1
        payload_boxes[sid] = {
            "spec_boxes": sb,
            "flavor_boxes": fb,
            "union_boxes": ub,
        }

    # Strict zero-leakage assertions
    out_keys = set(payload_boxes.keys())
    if args.limit_clusters == 0:
        assert out_keys == idx.stage2_sku_set, "causal_boxes_catalog keys != stage2_twin_skus!"
    assert out_keys.issubset(idx.sorted_train_set), "causal_boxes_catalog leaked non-train SKU!"
    assert out_keys.isdisjoint(forbidden), "causal_boxes_catalog leaked test SKU!"

    meta = {
        "source": "omnisku120k catalog_white ONLY (stage2_twin_skus whitelist, 0 real/test)",
        "coord_space": "tight_crop_catalog(content_box) normalized [x0, y0, x1, y1] in [0,1]",
        "n_skus": len(payload_boxes),
        "n_twin_clusters": len(twin_cids),
        "twin_cluster_flavor_coverage": cl_covered,
        "twin_cluster_flavor_coverage_pct": round(100.0 * cl_covered / max(1, len(twin_cids)), 2),
        "n_spec_skus": n_spec,
        "n_flavor_skus": n_flav,
        "n_union_skus": n_union,
        "mt_spec_coverage": f"{n_mt_spec}/{n_mt_tot}",
        "flavor_slice_box_coverage": f"{n_fl_box}/{n_fl_tot}",
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.out.with_suffix(".json.tmp")
    tmp_out.write_text(json.dumps({"meta": meta, "boxes": payload_boxes}), encoding="utf-8")
    os.replace(tmp_out, args.out)
    print(f"[FlavorBoxes] DONE -> {args.out} ({args.out.stat().st_size/1024/1024:.2f} MB)", flush=True)
    print(f"[FlavorBoxes] Coverage: {json.dumps(meta, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
