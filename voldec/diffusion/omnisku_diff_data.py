"""Zero-leakage split builder and TRUE geometrically-registered 384x384 dataset
for OmniSKU-120K Catalog-to-Shelf Diffusion training.

Design invariants (matching tranSynthPOSM/train_diffusion_v3.py:RegisteredCrops):
  - Strictly uses ONLY `train_full` `has_both` SKUs (subset of `sorted_train_skus.json`).
  - Excludes ALL `scene_id`s appearing in `val_seen`, `test_unseen_clusters`, or `test_coldstart`.
  - Cluster-disjoint AND scene-disjoint train vs dev splits.
  - Perspective-warps foreground-segmented catalog onto the exact registered real-crop quad.
  - `target` is 100% PURE UNTOUCHED real photo (zero stamping/ghosting!).
  - `mask=255` is the visible registered product surface (occlusions/high-residual excluded).
  - `condition = where(mask, warped_catalog_lit, target)` shares real background context outside mask.
  - Pure RGB throughout (NO BGR swap). Always calls crop_content_box() first.
"""

from __future__ import annotations

import argparse
from collections import Counter, OrderedDict, defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voldec.data.omnisku_index import TarShardReader, crop_content_box, load_omnisku_index
from voldec.diffusion.sim_compose import segment_white_bg_foreground


def _sha256_keys(keys: list[str]) -> str:
    h = hashlib.sha256()
    for k in sorted(keys):
        h.update(k.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def build_omnisku_diffusion_splits(
    data_dir: str | Path,
    dev_skus_target: int = 1000,
    seed: int = 42,
    audit_out: str | Path | None = None,
) -> dict:
    """Build deterministic cluster-disjoint & scene-disjoint candidate train/dev splits."""
    data_dir = Path(data_dir)
    idx = load_omnisku_index(data_dir)
    cat_map = idx.get_stage1_catalog_map()  # 51,051 train_full SKUs with catalog_white

    forbidden_skus = idx.test_unseen_skus | idx.test_coldstart_skus
    forbidden_scenes = {
        r["scene_id"]
        for sp in ("val_seen", "test_unseen_clusters", "test_coldstart")
        for r in idx.splits[sp]
        if r.get("scene_id")
    }

    raw_train = idx.get_stage1_train_records()
    has_both_all = [r for r in raw_train if r["sku_id"] in cat_map]
    candidates = [
        r
        for r in has_both_all
        if (not r.get("scene_id") or r["scene_id"] not in forbidden_scenes)
    ]
    n_dropped_forbidden_scene = len(has_both_all) - len(candidates)

    by_cluster: dict[str, list[dict]] = defaultdict(list)
    for r in candidates:
        by_cluster[r["cluster_id"]].append(r)

    cluster_ids = sorted(by_cluster.keys())
    rng = random.Random(seed)
    rng.shuffle(cluster_ids)

    dev_clusters: set[str] = set()
    dev_skus: set[str] = set()
    dev_recs: list[dict] = []
    for cid in cluster_ids:
        if len(dev_skus) >= dev_skus_target:
            break
        recs = by_cluster[cid]
        dev_clusters.add(cid)
        dev_recs.extend(recs)
        for r in recs:
            dev_skus.add(r["sku_id"])

    dev_scenes = {r["scene_id"] for r in dev_recs if r.get("scene_id")}

    train_recs: list[dict] = []
    n_dropped_dev_scene = 0
    for cid in cluster_ids:
        if cid in dev_clusters:
            continue
        for r in by_cluster[cid]:
            sc = r.get("scene_id")
            if sc and sc in dev_scenes:
                n_dropped_dev_scene += 1
                continue
            train_recs.append(r)

    train_skus = {r["sku_id"] for r in train_recs}
    train_clusters = {r["cluster_id"] for r in train_recs}
    train_scenes = {r["scene_id"] for r in train_recs if r.get("scene_id")}

    assert train_skus.isdisjoint(dev_skus), "LEAK: train_skus overlaps dev_skus!"
    assert train_clusters.isdisjoint(dev_clusters), "LEAK: train_clusters overlaps dev_clusters!"
    assert train_scenes.isdisjoint(dev_scenes), "LEAK: train_scenes overlaps dev_scenes!"
    assert (train_skus | dev_skus).isdisjoint(forbidden_skus), "LEAK: test SKU in diffusion split!"
    assert (train_scenes | dev_scenes).isdisjoint(forbidden_scenes), "LEAK: forbidden scene in diffusion split!"

    train_sha = _sha256_keys([r["sample_key"] for r in train_recs])
    dev_sha = _sha256_keys([r["sample_key"] for r in dev_recs])
    split_sha = hashlib.sha256(f"{seed}|{train_sha}|{dev_sha}".encode("utf-8")).hexdigest()

    audit = {
        "data_dir": str(data_dir),
        "seed": seed,
        "dev_skus_target": dev_skus_target,
        "n_catalog_train_skus": len(cat_map),
        "n_has_both_raw_pairs": len(has_both_all),
        "n_forbidden_scenes": len(forbidden_scenes),
        "n_dropped_forbidden_scene_pairs": n_dropped_forbidden_scene,
        "n_dropped_dev_scene_pairs": n_dropped_dev_scene,
        "n_train_pairs": len(train_recs),
        "n_train_skus": len(train_skus),
        "n_train_clusters": len(train_clusters),
        "n_train_scenes": len(train_scenes),
        "n_dev_pairs": len(dev_recs),
        "n_dev_skus": len(dev_skus),
        "n_dev_clusters": len(dev_clusters),
        "n_dev_scenes": len(dev_scenes),
        "train_keys_sha256": train_sha,
        "dev_keys_sha256": dev_sha,
        "split_sha256": split_sha,
        "zero_leakage_checks": {
            "train_dev_sku_disjoint": True,
            "train_dev_cluster_disjoint": True,
            "train_dev_scene_disjoint": True,
            "test_sku_overlap": 0,
            "forbidden_scene_overlap": 0,
        },
    }
    if audit_out is not None:
        out_p = Path(audit_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    return {"cat_map": cat_map, "train": train_recs, "dev": dev_recs, "audit": audit}


def load_registered_diffusion_splits(
    data_dir: str | Path,
    reg_jsonl: str | Path,
    audit_out: str | Path | None = None,
) -> dict:
    """Load RootSIFT+RANSAC verified registered pairs JSONL with hard zero-leakage assertions."""
    data_dir = Path(data_dir)
    reg_jsonl = Path(reg_jsonl)
    if not reg_jsonl.exists():
        raise FileNotFoundError(f"Registered pairs JSONL not found: {reg_jsonl}")

    idx = load_omnisku_index(data_dir)
    cat_map = idx.get_stage1_catalog_map()
    forbidden_skus = idx.test_unseen_skus | idx.test_coldstart_skus
    forbidden_scenes = {
        r["scene_id"]
        for sp in ("val_seen", "test_unseen_clusters", "test_coldstart")
        for r in idx.splits[sp]
        if r.get("scene_id")
    }

    train_recs: list[dict] = []
    dev_recs: list[dict] = []
    with reg_jsonl.open("r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            r = json.loads(ln)
            if r["split"] == "train":
                train_recs.append(r)
            elif r["split"] == "dev":
                dev_recs.append(r)
            else:
                raise ValueError(f"Invalid split in {reg_jsonl}: {r['split']}")

    assert len(train_recs) > 0 and len(dev_recs) > 0, "Empty train or dev registered split!"

    train_skus = {r["sku_id"] for r in train_recs}
    dev_skus = {r["sku_id"] for r in dev_recs}
    train_clusters = {r["cluster_id"] for r in train_recs}
    dev_clusters = {r["cluster_id"] for r in dev_recs}
    train_scenes = {r["scene_id"] for r in train_recs if r.get("scene_id")}
    dev_scenes = {r["scene_id"] for r in dev_recs if r.get("scene_id")}

    assert train_skus.isdisjoint(dev_skus), "LEAK: train_skus overlaps dev_skus!"
    assert train_clusters.isdisjoint(dev_clusters), "LEAK: train_clusters overlaps dev_clusters!"
    assert train_scenes.isdisjoint(dev_scenes), "LEAK: train_scenes overlaps dev_scenes!"
    assert (train_skus | dev_skus).isdisjoint(forbidden_skus), "LEAK: test SKU in registered split!"
    assert (train_scenes | dev_scenes).isdisjoint(forbidden_scenes), "LEAK: forbidden scene in registered split!"
    assert (train_skus | dev_skus).issubset(set(cat_map.keys())), "LEAK: SKU missing from stage1 train catalog!"

    train_sha = _sha256_keys([r["sample_key"] for r in train_recs])
    dev_sha = _sha256_keys([r["sample_key"] for r in dev_recs])
    split_sha = hashlib.sha256(f"reg|{train_sha}|{dev_sha}".encode("utf-8")).hexdigest()

    audit = {
        "data_dir": str(data_dir),
        "reg_jsonl": str(reg_jsonl),
        "n_train_pairs": len(train_recs),
        "n_train_skus": len(train_skus),
        "n_train_clusters": len(train_clusters),
        "n_train_scenes": len(train_scenes),
        "n_dev_pairs": len(dev_recs),
        "n_dev_skus": len(dev_skus),
        "n_dev_clusters": len(dev_clusters),
        "n_dev_scenes": len(dev_scenes),
        "train_keys_sha256": train_sha,
        "dev_keys_sha256": dev_sha,
        "split_sha256": split_sha,
        "zero_leakage_checks": {
            "train_dev_sku_disjoint": True,
            "train_dev_cluster_disjoint": True,
            "train_dev_scene_disjoint": True,
            "test_sku_overlap": 0,
            "forbidden_scene_overlap": 0,
        },
    }
    if audit_out is not None:
        out_p = Path(audit_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    return {"cat_map": cat_map, "train": train_recs, "dev": dev_recs, "audit": audit}


def compute_sku_sampling_probs(records: list[dict], power: float = -0.6) -> np.ndarray:
    """Compute SKU-balanced sampling weights matching tranSynthPOSM & train_diffusion_384.py."""
    counts = Counter(r["sku_id"] for r in records)
    probs = np.array([counts[r["sku_id"]] ** power for r in records], dtype=np.float64)
    probs /= probs.sum()
    return probs


class OmniSKUDiffusionPairDataset(Dataset):
    """Native-resolution RGB perspective-registered (condition, pure_real_target, surface_mask) dataset."""

    def __init__(
        self,
        data_dir: str | Path,
        records: list[dict],
        cat_map: dict[str, dict],
        indices: np.ndarray,
        size: int = 384,
        training: bool = True,
        cat_cache_max: int = 512,
        return_preview: bool = False,
    ):
        self.data_dir = Path(data_dir)
        self.records = records
        self.cat_map = cat_map
        self.indices = np.asarray(indices, dtype=np.int64)
        self.size = int(size)
        self.training = bool(training)
        self.cat_cache_max = int(cat_cache_max)
        self.return_preview = bool(return_preview)
        self._reader: TarShardReader | None = None
        self._cat_cache: OrderedDict[str, tuple[np.ndarray, np.ndarray]] = OrderedDict()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_reader"] = None
        state["_cat_cache"] = OrderedDict()
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._reader = None
        self._cat_cache = OrderedDict()

    def _get_reader(self) -> TarShardReader:
        if self._reader is None:
            self._reader = TarShardReader(self.data_dir)
        return self._reader

    def _get_catalog_fg(self, sku_id: str) -> tuple[np.ndarray, np.ndarray]:
        hit = self._cat_cache.get(sku_id)
        if hit is not None:
            self._cat_cache.move_to_end(sku_id)
            return hit
        c_rec = self.cat_map[sku_id]
        cat_384 = self._get_reader().read_rec(c_rec)
        cat_body, _ = crop_content_box(cat_384, c_rec["content_box"])
        cat_rgb, cat_alpha = segment_white_bg_foreground(cat_body)
        val = (cat_rgb, cat_alpha)
        self._cat_cache[sku_id] = val
        if len(self._cat_cache) > self.cat_cache_max:
            self._cat_cache.popitem(last=False)
        return val

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, pos: int):
        rec = self.records[int(self.indices[pos])]
        sid = rec["sku_id"]
        cat_rgb, cat_alpha = self._get_catalog_fg(sid)
        ch, cw = cat_rgb.shape[:2]

        real_384 = self._get_reader().read_rec(rec)
        real_body, _ = crop_content_box(real_384, rec["content_box"])
        real_rgb = np.asarray(real_body, dtype=np.uint8)
        rh, rw = real_rgb.shape[:2]

        # 1. Fit real crop onto square (size, size) canvas preserving aspect ratio
        sz = self.size
        scale = sz / float(max(rw, rh))
        nrw = max(8, int(round(rw * scale)))
        nrh = max(8, int(round(rh * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        real_r = cv2.resize(real_rgb, (nrw, nrh), interpolation=interp)
        bg_color = np.median(real_r.reshape(-1, 3), axis=0).astype(np.uint8)
        real_canvas = np.full((sz, sz, 3), bg_color, dtype=np.uint8)
        ox = (sz - nrw) // 2
        oy = (sz - nrh) // 2
        real_canvas[oy : oy + nrh, ox : ox + nrw] = real_r
        valid_region = np.zeros((sz, sz), dtype=np.uint8)
        valid_region[oy : oy + nrh, ox : ox + nrw] = 255

        # 2. Perspective-warp segmented catalog RGBA onto exact registered real quad
        cat_rgba = np.dstack([cat_rgb, np.clip(cat_alpha * 255.0, 0.0, 255.0).astype(np.uint8)])
        quad = np.asarray(rec["quad"], dtype=np.float32).reshape(4, 2)
        src_pts = np.float32([[0.0, 0.0], [cw, 0.0], [cw, ch], [0.0, ch]])
        dst_pts = np.stack([ox + quad[:, 0] * nrw, oy + quad[:, 1] * nrh], axis=1).astype(np.float32)
        mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warp = cv2.warpPerspective(
            cat_rgba,
            mat,
            (sz, sz),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )

        # 3. Photometric gain & slight optical blur matching tranSynthPOSM/train_diffusion_v3.py
        gain = np.asarray(rec["gain"], dtype=np.float32)
        if self.training:
            gain = gain * float(np.random.uniform(0.86, 1.12))
            sigma = float(np.random.uniform(0.25, 1.30))
        else:
            sigma = 0.70
        source = cv2.GaussianBlur(
            np.clip(warp[:, :, :3].astype(np.float32) * gain[None, None, :], 0.0, 255.0).astype(np.uint8),
            (5, 5),
            sigma,
        )

        # 4. Visible registered product surface mask (excluding edges, padding, and occlusions)
        raw_alpha = cv2.erode(warp[:, :, 3], np.ones((3, 3), np.uint8))
        raw_alpha[valid_region == 0] = 0
        alpha = raw_alpha.copy()
        diff = cv2.absdiff(
            cv2.GaussianBlur(real_canvas, (11, 11), 3.0),
            cv2.GaussianBlur(source, (11, 11), 3.0),
        ).mean(axis=2)
        alpha[diff > 85.0] = 0

        if (alpha > 127).mean() < 0.015:
            alpha = raw_alpha
        if (alpha > 127).mean() < 0.005:
            alpha = valid_region

        mask = (alpha > 127).astype(np.uint8) * 255
        # Outside the supervised product surface, BOTH sides share the exact real context!
        # target stays 100% PURE UNTOUCHED REAL PHOTO!
        condition = np.where(mask[:, :, None] > 127, source, real_canvas)
        target = real_canvas

        x = torch.from_numpy(condition.copy()).permute(2, 0, 1).float() / 127.5 - 1.0
        y = torch.from_numpy(target.copy()).permute(2, 0, 1).float() / 127.5 - 1.0
        m = torch.from_numpy(mask).unsqueeze(0).float() / 255.0
        if self.return_preview:
            return x, y, m, cat_rgb, condition, target, mask, rec
        return x, y, m


def _render_sanity_preview(samples: list[tuple], out_path: Path, cell: int = 240):
    pad = 8
    headers = [
        "Catalog FG",
        "Condition (Warped in Real)",
        "Target (100% Pure Real)",
        "Surface Mask (255=Sup)",
        "50/50 Overlay (Align Check)",
    ]
    w = 210 + len(headers) * (cell + pad) + 12
    h = 36 + len(samples) * (cell + pad) + 12
    canvas = Image.new("RGB", (w, h), (248, 249, 252))
    draw = ImageDraw.Draw(canvas)
    for ci, txt in enumerate(headers):
        draw.text((216 + ci * (cell + pad), 10), txt, fill=(20, 40, 80))

    for ri, (cat_rgb, cond, tgt, mask, rec) in enumerate(samples):
        y0 = 36 + ri * (cell + pad)
        info = (
            f"sku: {rec['sku_id']}\n"
            f"split: {rec['split']}\n"
            f"type: {rec['cluster_type']}\n"
            f"score: {rec['score']:.3f} | inl: {rec['inliers']}\n"
            f"corr: {rec['corr']:.3f}\n"
            f"mask_mean: {float(mask.mean())/255.0:.3f}\n"
            f"orig: {rec['orig_w']}x{rec['orig_h']}"
        )
        draw.text((8, y0 + 18), info, fill=(25, 25, 30))
        m_f = (mask[:, :, None] > 127).astype(np.float32)
        overlay = np.clip(
            m_f * (0.5 * cond.astype(np.float32) + 0.5 * tgt.astype(np.float32))
            + (1.0 - m_f) * tgt.astype(np.float32),
            0,
            255,
        ).astype(np.uint8)
        panels = [
            Image.fromarray(cat_rgb),
            Image.fromarray(cond),
            Image.fromarray(tgt),
            Image.fromarray(mask, mode="L").convert("RGB"),
            Image.fromarray(overlay),
        ]
        for ci, im in enumerate(panels):
            im_c = im.copy()
            im_c.thumbnail((cell, cell), Image.BICUBIC)
            tile = Image.new("RGB", (cell, cell), (255, 255, 255))
            tile.paste(im_c, ((cell - im_c.width) // 2, (cell - im_c.height) // 2))
            x0 = 210 + ci * (cell + pad)
            canvas.paste(tile, (x0, y0))
            draw.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1], outline=(185, 190, 200), width=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)


def main():
    ap = argparse.ArgumentParser(description="Self-test registered OmniSKU-120K diffusion dataset")
    ap.add_argument("--data-dir", type=Path, default=Path("/datadrive/haoyu/VolDec/data/omnisku120k"))
    ap.add_argument("--reg-jsonl", type=Path, required=True)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-preview", type=int, default=8)
    ap.add_argument("--audit-out", type=Path, default=None)
    ap.add_argument("--preview-out", type=Path, default=None)
    args = ap.parse_args()

    bundle = load_registered_diffusion_splits(args.data_dir, args.reg_jsonl, audit_out=args.audit_out)
    print(json.dumps(bundle["audit"], indent=2), flush=True)

    pool_recs = bundle["train"]
    by_sku_type: dict[str, list[int]] = defaultdict(list)
    seen_skus = set()
    for i, r in enumerate(pool_recs):
        if r["sku_id"] in seen_skus:
            continue
        if len(by_sku_type[r["cluster_type"]]) < 6:
            by_sku_type[r["cluster_type"]].append(i)
            seen_skus.add(r["sku_id"])

    picked: list[int] = []
    for round_i in range(6):
        for ct in sorted(by_sku_type.keys()):
            if round_i < len(by_sku_type[ct]):
                picked.append(by_sku_type[ct][round_i])
    picked = picked[: args.n_preview]

    ds = OmniSKUDiffusionPairDataset(
        args.data_dir,
        pool_recs,
        bundle["cat_map"],
        np.array(picked, dtype=np.int64),
        size=args.size,
        training=False,
        return_preview=True,
    )
    previews = []
    for i in range(len(ds)):
        x, y, m, cat_rgb, cond, tgt, mask, rec = ds[i]
        assert x.shape == (3, args.size, args.size)
        assert y.shape == (3, args.size, args.size)
        assert m.shape == (1, args.size, args.size)
        assert torch.isfinite(x).all() and torch.isfinite(y).all() and torch.isfinite(m).all()
        assert float(m.mean()) > 0.0
        # Verify outside mask, condition == target EXACTLY (and target is never stamped!)
        outside = (mask == 0)
        if outside.any():
            assert np.array_equal(cond[outside], tgt[outside]), "Condition must match pure real target outside mask!"
        print(
            f"[sample {i}] sku={rec['sku_id']} type={rec['cluster_type']} "
            f"score={rec['score']:.3f} inl={rec['inliers']} corr={rec['corr']:.3f} "
            f"mask_mean={m.mean():.3f}",
            flush=True,
        )
        previews.append((cat_rgb, cond, tgt, mask, rec))

    if args.preview_out is not None:
        _render_sanity_preview(previews, args.preview_out)
        print(f"Saved sanity preview: {args.preview_out}", flush=True)

    print("REGISTERED SELF-TEST PASSED (0 leaks, pure real target, exact surface mask).", flush=True)


if __name__ == "__main__":
    main()
