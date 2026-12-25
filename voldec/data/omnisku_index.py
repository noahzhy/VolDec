"""Zero-leakage index, tar random-access reader, and geometry helpers for OmniSKU-120K.

Uses work/pack.db (verified 0 mismatches vs sku_to_shard_index.parquet) so environments
without pyarrow/webdataset can index all 916,532 packed 384x384 gray-128 samples rapidly.
"""

from collections import defaultdict
from dataclasses import dataclass
import io
import json
from pathlib import Path
import sqlite3
from typing import BinaryIO

import numpy as np
from PIL import Image

from voldec.data.transforms import (
    apply_controlled_homography_jitter,
    erase_norm_boxes,
    letterbox_with_meta,
    tight_crop_catalog,
    tight_crop_catalog_padded,
)

GRAY_FILL = (128, 128, 128)


@dataclass
class OmniSKUIndex:
    data_dir: Path
    sorted_train_skus: list[str]
    sorted_train_set: set[str]
    stage2_twin_skus: dict[str, dict]
    stage2_sku_set: set[str]
    test_1shot: dict[str, dict]
    splits: dict[str, list[dict]]
    test_unseen_skus: set[str]
    test_coldstart_skus: set[str]

    def get_stage1_catalog_map(self) -> dict[str, dict]:
        """Strictly whitelist-filtered catalog_white anchors for Stage 1 (51,051 SKUs)."""
        forbidden = self.test_unseen_skus | self.test_coldstart_skus
        out: dict[str, dict] = {}
        for r in self.splits["catalog_white"]:
            sid = r["sku_id"]
            if sid in self.sorted_train_set and r["partition"] == "train_full":
                assert sid not in forbidden, f"Test SKU leaked into Stage 1 catalog: {sid}"
                out[sid] = r
        assert len(out) == 51051, f"Expected 51,051 Stage 1 catalog anchors, got {len(out)}"
        return out

    def get_stage2_catalog_map(self) -> dict[str, dict]:
        """Strictly whitelist-filtered catalog_white anchors for Stage 2 (34,120 SKUs)."""
        forbidden = self.test_unseen_skus | self.test_coldstart_skus
        out: dict[str, dict] = {}
        for r in self.splits["catalog_white"]:
            sid = r["sku_id"]
            if sid in self.stage2_sku_set and r["partition"] == "train_full":
                assert sid in self.sorted_train_set, f"Stage 2 SKU outside sorted_train_skus: {sid}"
                assert sid not in forbidden, f"Test SKU leaked into Stage 2 catalog: {sid}"
                out[sid] = r
        assert len(out) == 34120, f"Expected 34,120 Stage 2 catalog anchors, got {len(out)}"
        return out

    def get_stage1_train_records(self) -> list[dict]:
        """All train_full real crops strictly within sorted_train_skus (751,807 rows)."""
        out = [
            r for r in self.splits["train_full"]
            if r["sku_id"] in self.sorted_train_set and r["partition"] == "train_full"
        ]
        assert len(out) == 751807, f"Expected 751,807 train_full records, got {len(out)}"
        return out

    def get_stage2_train_records(self) -> list[dict]:
        """train_full real crops strictly within stage2_twin_skus."""
        forbidden = self.test_unseen_skus | self.test_coldstart_skus
        out = []
        for r in self.splits["train_full"]:
            sid = r["sku_id"]
            if sid in self.stage2_sku_set and r["partition"] == "train_full":
                assert sid in self.sorted_train_set and sid not in forbidden
                out.append(r)
        return out

    def get_all_catalog_map(self) -> dict[str, dict]:
        """Full 56,516 catalog_white map (FOR EVALUATION ONLY — NEVER FOR TRAINING)."""
        out = {r["sku_id"]: r for r in self.splits["catalog_white"]}
        assert len(out) == 56516, f"Expected 56,516 catalog_white entries, got {len(out)}"
        return out

    def build_sku_meta_map(self) -> dict[str, dict]:
        """Build unified sku_meta dict compatible with voldec.eval.metrics.compute_retrieval_metrics."""
        meta: dict[str, dict] = {}
        for sp in ("catalog_white", "train_full", "val_seen", "test_unseen_clusters", "test_coldstart"):
            for r in self.splits[sp]:
                sid = r["sku_id"]
                if sid in meta:
                    continue
                ct = r["cluster_type"]
                if ct == "Volume-Confused":
                    sl = "volume"
                elif ct == "Flavor-Confused":
                    sl = "flavor"
                elif ct == "Easy":
                    sl = "easy"
                else:
                    sl = "real_only"
                meta[sid] = {
                    "slice": sl,
                    "cluster_id": r["cluster_id"],
                    "cluster_type": ct,
                    "routing_type": r["subtype"],
                    "availability": r["availability"],
                    "partition": r["partition"],
                    "fg_ar": r["fg_ar"],
                    "delta_ar": r["delta_ar"],
                }
        return meta


def load_omnisku_index(data_dir: str | Path) -> OmniSKUIndex:
    """Load OmniSKU-120K index from pack.db with hard zero-leakage assertions."""
    data_dir = Path(data_dir)
    ready_file = data_dir / "READY"
    assert ready_file.exists(), f"Dataset not READY: missing {ready_file}"

    sorted_train_skus = json.loads((data_dir / "sorted_train_skus.json").read_text(encoding="utf-8"))
    stage2_twin_skus = json.loads((data_dir / "stage2_twin_skus.json").read_text(encoding="utf-8"))
    test_1shot = json.loads((data_dir / "test_1shot.json").read_text(encoding="utf-8"))

    sorted_train_set = set(sorted_train_skus)
    stage2_sku_set = set(stage2_twin_skus.keys())

    assert len(sorted_train_skus) == 100788, f"Expected 100,788 sorted_train_skus, got {len(sorted_train_skus)}"
    assert len(stage2_twin_skus) == 34120, f"Expected 34,120 stage2_twin_skus, got {len(stage2_twin_skus)}"
    assert stage2_sku_set.issubset(sorted_train_set), "LEAK/ERROR: stage2_twin_skus not subset of sorted_train_skus!"

    pack_db = data_dir / "work" / "pack.db"
    assert pack_db.exists(), f"Missing pack.db: {pack_db}"

    splits: dict[str, list[dict]] = defaultdict(list)
    con = sqlite3.connect(f"file:{pack_db}?mode=ro", uri=True)
    cur = con.execute("SELECT key, shard, offset, size, metadata FROM samples")
    for key, shard, offset, size, m_str in cur:
        m = json.loads(m_str)
        sp = m["split"]
        rec = {
            "sample_key": key,
            "shard": shard,
            "offset": int(offset),
            "size": int(size),
            "sku_id": m["sku_id"],
            "cluster_id": m["cluster_id"],
            "cluster_type": m["cluster_type"],
            "subtype": m["subtype"],
            "domain": m["domain"],
            "split": sp,
            "partition": m["partition"],
            "availability": m["availability"],
            "orig_w": int(m["orig_w"]),
            "orig_h": int(m["orig_h"]),
            "orig_ar": float(m["orig_ar"]),
            "fg_ar": float(m["fg_ar"]) if m.get("fg_ar") is not None else 0.0,
            "delta_ar": float(m["delta_ar"]) if m.get("delta_ar") is not None else 0.0,
            "content_box": m["content_box"],
            "is_catalog": (sp == "catalog_white"),
            "one_shot_role": m.get("one_shot_role"),
            "scene_id": m.get("scene_id"),
        }
        splits[sp].append(rec)
    con.close()

    test_unseen_skus = {r["sku_id"] for r in splits["test_unseen_clusters"]}
    test_coldstart_skus = {r["sku_id"] for r in splits["test_coldstart"]}
    assert sorted_train_set.isdisjoint(test_unseen_skus | test_coldstart_skus), (
        "LEAK: sorted_train_skus overlaps test splits!"
    )

    test_unseen_clusters = {r["cluster_id"] for r in splits["test_unseen_clusters"]}
    test_coldstart_clusters = {r["cluster_id"] for r in splits["test_coldstart"]}
    train_clusters = {r["cluster_id"] for r in splits["train_full"]}
    assert train_clusters.isdisjoint(test_unseen_clusters | test_coldstart_clusters), (
        "LEAK: train_full clusters overlap test clusters!"
    )

    return OmniSKUIndex(
        data_dir=data_dir,
        sorted_train_skus=sorted_train_skus,
        sorted_train_set=sorted_train_set,
        stage2_twin_skus=stage2_twin_skus,
        stage2_sku_set=stage2_sku_set,
        test_1shot=test_1shot,
        splits=dict(splits),
        test_unseen_skus=test_unseen_skus,
        test_coldstart_skus=test_coldstart_skus,
    )


def load_sku_titles(data_dir: str | Path, require_skus: set[str] | None = None) -> dict[str, str]:
    """Load SKU titles from work/catalog.db (anchors table)."""
    cat_db = Path(data_dir) / "work" / "catalog.db"
    assert cat_db.exists(), f"Missing catalog.db: {cat_db}"
    con = sqlite3.connect(f"file:{cat_db}?mode=ro", uri=True)
    titles = {str(sku): (str(title) if title is not None else "") for sku, title in con.execute("SELECT sku, title FROM anchors")}
    con.close()
    if require_skus is not None:
        missing = [s for s in require_skus if not titles.get(s)]
        assert len(missing) == 0, f"Missing titles for {len(missing)} required SKUs (e.g. {missing[:5]})"
    return titles


class TarShardReader:
    """Worker-safe random-access JPEG reader over OmniSKU-120K tar shards."""

    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)
        self._handles: dict[str, BinaryIO] = {}

    def __getstate__(self):
        return {"data_dir": self.data_dir}

    def __setstate__(self, state):
        self.data_dir = state["data_dir"]
        self._handles = {}

    def _get_handle(self, shard_rel: str) -> BinaryIO:
        fh = self._handles.get(shard_rel)
        if fh is None or fh.closed:
            fh = (self.data_dir / shard_rel).open("rb")
            self._handles[shard_rel] = fh
        return fh

    def read_bytes(self, shard_rel: str, offset: int, size: int) -> bytes:
        fh = self._get_handle(shard_rel)
        fh.seek(offset)
        buf = fh.read(size)
        if len(buf) != size:
            raise IOError(f"Short read on {shard_rel}@{offset}: expected {size}, got {len(buf)}")
        return buf

    def read_pil(self, shard_rel: str, offset: int, size: int) -> Image.Image:
        buf = self.read_bytes(shard_rel, offset, size)
        with Image.open(io.BytesIO(buf)) as im:
            return im.convert("RGB")

    def read_rec(self, rec: dict) -> Image.Image:
        return self.read_pil(rec["shard"], rec["offset"], rec["size"])

    def close(self):
        for fh in self._handles.values():
            try:
                fh.close()
            except Exception:
                pass
        self._handles.clear()

    def __del__(self):
        self.close()


def content_box_pixels(content_box: list[float] | tuple[float, ...], size: int = 384) -> tuple[int, int, int, int]:
    """Convert normalized [x0, y0, x1, y1] content_box into pixel coordinates (px0, py0, px1, py1)."""
    px0 = max(0, min(size - 1, int(round(content_box[0] * size))))
    py0 = max(0, min(size - 1, int(round(content_box[1] * size))))
    px1 = max(px0 + 1, min(size, int(round(content_box[2] * size))))
    py1 = max(py0 + 1, min(size, int(round(content_box[3] * size))))
    return px0, py0, px1, py1


def crop_content_box(img_384: Image.Image, content_box: list[float] | tuple[float, ...]) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Crop the non-gray body from a pre-packed 384x384 gray-128 letterbox image."""
    size = img_384.width
    px0, py0, px1, py1 = content_box_pixels(content_box, size=size)
    return img_384.crop((px0, py0, px1, py1)), (px0, py0, px1, py1)


def meta_from_omnisku_real(
    rec: dict,
    size: int = 384,
    patch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (geo_meta, patch_mask) directly from pre-packed real_crop metadata without re-resizing."""
    px0, py0, px1, py1 = content_box_pixels(rec["content_box"], size=size)
    new_w = px1 - px0
    new_h = py1 - py0
    w = max(1, int(rec["orig_w"]))
    h = max(1, int(rec["orig_h"]))
    ar = w / float(h)
    geo_meta = np.array(
        [
            np.clip(np.log(ar), -2.5, 2.5),
            w / float(w + h),
            h / float(w + h),
            (new_w * new_h) / float(size * size),
        ],
        dtype=np.float32,
    )
    grid = size // patch_size
    pixel_mask = np.zeros((size, size), dtype=np.float32)
    pixel_mask[py0:py1, px0:px1] = 1.0
    patch_mask = (pixel_mask.reshape(grid, patch_size, grid, patch_size).mean(axis=(1, 3)) > 0.25).astype(np.float32)
    if patch_mask.sum() == 0:
        patch_mask[:] = 1.0
    return geo_meta, patch_mask


def paste_into_gray_canvas(body_img: Image.Image, box_px: tuple[int, int, int, int], size: int = 384, fill=GRAY_FILL) -> Image.Image:
    """Paste body_img back into an exact gray-128 (size, size) canvas at box_px without resizing."""
    px0, py0, px1, py1 = box_px
    canvas = Image.new("RGB", (size, size), fill)
    if body_img.size != (px1 - px0, py1 - py0):
        body_img = body_img.resize((px1 - px0, py1 - py0), Image.BICUBIC)
    canvas.paste(body_img, (px0, py0))
    return canvas


def build_real_letterbox_views(
    img_384: Image.Image,
    rec: dict,
    ph_aug=None,
    do_homog: bool = False,
    homog_max_warp: float = 0.12,
    homog_max_rot: float = 6.0,
    h_seed: int = 0,
    cf_boxes: list | None = None,
    size: int = 384,
    patch_size: int = 16,
    fill=GRAY_FILL,
):
    """Build (canvas_det, canvas_vol, canvas_vol_cf_or_None, geo_meta, patch_mask, body_size_wh)
    directly inside the pre-packed 384x384 gray-128 canvas (zero re-resize distortion!).

    Exact CF-Lite order:
      1. ph_aug(img_body) FIRST (keeps gray-128 padding untouched and prevents global shift)
      2. erase_norm_boxes(img_det_body, cf_boxes, is_catalog=False, ring_pad=4)
      3. seeded homography jitter on BOTH img_det_body and img_cf_body
      4. paste back into (384, 384) gray-128 canvas at exact (px0, py0)
    """
    img_body, box_px = crop_content_box(img_384, rec["content_box"])
    body_wh = img_body.size
    geo_meta, patch_mask = meta_from_omnisku_real(rec, size=size, patch_size=patch_size)

    if ph_aug is not None:
        img_det_body = ph_aug(img_body)
        canvas_det = paste_into_gray_canvas(img_det_body, box_px, size=size, fill=fill)
    else:
        img_det_body = img_body
        canvas_det = img_384

    if do_homog and homog_max_warp > 0.0:
        img_vol_body = apply_controlled_homography_jitter(
            img_det_body, max_warp=homog_max_warp, max_rot_deg=homog_max_rot,
            rng=np.random.default_rng(h_seed),
        )
        canvas_vol = paste_into_gray_canvas(img_vol_body, box_px, size=size, fill=fill)
    else:
        canvas_vol = canvas_det

    canvas_vol_cf = None
    if cf_boxes:
        img_cf_body = erase_norm_boxes(img_det_body, cf_boxes, is_catalog=False, fg_bbox=None, ring_pad=4)
        if do_homog and homog_max_warp > 0.0:
            img_cf_body = apply_controlled_homography_jitter(
                img_cf_body, max_warp=homog_max_warp, max_rot_deg=homog_max_rot,
                rng=np.random.default_rng(h_seed),
            )
        canvas_vol_cf = paste_into_gray_canvas(img_cf_body, box_px, size=size, fill=fill)

    return canvas_det, canvas_vol, canvas_vol_cf, geo_meta, patch_mask, body_wh


def tight_crop_catalog_to_lb128(
    img_384: Image.Image,
    content_box: list[float] | tuple[float, ...],
    size: int = 384,
    pad_frac: float = 0.03,
    fill=GRAY_FILL,
) -> Image.Image:
    """Unified catalog preprocessing: strip gray box -> tight crop fg + white safety pad -> LB-128."""
    img_body, _ = crop_content_box(img_384, content_box)
    img_fg = tight_crop_catalog_padded(img_body, pad_frac=pad_frac)
    canvas, _, _ = letterbox_with_meta(img_fg, size=size, fill=fill, patch_size=16, tight_white=False)
    return canvas


def build_catalog_letterbox_views(
    img_384: Image.Image,
    rec: dict,
    ph_aug=None,
    do_homog: bool = False,
    homog_max_warp: float = 0.12,
    homog_max_rot: float = 6.0,
    h_seed: int = 0,
    cf_boxes: list | None = None,
    size: int = 384,
    patch_size: int = 16,
    fill=GRAY_FILL,
    tight_pad_frac: float = 0.03,
):
    """For catalog_white: crop content_box -> tight_crop_catalog_padded (aligns AR to fg_ar and boxes to [0,1]^4)
    -> ph_aug -> optional CF erase -> optional seeded homography -> letterbox to 384x384 gray-128.
    """
    img_body, _ = crop_content_box(img_384, rec["content_box"])
    img_tight = tight_crop_catalog_padded(img_body, pad_frac=tight_pad_frac)
    body_wh = img_tight.size

    img_det_body = ph_aug(img_tight) if ph_aug is not None else img_tight
    canvas_det, geo_meta, patch_mask = letterbox_with_meta(
        img_det_body, size=size, fill=fill, patch_size=patch_size, tight_white=False
    )

    if do_homog and homog_max_warp > 0.0:
        img_vol_body = apply_controlled_homography_jitter(
            img_det_body, max_warp=homog_max_warp, max_rot_deg=homog_max_rot,
            rng=np.random.default_rng(h_seed),
        )
        canvas_vol, _, _ = letterbox_with_meta(
            img_vol_body, size=size, fill=fill, patch_size=patch_size, tight_white=False
        )
    else:
        canvas_vol = canvas_det

    canvas_vol_cf = None
    if cf_boxes:
        img_cf_body = erase_norm_boxes(img_det_body, cf_boxes, is_catalog=False, fg_bbox=None, ring_pad=4)
        if do_homog and homog_max_warp > 0.0:
            img_cf_body = apply_controlled_homography_jitter(
                img_cf_body, max_warp=homog_max_warp, max_rot_deg=homog_max_rot,
                rng=np.random.default_rng(h_seed),
            )
        canvas_vol_cf, _, _ = letterbox_with_meta(
            img_cf_body, size=size, fill=fill, patch_size=patch_size, tight_white=False
        )

    return canvas_det, canvas_vol, canvas_vol_cf, geo_meta, patch_mask, body_wh
