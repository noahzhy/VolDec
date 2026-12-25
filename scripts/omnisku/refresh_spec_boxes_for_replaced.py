"""Incrementally refresh RapidOCR spec_boxes ONLY for catalog_white SKUs replaced by fix_catalog_front.py."""
import json
from pathlib import Path
import re
import sys

import numpy as np
from rapidocr_onnxruntime import RapidOCR

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from voldec.data.omnisku_index import TarShardReader, crop_content_box, load_omnisku_index
from voldec.data.transforms import tight_crop_catalog_padded

_NUM_UNIT_RE = re.compile(
    r"\d+(?:\.\d+)?\s*(?:fl\s*oz|oz|ml|l|ct|count|pk|pack|g|kg|lb|ea|mg|mcg|毫升|升|千克|克|斤|公斤|瓶|罐|听|支|片|粒|袋|包|盒|桶|件|组|联|提|只|根|枚|卷|张|抽|条|杯)?",
    flags=re.IGNORECASE,
)


def main():
    data_dir = Path("/datadrive/haoyu/VolDec/data/omnisku120k")
    dec_p = data_dir / "work" / "front_fix_audit" / "decisions.jsonl"
    spec_p = data_dir / "spec_boxes_cache.json"
    out_p = data_dir / "spec_boxes_cache_refreshed.json"

    dec_skus = {json.loads(line)["sku_id"] for line in dec_p.open() if line.strip()}
    payload = json.loads(spec_p.read_text(encoding="utf-8"))
    if "spec_boxes" in payload:
        key_name = "spec_boxes"
        boxes_map = payload["spec_boxes"]
    elif "boxes" in payload:
        key_name = "boxes"
        boxes_map = payload["boxes"]
    else:
        key_name = None
        boxes_map = payload

    idx = load_omnisku_index(data_dir)
    cat_map = idx.get_stage2_catalog_map()
    assert set(boxes_map.keys()) == idx.stage2_sku_set, (
        f"spec_boxes_cache key mismatch: {len(boxes_map)} vs {len(idx.stage2_sku_set)}"
    )
    targets = sorted(s for s in dec_skus if s in cat_map)
    print(f"[RefreshOCR] {len(targets):,} replaced SKUs are inside stage2_twin_skus (34,120).", flush=True)

    ocr = RapidOCR()
    reader = TarShardReader(data_dir)
    updated_hits = 0
    for i, sid in enumerate(targets, 1):
        rec = cat_map[sid]
        im_384 = reader.read_rec(rec)
        body, _ = crop_content_box(im_384, rec["content_box"])
        tight = tight_crop_catalog_padded(body, pad_frac=0.03)
        w, h = tight.size
        res, _ = ocr(np.asarray(tight))
        sboxes = []
        if res:
            for poly, txt, _c in res:
                if _NUM_UNIT_RE.search(str(txt)) and any(ch.isdigit() for ch in str(txt)):
                    xs = [pt[0] for pt in poly]
                    ys = [pt[1] for pt in poly]
                    x0 = max(0.0, (min(xs) - 4.0) / max(1, w))
                    y0 = max(0.0, (min(ys) - 4.0) / max(1, h))
                    x1 = min(1.0, (max(xs) + 4.0) / max(1, w))
                    y1 = min(1.0, (max(ys) + 4.0) / max(1, h))
                    if x1 > x0 and y1 > y0:
                        sboxes.append([round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)])
        boxes_map[sid] = sboxes
        if sboxes:
            updated_hits += 1
        if i % 200 == 0 or i == len(targets):
            print(f"  [RefreshOCR] {i:,}/{len(targets):,} (hits={updated_hits:,})", flush=True)
    reader.close()

    assert set(boxes_map.keys()) == idx.stage2_sku_set, (
        f"Post-refresh key mismatch: {len(boxes_map)} vs {len(idx.stage2_sku_set)}"
    )
    if key_name is not None:
        payload[key_name] = boxes_map
        payload["refreshed_replaced_skus"] = len(targets)
        out_obj = payload
    else:
        out_obj = boxes_map
    out_p.write_text(json.dumps(out_obj, ensure_ascii=False), encoding="utf-8")
    print(f"[RefreshOCR] Saved {out_p} (updated={len(targets):,}, hits={updated_hits:,})", flush=True)


if __name__ == "__main__":
    main()
