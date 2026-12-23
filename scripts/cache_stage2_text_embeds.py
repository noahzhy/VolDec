"""Stage 2 Prep (2/2): Offline Dual-Granularity Bilingual Text Embedding Cache.

Encodes (macro_prompts, diff_prompts) for all 34,120 stage2_twin_skus using the
homologous frozen SigLIP 2-Large-384 text encoder, saves float16 tensors to
data/omnisku120k/stage2_text_embeds.pt, and frees VRAM immediately so Stage 2
training incurs ZERO text-encoding compute or VRAM overhead.
"""

import argparse
import os
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Siglip2TextModel, SiglipTextModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.extract_causal_boxes import _pick_free_cuda
from voldec.data.omnisku_index import load_omnisku_index, load_sku_titles
from voldec.models.siglip2_aux import build_dual_granularity_prompts_bilingual


@torch.inference_mode()
def encode_texts_bf16(
    texts: list[str],
    model,
    tokenizer,
    device: torch.device,
    batch_size: int = 256,
    max_length: int = 64,
    label: str = "prompts",
) -> torch.Tensor:
    t0 = time.time()
    outs = []
    for i in range(0, len(texts), batch_size):
        chunk = [t.lower() for t in texts[i : i + batch_size]]
        inp = tokenizer(chunk, padding="max_length", max_length=max_length, truncation=True, return_tensors="pt")
        inp = {k: v.to(device, non_blocking=True) for k, v in inp.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            emb = model(**inp).pooler_output
        emb = F.normalize(emb.float(), dim=-1).to(torch.float16).cpu()
        outs.append(emb)
        if (i // batch_size + 1) % 30 == 0 or (i + batch_size) >= len(texts):
            done = min(len(texts), i + batch_size)
            print(f"  [TextCache:{label}] {done:,}/{len(texts):,} ({time.time()-t0:.1f}s)", flush=True)
    return torch.cat(outs, dim=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("/datadrive/haoyu/VolDec/data/omnisku120k"))
    ap.add_argument("--backbone", default="/datadrive/haoyu/VolDec/models/siglip2-large-patch16-384")
    ap.add_argument("--out", type=Path, default=Path("/datadrive/haoyu/VolDec/data/omnisku120k/stage2_text_embeds.pt"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-length", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="If >0, encode only first N SKUs for smoke test")
    args = ap.parse_args()

    t0 = time.time()
    idx = load_omnisku_index(args.data_dir)
    sku_ids = sorted(idx.stage2_sku_set)
    if args.limit > 0:
        sku_ids = sku_ids[: args.limit]
    assert set(sku_ids).issubset(idx.sorted_train_set)
    assert set(sku_ids).isdisjoint(idx.test_unseen_skus | idx.test_coldstart_skus)

    titles = load_sku_titles(args.data_dir, require_skus=set(sku_ids))
    sku_meta = {
        sid: {
            "cluster_id": idx.stage2_twin_skus[sid]["cluster_id"],
            "subtype": idx.stage2_twin_skus[sid]["subtype"],
            "sku_name": titles[sid],
        }
        for sid in sku_ids
    }
    macro_prompts, diff_prompts = build_dual_granularity_prompts_bilingual(sku_ids, sku_meta)

    print(f"[TextCache] Built bilingual prompts for {len(sku_ids):,} SKUs (0 test leakage)", flush=True)
    for sid, mp, dp in list(zip(sku_ids, macro_prompts, diff_prompts))[:5]:
        print(f"  sample {sid} ({sku_meta[sid]['subtype']}): raw='{titles[sid][:40]}' | macro='{mp[:40]}' | diff='{dp[:40]}'", flush=True)

    dev = _pick_free_cuda() if args.device == "auto" else torch.device(args.device)
    print(f"[TextCache] Loading SigLIP 2-Large-384 text encoder on {dev}...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.backbone, local_files_only=True)
    try:
        tm = SiglipTextModel.from_pretrained(args.backbone, local_files_only=True).to(dev).eval()
    except Exception:
        tm = Siglip2TextModel.from_pretrained(args.backbone, local_files_only=True).to(dev).eval()

    macro_emb = encode_texts_bf16(macro_prompts, tm, tok, dev, args.batch_size, args.max_length, label="macro")
    diff_emb = encode_texts_bf16(diff_prompts, tm, tok, dev, args.batch_size, args.max_length, label="diff")

    del tm, tok
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    assert macro_emb.shape == (len(sku_ids), diff_emb.shape[1])
    payload = {
        "sku_ids": sku_ids,
        "macro_text_emb": macro_emb,
        "diff_text_emb": diff_emb,
        "meta": {
            "backbone": args.backbone,
            "n_skus": len(sku_ids),
            "text_dim": int(macro_emb.shape[1]),
            "dtype": "float16",
            "max_length": args.max_length,
            "elapsed_sec": round(time.time() - t0, 1),
            "sample_prompts": [
                {"sku_id": sid, "title": titles[sid], "macro": mp, "diff": dp}
                for sid, mp, dp in list(zip(sku_ids, macro_prompts, diff_prompts))[:8]
            ],
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = args.out.with_suffix(".pt.tmp")
    torch.save(payload, tmp_p)
    os.replace(tmp_p, args.out)
    print(
        f"[TextCache] DONE -> {args.out} ({args.out.stat().st_size/1024/1024:.2f} MB) | "
        f"shape={tuple(macro_emb.shape)} | VRAM released | elapsed={time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
